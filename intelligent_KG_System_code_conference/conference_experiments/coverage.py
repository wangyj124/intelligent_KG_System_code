"""Audit reference passages against MAINT ES and Neo4j using read-only queries."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from difflib import SequenceMatcher
import json
import os
from pathlib import Path
import re
import unicodedata

from .clients import ES_INDEX, GRAPH_DATABASE, GRAPH_LOG_DIR, SOURCE_FIELDS, SOURCE_ROOT, LiveClients, ServiceError
from .retrieval import Chunk

MANUAL_SECTION = re.compile(r"^ae94\.3a大修手册[-－]section0*(\d+)(?!\d)", re.IGNORECASE)
WORKBOOK_SECTION = re.compile(r"第\s*(\d+)\s*章")
NUMBERS = re.compile(r"\d+(?:\.\d+)?%?")
MARKS = set("+-±/%°≤≥<>")
DASHES = str.maketrans("‐‑–−", "----")
EXACT_KINDS = ("verbatim_single", "normalized_single", "normalized_adjacent")


def normalize(text):
    value = unicodedata.normalize("NFKC", text).casefold().translate(DASHES)
    return "".join(c for i, c in enumerate(value) if c.isalnum() or c in MARKS or
                   (c == "." and i > 0 and i + 1 < len(value) and value[i - 1].isdigit() and value[i + 1].isdigit()))


@dataclass(frozen=True)
class Window:
    source: str
    chunks: tuple[Chunk, ...]
    text: str
    split: int | None = None

    def hit(self, kind, **extra):
        return {
            "kind": kind, "source_file": self.source, "global_ids": [c.global_id for c in self.chunks],
            "es_ids": [c.es_id for c in self.chunks], "chunk_ids": [c.chunk_id for c in self.chunks],
            "section_paths": [c.section_path for c in self.chunks], **extra,
        }


def overlap_size(left, right):
    for length in range(min(256, len(left), len(right)), 11, -1):
        if left[-length:] == right[:length]:
            return length
    return 0


def build_windows(chunks):
    files = defaultdict(list)
    for chunk in chunks:
        for filename in chunk.source_files:
            files[filename].append(chunk)
    windows = defaultdict(list)
    for source, file_chunks in files.items():
        numbered = defaultdict(list)
        normalized = {}
        for chunk in sorted(file_chunks, key=lambda item: item.key):
            text = normalize(chunk.text)
            normalized[chunk.key] = text
            if text:
                windows[source].append(Window(source, (chunk,), text))
            identifier = chunk.chunk_id or ""
            if identifier.isascii() and identifier.isdecimal() and text:
                numbered[int(identifier)].append(chunk)
        for number, left_options in numbered.items():
            right_options = numbered.get(number + 1, ())
            if len(left_options) != 1 or len(right_options) != 1:
                continue
            left, right = left_options[0], right_options[0]
            prefix = normalized[left.key]
            suffix = normalized[right.key]
            windows[source].append(Window(source, (left, right), prefix + suffix[overlap_size(prefix, suffix):], len(prefix)))
    return files, windows


def exact_matches(reference, key, windows):
    hits = []
    for source, items in windows.items():
        singles = []
        adjacent = []
        for item in items:
            if item.split is None:
                if key in item.text:
                    kind = "verbatim_single" if reference in item.chunks[0].text else "normalized_single"
                    singles.append(item.hit(kind))
            else:
                start_at = max(0, item.split - len(key) + 1)
                offset = item.text.find(key, start_at, item.split + len(key) - 1)
                if 0 <= offset < item.split < offset + len(key):
                    adjacent.append(item.hit("normalized_adjacent"))
        hits.extend(singles or adjacent)
    return hits


def review_match(key, window):
    blocks = [
        block for block in SequenceMatcher(None, key, window.text, autojunk=False).get_matching_blocks()
        if block.size >= 3
    ]
    longest = max((block.size for block in blocks), default=0)
    if longest < min(14, len(key)):
        return None
    matched = sum(block.size for block in blocks)
    start = blocks[0].b
    end = blocks[-1].b + blocks[-1].size
    coverage, density = matched / len(key), matched / (end - start)
    if coverage < 0.78 or density < 0.70:
        return None
    if window.split is not None and not start < window.split < end:
        return None
    excerpt = window.text[start:end]
    return window.hit(
        "approximate_review", reference_coverage=round(coverage, 4), span_density=round(density, 4),
        numeric_tokens_agree=NUMBERS.findall(key) == NUMBERS.findall(excerpt),
        normalized_excerpt=excerpt,
    )


def read_chunks(clients):
    chunks = []
    search_after = {}
    while True:
        hits = clients.search("coverage_es_scan", size=256, sort=["_shard_doc"], source_includes=SOURCE_FIELDS,
                              query={"match_all": {}}, **search_after)
        chunks.extend(Chunk.from_hit(hit) for hit in hits)
        if len(hits) < 256:
            return chunks
        search_after = {"search_after": hits[-1]["sort"]}


def graph_documents(clients):
    documents = defaultdict(dict)
    for kind, pattern in (("entities", "(item:实体)"), ("relations", "()-[item:RELATION]->()")):
        query = f"""
        MATCH {pattern}
        UNWIND coalesce(item.source_files, []) AS source
        RETURN source, count(DISTINCT item) AS count
        """
        for row in clients.graph_query(f"coverage_graph_{kind}", query):
            if isinstance(row["source"], str):
                documents[row["source"]][kind] = row["count"]
    return documents


def audit_rows(rows, chunks, graph):
    es_files, windows = build_windows(chunks)
    chapter_files = defaultdict(list)
    for name in sorted(es_files.keys() | graph.keys()):
        match = MANUAL_SECTION.match(name)
        if match:
            chapter_files[int(match[1])].append(name)

    def doc_record(name):
        counts = graph.get(name, {})
        return {
            "file": name, "es_chunks": len(es_files.get(name, ())), "neo4j_entities": counts.get("entities", 0),
            "neo4j_relations": counts.get("relations", 0),
            "neo4j_file_observed": bool(counts),
        }

    results = []
    for row in rows:
        chapter = WORKBOOK_SECTION.search(row["chapter"])
        expected = chapter_files.get(int(chapter[1]), []) if chapter else []
        reference = row["reference_text"].strip()
        key = normalize(reference)
        exact = exact_matches(reference, key, windows) if key else []
        in_chapter = [hit for hit in exact if hit["source_file"] in expected]
        other_exact = [hit for hit in exact if hit["source_file"] not in expected]
        candidates = []
        if in_chapter:
            priority = next(kind for kind in EXACT_KINDS if any(hit["kind"] == kind for hit in in_chapter))
            status, reason = priority, "reference_located_in_chapter_file"
        elif exact:
            status, reason = "exact_other_source", "reference_found_outside_chapter_filename_candidates"
        elif not key:
            status, reason = "empty_reference", "reference_cell_is_empty_after_normalization"
        elif not expected:
            status, reason = "unmatched", "no_chapter_source_filename_and_no_exact_text_hit"
        elif not any(es_files.get(name) for name in expected):
            status, reason = "unmatched", "chapter_file_observed_in_graph_only"
        else:
            for name in expected:
                for window in windows.get(name, ()):
                    hit = review_match(key, window)
                    if hit is not None:
                        candidates.append(hit)
            candidates.sort(key=lambda hit: (-hit["numeric_tokens_agree"], -hit["reference_coverage"],
                                             -hit["span_density"], len(hit["es_ids"]), hit["source_file"],
                                             tuple(hit["es_ids"])))
            status, reason = ("approximate_review", "chapter_text_candidate_requires_manual_review") if candidates else (
                "unmatched", "chapter_file_is_indexed_but_reference_not_located")
        exact_files = {hit["source_file"] for hit in in_chapter}
        gold_matches = [hit for hit in in_chapter if all(hit["global_ids"])] if len(exact_files) == 1 else []
        issues = []
        if len(exact_files) > 1:
            issues.append("multiple_chapter_files_match")
        if any(not all(hit["global_ids"]) for hit in in_chapter):
            issues.append("exact_chunk_without_global_id")
        docs = [doc_record(name) for name in expected]
        matched_docs = sorted({hit["source_file"] for hit in exact} | {hit["source_file"] for hit in candidates[:3]})
        results.append({
            **row, "reference_status": status, "reason": reason, "issues": issues,
            "chapter_documents": docs, "match_documents": [doc_record(name) for name in matched_docs],
            "chapter_exact_matches": in_chapter, "other_exact_matches": other_exact, "review_candidates": candidates[:3],
            "gold_global_id_groups": list(dict.fromkeys(tuple(hit["global_ids"]) for hit in gold_matches)),
        })
    return results, es_files


def write_reports(output, results, summary):
    output.mkdir(parents=True, exist_ok=False)
    with (output / "coverage.jsonl").open("w", encoding="utf-8") as handle:
        for item in results:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    with (output / "coverage.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        columns = ["工作簿行号", "序号", "章节", "问题", "参考原文", "章节候选文件",
                   "ES文本块数", "Neo4j实体和关系数", "原文匹配状态", "原因", "备注", "高置信global_id分组",
                   "待复核global_id分组", "其他来源的精确命中"]
        writer = csv.writer(handle)
        writer.writerow(columns)
        for item in results:
            docs = item["chapter_documents"]
            writer.writerow([
                item["row"], item["id"], item["chapter"], item["question"], item["reference_text"],
                " | ".join(doc["file"] for doc in docs),
                " | ".join(str(doc["es_chunks"]) for doc in docs),
                " | ".join(f"实体={doc['neo4j_entities']}, 关系={doc['neo4j_relations']}" for doc in docs),
                item["reference_status"], item["reason"], " | ".join(item["issues"]),
                json.dumps(item["gold_global_id_groups"], ensure_ascii=False),
                json.dumps([hit["global_ids"] for hit in item["review_candidates"]], ensure_ascii=False),
                json.dumps([{"file": hit["source_file"], "global_ids": hit["global_ids"]}
                            for hit in item["other_exact_matches"]], ensure_ascii=False),
            ])
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    counts = summary["reference_statuses"]
    labels = {
        "verbatim_single": "同章节单块逐字匹配",
        "normalized_single": "同章节单块规范化精确匹配",
        "normalized_adjacent": "同章节相邻块规范化精确匹配",
        "exact_other_source": "仅其他来源精确匹配",
        "approximate_review": "同章节近似候选，待复核",
        "unmatched": "原文未定位",
        "empty_reference": "参考原文为空",
    }
    notes = [
        "# 检修评测原文覆盖检查", "",
        f"共检查 {len(results)} 个有效题目行。ES PIT 内扫描 {summary['es_chunks']} 个文本块、"
        f"{summary['es_source_files']} 个来源文件。Neo4j 起止事务指纹一致。", "",
        "| 参考原文匹配状态 | 题数 |", "| --- | ---: |",
        *(f"| {labels[status]} | {count} |" for status, count in sorted(counts.items())), "",
        f"- 找到 ES 章节候选文件的题数为 {summary['questions_with_chapter_document_in_es']}。"
        f"在 Neo4j 的实体或业务关系来源属性中观察到章节候选文件的题数为 {summary['questions_with_chapter_document_in_graph']}。",
        f"- {summary['questions_with_gold_mapping']} 题有高置信 global_id 分组。相邻块匹配中的 ID 共同组成一组证据。",
        "- 工作簿只有章节号。章节候选按 AE94.3A 大修手册 section 文件名建立，原文匹配用于交叉验证。",
        "- 近似候选包含词序差异、删节或编号差异的可能。查看 JSONL 中的匹配范围、数字一致性和备选块，人工复核后再作为评价依据。",
        "- Neo4j 文档覆盖按现存来源属性核查。该结果用于确认文档层覆盖，图谱对具体问题的检索表现需在问答实验中评价。",
        "", "## 章节文件在 Neo4j 有来源记录、在 ES 缺失", "",
    ]
    notes.extend(f"- {name}（{count} 题）" for name, count in summary["chapter_files_observed_only_in_graph"].items())
    notes.extend(["", "## 未获得高置信映射的题目", ""])
    notes.extend(f"- 第 {item['row']} 行，序号 {item['id']}，{item['chapter']}，{item['reason']}。"
                 for item in results if not item["gold_global_id_groups"])
    (output / "report.md").write_text("\n".join(notes) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", required=True, type=Path, help="JSON export of workbook rows and source metadata")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a new --output-dir")
    exported = json.loads(args.references.read_text(encoding="utf-8-sig"))
    rows = exported["rows"]
    if not rows or len({item["row"] for item in rows}) != len(rows):
        parser.error("Expected uniquely identified workbook rows")
    os.umask(0o077)
    try:
        with LiveClients(SOURCE_ROOT, GRAPH_LOG_DIR, 90) as clients:
            start = clients.graph_version()
            pit = clients.open_text_snapshot()
            chunks = read_chunks(clients)
            graph = graph_documents(clients)
            end = clients.graph_version()
            if start != end:
                raise ServiceError("coverage_graph_snapshot", "changed")
    except ServiceError as error:
        parser.exit(1, f"{error}\n")
    results, files = audit_rows(rows, chunks, graph)
    summary = {
        "workbook": exported["workbook"], "rows": len(results), "es_index": ES_INDEX,
        "es_chunks": len(chunks), "es_source_files": len(files), "es_point_in_time_sha256": pit,
        "neo4j_database": GRAPH_DATABASE, "neo4j_before": start, "neo4j_after": end,
        "reference_statuses": Counter(item["reference_status"] for item in results),
        "reasons": Counter(item["reason"] for item in results),
        "chapter_files_observed_only_in_graph": Counter(
            doc["file"] for item in results for doc in item["chapter_documents"]
            if doc["neo4j_file_observed"] and doc["es_chunks"] == 0
        ),
        "review_top_candidate_numeric_disagreements": sum(
            bool(item["review_candidates"]) and not item["review_candidates"][0]["numeric_tokens_agree"]
            for item in results
        ),
        "questions_with_chapter_document_in_es": sum(any(d["es_chunks"] for d in r["chapter_documents"]) for r in results),
        "questions_with_chapter_document_in_graph": sum(any(d["neo4j_file_observed"] for d in r["chapter_documents"]) for r in results),
        "questions_with_gold_mapping": sum(bool(r["gold_global_id_groups"]) for r in results),
    }
    write_reports(args.output_dir, results, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

