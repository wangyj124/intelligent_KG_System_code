"""Export v2 retrieval diagnostics from the live MAINT evidence snapshot."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import html
from itertools import combinations
import json
import os
from pathlib import Path
import re
import sys
import unicodedata
from uuid import uuid4

from .clients import ES_INDEX, GRAPH_DATABASE, GRAPH_LOG_DIR, SOURCE_FIELDS, SOURCE_ROOT, ServiceError
from .retrieval import Chunk
from .retrieval_v2 import (
    ClientsV2, EntityCatalog, PROMPT_VERSION_V2, RETRIEVAL_VERSION, QuestionRetrievalV2, SettingsV2,
    SYSTEM_PROMPT_V2, build_context_v2, normalize_entity, ordered_edges, pr_document_key,
)

MODES = ("text-rag", "kg-rag", "hybrid")
OLD_IDS = ("6", "39", "42", "57", "68", "98")
REVIEWED_GOLD = {
    "42": {
        "groups": [["0dee185fe83ee836a19584056a43e940"]],
        "basis": "正式覆盖报告的候选，在当前第 09 章块 2 核对 GD49A708、GD79B520 和 Molykote P37 螺纹润滑。与参考原文的措辞略有不同。",
        "patterns": [r"GD49A708", r"GD79B520", r"Molykote\s*P37.{0,14}螺纹"],
    },
    "57": {
        "groups": [["85c3b212610080359374276d06d55087"]],
        "basis": "正式覆盖报告的候选，在当前第 12 章块 7 核对靠表、距边缘 2 mm、预加载 3 mm、切向移动与读数差。索引章节标签列作压气机动叶，块内操作明确写透平轮盘，作为复核后的过程证据。",
        "patterns": [r"透平轮盘", r"靠表", r"距边缘2\s*mm", r"预先加载3\s*mm", r"切线方向", r"差值"],
    },
    "98": {
        "groups": [["978ea045db81127961b11610f893d46a", "b69ab0fce9c22900181850c0733566d5"]],
        "basis": "在当前第 22 章按题目手工定位的两个块。块 0 给出四项合缸顺序，块 3 给出 3 号缸 10 mm 停止和 DG 42147 圆锥销。两块齐备才覆盖整题。",
        "patterns": [r"合缸顺序", r"#2缸安装", r"#3缸安装", r"轴承座安装", r"距离到10\s*mm", r"DG\s*42147", r"圆锥销"],
    },
}
PATH_OR_AUTH = re.compile(
    r"(?i)(?:(?:https?|s?ftp|smb|ssh|bolt|neo4j|file)://[^\s<>\"\u3000，。；）]+"
    r"|(?<![A-Za-z0-9])[A-Z]:[\\/][^\r\n<>\"\u3000，。；）|]+"
    r"|(?<!\\)(?:\\{2,}[^\\/\s<>\"\u3000，。；）|]+|\\[a-z0-9]{2,}(?:-[a-z0-9]+)+)[\\/]+[^\r\n<>\"\u3000，。；）|]+"
    r"|(?<![\w/])/(?:home|root|etc|srv|opt|var|tmp|mnt|data|workspace|Users)/[^\s<>\"\u3000，。；）]+"
    r"|(?:Bearer|Basic)\s+[A-Za-z0-9._~+/\-=]{12,}"
    r"|\b(?:sk-(?:proj-|ant-)?[A-Za-z0-9_-]{12,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16})\b"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)"
    r"|\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b)"
)
CREDENTIAL_ASSIGNMENT = re.compile(
    r"(?i)(api[\s_-]*key|password|passwd|client[\s_-]*secret|access[\s_-]*token|密码|密钥)"
    r"\s*[=:：]\s*(?:\"[^\"\r\n]+\"|'[^'\r\n]+'|[^\s，。；,;<>]+)"
)
SENSITIVE_KEY = re.compile(r"(?i)^(?:api_key|apikey|password|passwd|token|secret|private_key|authorization)$")
PR_FIELDS = {
    "problem_description": ("问题描述", "现场问题描述", "故障描述", "问题现象", "问题情况", "现场异常", "现场发现"),
    "reply_and_treatment": ("答复", "回复", "处理建议", "处置建议", "处理方案", "处理措施", "整改建议", "解决方案"),
    "implementation_feedback": ("实施反馈", "执行反馈", "处理反馈", "处置反馈", "实施情况", "执行情况", "处理结果", "实施结果"),
}
ATX_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
EMPTY_SECTION = re.compile(r"^[\s\-*——]*(?:无|暂无|未填(?:写)?|待补充|待反馈|待填写|空白|None|N/A)?[\s。．\-—]*$", re.I)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def secret_values(config):
    if isinstance(config, dict):
        for key, value in config.items():
            if SENSITIVE_KEY.fullmatch(key) and isinstance(value, str) and len(value) >= 5:
                yield value
            elif isinstance(value, (dict, list)):
                yield from secret_values(value)
    elif isinstance(config, list):
        for value in config:
            yield from secret_values(value)


def redact(value, secrets):
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, "[脱敏]")
        value = PATH_OR_AUTH.sub("[脱敏]", value)
        return CREDENTIAL_ASSIGNMENT.sub(lambda match: match[1] + "=[脱敏]", value)
    if isinstance(value, dict):
        return {key: redact(item, secrets) for key, item in value.items() if not SENSITIVE_KEY.fullmatch(key)}
    if isinstance(value, (tuple, list)):
        return [redact(item, secrets) for item in value]
    return value


def encode_json(payload):
    return (json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")


def write_json(path, payload, secrets):
    encoded = encode_json(redact(payload, secrets))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_bytes(encoded)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def json_digest(item):
    payload = json.dumps(item, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n"
    return hashlib.sha256(payload.encode()).hexdigest()


def live_version(client, schema=False):
    es = client._get_es()
    stats = es.indices.stats(index=ES_INDEX, metric="docs", level="shards")["indices"][ES_INDEX]
    primaries = {}
    for shard_id, copies in stats["shards"].items():
        primary, = [copy for copy in copies if copy["routing"]["primary"]]
        primaries[shard_id] = {"sequence": primary["seq_no"], "live_docs": primary["docs"]["count"]}
    summary = {"es": {"index": ES_INDEX, "uuid": stats["uuid"], "primaries": primaries},
               "neo4j": {"database": GRAPH_DATABASE, **client.graph_version()}}
    if schema:
        summary["es"].update(
            mapping_sha256=json_digest(dict(es.indices.get_mapping(index=ES_INDEX))),
            settings_sha256=json_digest(dict(es.indices.get_settings(index=ES_INDEX))),
        )
    return summary


def bare_name(name):
    return str(name).replace("\\", "/").rsplit("/", 1)[-1]


def chunk_metadata(chunk):
    return {"key": chunk.key, "global_id": chunk.global_id, "chunk_id": chunk.chunk_id,
            "source_files": [bare_name(n) for n in chunk.source_files], "section": chunk.section_path}


def record_ranks(rows, keys):
    mapping = {row["key"]: rank for rank, row in enumerate(rows, 1)}
    return {key: mapping.get(key) for key in keys}


def group_scores(groups, ranks):
    found = []
    for group in groups:
        present = [ranks[key] for key in group if ranks.get(key) is not None]
        found.append({"first_rank": min(present, default=None), "matched_chunks": len(present),
                      "complete_rank": max(present) if len(present) == len(group) else None})
    return found


def rank_direction(old, new):
    if old is None:
        return "new_hit" if new is not None else "absent_both"
    if new is None:
        return "dropped"
    return "improved" if new < old else "worse" if new > old else "same"


def historical_records(path):
    records = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            record = json.loads(line)
            identifier = str(record["question_id"])
            mode = record["mode"]
            if identifier in OLD_IDS and mode in MODES:
                key = identifier, mode
                if key in records:
                    raise ValueError("duplicate frozen retrieval record")
                records[key] = record
    if len(records) != len(OLD_IDS) * len(MODES):
        raise ValueError("incomplete frozen retrieval records")
    return records


def resolve_gold(coverage_path, clients):
    coverage = {}
    with coverage_path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            identifier = str(row["id"])
            if identifier in OLD_IDS:
                coverage[identifier] = row
    if set(coverage) != set(OLD_IDS):
        raise ValueError("coverage rows are missing")
    specs = {}
    for identifier in OLD_IDS:
        official = coverage[identifier]["gold_global_id_groups"]
        if official:
            specs[identifier] = {"groups": official, "basis": "正式覆盖报告高置信映射", "status": "verified_coverage"}
        else:
            specs[identifier] = {**REVIEWED_GOLD[identifier], "status": "reviewed_online_alignment"}
    keys = sorted({key for spec in specs.values() for group in spec["groups"] for key in group})
    hits = clients.search("gold_chunk_lookup", query={"terms": {"global_id": keys}}, size=len(keys),
                          source_includes=SOURCE_FIELDS)
    chunks = {chunk.global_id: chunk for chunk in map(Chunk.from_hit, hits)}
    if chunks.keys() != set(keys):
        raise ServiceError("gold_chunk_lookup", "expected_global_id_missing")
    for identifier, spec in specs.items():
        if "patterns" in spec:
            text = "\n".join(unicodedata.normalize("NFKC", chunks[key].text)
                             for key in spec["groups"][0])
            if not all(re.search(pattern, text, re.I) for pattern in spec["patterns"]):
                raise ServiceError("gold_chunk_lookup", f"alignment_check_failed_for_{identifier}")
        spec["target_chunks"] = [chunk_metadata(chunks[key]) for key in dict.fromkeys(
            key for group in spec["groups"] for key in group)]
    return coverage, specs


def compare_mode(mode, frozen, run, search, cfg, question, groups):
    keys = {key for group in groups for key in group}
    context, _ = build_context_v2(run, cfg, question)
    old_final = frozen["retrieval"]["final_ranked"]
    old_context = frozen["context"]["chunks"]
    new_final = [hit.record() for hit in run.chunks[:cfg.final_top_k]]
    new_context = context["chunks"]
    old_ranks = record_ranks(old_context, keys)
    new_ranks = record_ranks(new_context, keys)
    old, new = group_scores(groups, old_ranks), group_scores(groups, new_ranks)
    branch = {"text-rag": "text", "kg-rag": "graph"}.get(mode)
    before = frozen["retrieval"][branch].get("ranked", []) if branch else frozen["retrieval"]["hybrid"]
    after = search.trace[branch].get("ranked", []) if branch else search.trace["hybrid"]
    legacy_trace = frozen["retrieval"]
    old_candidates = {}
    new_candidates = {}
    if mode in ("text-rag", "hybrid"):
        for strategy in ("bm25", "knn"):
            old_candidates[strategy] = record_ranks(legacy_trace["text"].get(strategy, []), keys)
            new_candidates[strategy] = record_ranks(search.trace["text"].get(strategy, []), keys)
    if mode in ("kg-rag", "hybrid"):
        old_candidates["graph_cosine"] = record_ranks(legacy_trace["graph"].get("semantic_rerank", []), keys)
        graph_rerank = search.trace["graph"].get("semantic_rerank", [])
        new_candidates["graph_rerank"] = record_ranks(graph_rerank, keys)
        new_candidates["graph_location_priority"] = record_ranks(
            sorted(graph_rerank, key=lambda row: row["ranks"]["location_priority"]), keys)
    return {
        "v1": {"status": frozen["retrieval_status"], "branch_rank": record_ranks(before, keys),
               "final_rank": record_ranks(old_final, keys), "in_context_rank": old_ranks,
               "candidate_rank": old_candidates, "groups": old},
        "v2": {"status": run.status, "reason": run.reason, "branch_rank": record_ranks(after, keys),
               "final_rank": record_ranks(new_final, keys), "in_context_rank": new_ranks,
               "candidate_rank": new_candidates, "groups": new,
               "context_chunk_keys": [item["key"] for item in new_context],
               "chunks_in_context": context["chunk_count"], "triples_in_context": context["triple_count"]},
        "per_chunk": {key: {"outcome": rank_direction(old_ranks[key], new_ranks[key]),
                           "rank_change_v2_minus_v1": (
                               new_ranks[key] - old_ranks[key]
                               if old_ranks[key] is not None and new_ranks[key] is not None else None)}
                      for key in sorted(keys)},
        "complete_group_outcomes": [rank_direction(a["complete_rank"], b["complete_rank"]) for a, b in zip(old, new)],
    }


def regression(args, clients, cfg, before, generation):
    freeze = read_json(args.formal / "freeze.json")
    if before != freeze["database_version"]:
        raise ServiceError("snapshot", "formal_snapshot_mismatch")
    prior = historical_records(args.formal / "answers_full.jsonl")
    coverage, gold = resolve_gold(args.coverage, clients)
    catalog = EntityCatalog(clients, cfg, args.cache_dir)
    cases = []
    for identifier in OLD_IDS:
        question = prior[identifier, "text-rag"]["question"]
        if question != coverage[identifier]["question"]:
            raise ValueError("question text differs between coverage and frozen run")
        search = QuestionRetrievalV2(clients, cfg, generation, question, catalog)
        modes = {}
        for mode in MODES:
            run = search.run(mode)
            modes[mode] = compare_mode(mode, prior[identifier, mode], run, search, cfg, question, gold[identifier]["groups"])
        graph = search.trace["graph"]
        graph_v1 = prior[identifier, "kg-rag"]["retrieval"]["graph"]
        diagnostics = {
            "selected_entities": [{k: node[k] for k in ("name", "entity_type", "match_kind")}
                                  for node in graph.get("selected_entities", [])],
            "vector_fallback_executed": bool(graph.get("entity_vector_candidates")),
            "entity_vector_error": graph.get("entity_vector_error"),
            "entity_filter": graph.get("entity_filter"),
            "v1_edge_count": len(graph_v1.get("relations", [])),
            "v1_located_chunks": len(graph_v1.get("located_chunks", [])),
            "v1_chunks_sent_to_cosine": len(graph_v1.get("semantic_rerank", [])),
            "v2_hop_edge_counts": graph.get("hop_edge_counts", {}),
            "v2_blocked_second_hop": graph.get("blocked_second_hop_frontier", []),
            "v2_edge_locations": graph.get("edge_locations", 0),
            "v2_seed_locations": graph.get("seed_locations", 0),
            "v2_neighbor_locations": graph.get("neighbor_locations", 0),
            "v2_edge_located_chunks": graph.get("edge_located_chunks", 0),
            "v2_located_chunks": graph.get("located_chunks", 0),
            "v2_chunks_sent_to_cosine": len(graph.get("semantic_rerank", [])),
            "v2_pre_cosine_exclusions": graph.get("rerank_excluded_chunks", 0),
            "v2_hybrid_protected_text_keys": search.trace.get("hybrid_text_floor_keys", []),
        }
        groups = gold[identifier]["groups"]
        checks = [{"in_context_rank": modes["hybrid"]["v2"]["in_context_rank"],
                   "groups": modes["hybrid"]["v2"]["groups"]}]
        for _ in range(1, args.repeat):
            repeated = QuestionRetrievalV2(clients, cfg, generation, question, catalog)
            run = repeated.run("hybrid")
            context, _ = build_context_v2(run, cfg, question)
            ranks = record_ranks(context["chunks"], {key for group in groups for key in group})
            checks.append({"in_context_rank": ranks, "groups": group_scores(groups, ranks)})
        cases.append({"question_id": int(identifier), "question": question, "gold": gold[identifier],
                      "modes": modes, "diagnostics": diagnostics, "hybrid_repeat_checks": checks,
                      "hybrid_gold_in_context_every_run": all(
                          any(group["complete_rank"] is not None for group in check["groups"]) for check in checks)})
        print(f"retrieval question={identifier} modes={len(modes)} hybrid_runs={len(checks)}", file=sys.stderr, flush=True)
    count_by_mode = {mode: dict(Counter(outcome for case in cases
                                        for outcome in case["modes"][mode]["complete_group_outcomes"]))
                     for mode in MODES}
    return {
        "version": RETRIEVAL_VERSION, "data_scope": "同一份 MAINT Neo4j 和在线 chunks_knowledge",
        "comparison": "v1 使用正式冻结的历史检索日志。v2 字段记录 v2.1 检索和上下文拼接。实体筛选按需使用现有模型接口。",
        "hybrid_verification_runs": args.repeat,
        "settings_v1": freeze["settings"], "settings_v2": asdict(cfg),
        "gold_rank_definition": "入模块的 1 基排名，缺失为 null。同时列出分支与截断后排名。多块组的完整名次取最晚入模块，必须齐全。",
        "hybrid_floor_definition": (
            f"加权 RRF 常数为 {cfg.hybrid_rrf_constant}，保留文本分支前 {cfg.hybrid_text_floor} 个合规块。"
            "文本单边前 3 块进入融合前 6 位，单份 PR 块数上限优先。"
        ),
        "graph_rerank_formula": "cosine + 0.05 * log1p(location_weight)",
        "prompt_version": PROMPT_VERSION_V2, "system_prompt": SYSTEM_PROMPT_V2,
        "complete_group_outcomes_by_mode": count_by_mode, "questions": cases,
        "historical_snapshot_match": True, "generation_or_scoring_run": False,
    }


def heading_field(title):
    normalized = title.replace("*", "").strip()
    for key, names in PR_FIELDS.items():
        for name in names:
            if re.match(re.escape(name) + r"(?:$|[\s（(：:/／]|及|和|与|内容|意见)", normalized):
                return key
    return None


def extract_pr_sections(chunks):
    sections = {field: [] for field in PR_FIELDS}
    current = None
    active_level = 0

    def close():
        nonlocal current
        if current is not None:
            body = "\n".join(current.pop("lines")).strip()
            current["text"] = body
            current["has_substantive_text"] = not EMPTY_SECTION.fullmatch(body)
            sections[current["field"]].append(current)
            current = None

    for chunk in chunks:
        for line in pr_lines(chunk.text):
            if line.strip() == PR_CELL_END or line == PR_CELL_END:
                if current and any(value.strip() for value in current["lines"]):
                    close()
                continue
            md = ATX_HEADING.match(line)
            candidate = (md[2] if md else line.strip()).strip("| \t")
            candidate = re.sub(r"^(?:\d{1,2}|[一二三四五])[.、）)]\s*", "", candidate)
            boundary = re.split(r"([：:|])", candidate, maxsplit=1)
            label = boundary[0].strip()
            inline = boundary[2].strip("| ") if len(boundary) == 3 else ""
            field = heading_field(label) if md or len(boundary) == 3 or len(label) <= 18 else None
            if field:
                close()
                active_level = len(md[1]) if md else 6
                current = {"field": field, "heading": label, "chunk_keys": [chunk.key], "lines": []}
                if inline:
                    current["lines"].append(inline)
            elif current and ((md and len(md[1]) <= active_level) or PR_BOUNDARY.match(label)):
                close()
            elif current:
                current["lines"].append(line)
                if line.strip() and chunk.key not in current["chunk_keys"]:
                    current["chunk_keys"].append(chunk.key)
    close()
    return {field: {"status": ("found" if any(item["has_substantive_text"] for item in items)
                              else "heading_without_content" if items else "heading_not_found"),
                    "passages": items} for field, items in sections.items()}



def load_evidence_spec(path):
    spec = read_json(path)
    scope = spec.get("corpus_scope", {})
    instructions = spec.get("codex_extraction_instructions", {})
    if scope.get("es_index") != ES_INDEX or scope.get("strict_indexed_docs_only") is not True:
        raise ValueError("evidence spec must request the current index and indexed text only")
    if not all(instructions.get(k) for k in ("es_extraction_rules", "neo4j_extraction_rules", "size_control")):
        raise ValueError("incomplete evidence extraction rules")
    questions = spec.get("questions")
    if not isinstance(questions, list) or any(not isinstance(row, dict) for row in questions):
        raise ValueError("spec must have a questions list")
    identifiers = [q.get("question_id") for q in questions]
    if len(identifiers) != 50 or set(identifiers) != {f"Q{i:02d}" for i in range(1, 51)}:
        raise ValueError("spec must include one entry each for Q01 through Q50")
    for question in questions:
        if not isinstance(question.get("question"), str) or not question["question"].strip():
            raise ValueError("missing spec question text")
        for key in ("es_search_keywords", "kg_seed_entities", "expected_relation_types"):
            if not isinstance(question.get(key), list) or any(not isinstance(x, str) or not x for x in question[key]):
                raise ValueError(f"invalid spec field {key}")
        for key in ("target_manual_docs", "target_pr_docs"):
            if not isinstance(question.get(key), list) or any(
                not isinstance(d, dict) or not isinstance(d.get("filename"), str) or
                not d["filename"] or d["filename"] != bare_name(d["filename"])
                for d in question[key]
            ):
                raise ValueError(f"invalid spec field {key}")
    return spec, sorted(questions, key=lambda q: q["question_id"])


def exact_online_chunks(clients, filenames):
    requested = set(filenames)
    documents = {filename: {} for filename in requested}
    paging = {}
    while requested:
        hits = clients.search("spec_es_exact_sources", query={"terms": {"source_files": sorted(requested)}},
                              size=250, sort=["_shard_doc"], source_includes=SOURCE_FIELDS, **paging)
        for hit in hits:
            chunk = Chunk.from_hit(hit)
            for filename in requested.intersection(chunk.source_files):
                if chunk.key in documents[filename] and documents[filename][chunk.key] != chunk:
                    raise ValueError("ambiguous indexed chunk identity")
                documents[filename][chunk.key] = chunk
        if len(hits) < 250:
            break
        paging = {"search_after": hits[-1]["sort"]}
    return {name: sorted(rows.values(), key=chunk_order) for name, rows in documents.items()}


def whitespace_only_aliases(clients, documents, online):
    resolved = {}
    for name, spec in documents.items():
        if online[name]:
            continue
        path = Path(name)
        if spec.get("doc_id") != "doc-" + hashlib.sha256(pr_document_key(name).encode()).hexdigest()[:16]:
            continue
        matches = set()
        paging = {}
        while True:
            pages = clients.search("spec_es_source_spacing", query={"prefix": {"source_files": path.stem}},
                                   source_includes=["source_files"], sort=["_shard_doc"], size=250, **paging)
            for hit in pages:
                raw = hit["_source"].get("source_files")
                for candidate in (raw,) if isinstance(raw, str) else raw or ():
                    other = Path(bare_name(candidate))
                    if (other.suffix == path.suffix and other.stem != path.stem
                            and other.stem.rstrip() == path.stem
                            and pr_document_key(candidate) == pr_document_key(name)):
                        matches.add(candidate)
            if len(pages) < 250:
                break
            paging = {"search_after": pages[-1]["sort"]}
        if len(matches) == 1:
            resolved[name] = next(iter(matches))
    return resolved


def chunk_order(chunk):
    identifier = chunk.chunk_id or ""
    return (int(identifier) if identifier.isdecimal() else float("inf"), identifier, chunk.key)


def key_text(value):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", value)).casefold()


def keyword_hits(chunk, keywords):
    searchable = key_text(chunk.text)
    return [k for k in dict.fromkeys(keywords) if key_text(k) in searchable]


def keyword_weight(keywords):
    return sum(12 + min(len(value), 18) for value in keywords)


def manual_selection(chunks, keywords):
    ranked = [(chunk, keyword_hits(chunk, keywords)) for chunk in chunks if chunk.text.strip()]
    ranked.sort(key=lambda pair: (-keyword_weight(pair[1]), chunk_order(pair[0])))
    if len(ranked) <= 4:
        return ranked
    matching = [pair for pair in ranked if pair[1]]
    return matching[:4] or ranked[:1]


PR_IMAGE = re.compile(r"(?is)<img\b[^>]*>|<figure\b[^>]*>\s*</figure>|!\[[^\]]*\]\([^\n]*?\)")
PR_CELL_END = "\x1e"
PR_BOUNDARY = re.compile(r"^(?:编制(?:人|日期)?|审核(?:人|日期)?|批准|审批|附件|附图|备注|填写说明|编制与审核|"
                         r"联系方式|联系方式和反馈|报告编号|运行小时数|启机次数|问题关闭|技术问题联系函)(?:$|[\s：:（(]|日期)")
PR_RUNTIME = re.compile(r"(?:等效|累计|总)?运行(?:小时(?:数)?|时间)|(?:累计|正常|快速|实际)?(?:启机|启动|停机|启停)次数|"
                        r"等效小时(?:数)?|等效启动|点火次数|Equivalent Operating Hours|\b(?:EOH|ESH|OH|ES|FS)\b", re.I)


def pr_lines(text):
    text = re.sub(r"(?i)</(?:td|th|table)\s*>", f"\n{PR_CELL_END}\n", text)
    text = re.sub(r"(?i)</(?:p|tr|li|div|h[1-6])\s*>|<br\s*/?>", "\n", text)
    text = PR_IMAGE.sub("", text)
    text = re.sub(r"</?[A-Za-z][^>\n]*>", "", text)
    text = html.unescape(text)
    return text.split("\n")


def pr_noise(chunk):
    body = chunk.text
    no_images = PR_IMAGE.sub("", body)
    visible = html.unescape(re.sub(r"(?is)</?[a-z][^>]*>", " ", no_images))
    visible = re.sub(r"(?im)(?:\b(?:图|fig(?:ure)?)\s*[-.：:\d一二三四 ]+$|^\s*[-|#*:：]+$)", "", visible)
    if not re.search(r"[A-Za-z0-9\u4e00-\u9fff]", visible):
        return "image_or_markup_placeholder"
    if PR_RUNTIME.search(visible):
        residual = PR_RUNTIME.sub("", visible)
        residual = re.sub(r"(?i)机组|燃机|录入|数据|填报|小时|当前|次数|单位|时间|运行|项目|记录|"
                          r"hours?|starts?|times?|\b(?:h|n|no|eo)\b", "", residual)
        if not re.search(r"[A-Za-z\u4e00-\u9fff]", residual):
            return "runtime_table_only"
    return None


def pr_selection(chunks, keywords):
    excluded = {chunk.key: reason for chunk in chunks if (reason := pr_noise(chunk))}
    usable = [chunk for chunk in chunks if chunk.key not in excluded and chunk.text.strip()]
    sections = extract_pr_sections(usable)
    substantive = {field: [set(part["chunk_keys"]) for part in info["passages"] if part["has_substantive_text"]]
                   for field, info in sections.items()}
    roles_by_key = defaultdict(set)
    for field, groups in substantive.items():
        for group in groups:
            for key in group:
                roles_by_key[key].add(field)
    profile = {chunk.key: keyword_hits(chunk, keywords) for chunk in usable}
    core = [chunk for chunk in usable if chunk.key in roles_by_key]
    if core:
        best = ()
        best_grade = (-1,)
        for count in range(1, min(3, len(core)) + 1):
            for selection in combinations(core, count):
                keys = {chunk.key for chunk in selection}
                complete = sum(any(group <= keys for group in groups) for groups in substantive.values())
                covered = len(set().union(*(roles_by_key[key] for key in keys)))
                passages = sum(group <= keys for groups in substantive.values() for group in groups)
                relevance = keyword_weight(set().union(*(set(profile[key]) for key in keys)))
                grade = complete, covered, passages, relevance, -count
                if grade > best_grade:
                    best, best_grade = selection, grade
        selected = list(best)
        reason = "core_section_coverage"
    else:
        ranked = sorted(usable, key=lambda c: (-keyword_weight(profile[c.key]), chunk_order(c)))
        selected = [c for c in ranked if profile[c.key]][:3] or ranked[:1]
        reason = "body_fallback_without_extractable_core_heading"
    selected.sort(key=chunk_order)
    chosen_keys = {chunk.key for chunk in selected}
    retained = {}
    for field, info in sections.items():
        complete = []
        partial = []
        for part in info["passages"]:
            keys = set(part["chunk_keys"])
            if keys <= chosen_keys:
                complete.append(part)
            elif part["has_substantive_text"] and keys & chosen_keys:
                partial.append({"heading": part["heading"], "selected_chunk_keys": [k for k in part["chunk_keys"] if k in chosen_keys],
                                "additional_chunks_required": len(keys - chosen_keys)})
        if any(part["has_substantive_text"] for part in complete):
            state = "found"
        elif partial:
            state = "partial_due_to_chunk_cap"
        elif info["status"] == "found":
            state = "found_but_not_selected_within_chunk_cap"
        else:
            state = info["status"]
        retained[field] = {"status": state, "passages": complete}
        if partial:
            retained[field]["partial_passages"] = partial
    return selected, retained, excluded, profile, roles_by_key, reason


def doc_identity(filename):
    normalized = pr_document_key(bare_name(filename))
    return re.sub(r"(_\d+)[-_.]+(?=安装|调试|检修|运行|随机检查)", r"\1", normalized)


def spec_graph_catalog(clients, cfg):
    catalog = EntityCatalog(clients, cfg)
    rows = clients.graph_query("spec_business_edges", """
MATCH (h:实体)-[r:RELATION]->(t:实体)
RETURN elementId(r) AS id, elementId(h) AS head_id, elementId(t) AS tail_id,
       h.name AS head, t.name AS tail, type(r) AS edge_type,
       r.fullType AS full_type, r.type AS main_type, r.subType AS sub_type,
       r.locations AS locations, r.source_files AS source_files
""")
    edges = ordered_edges(rows, set(), catalog.nodes, replace(cfg, priority_relations=()))
    incident = defaultdict(list)
    for edge in edges:
        for endpoint in {edge["head_id"], edge["tail_id"]}:
            incident[endpoint].append(edge)
    return catalog, incident


def spec_subgraph(question, catalog, incident, online_chunks, cfg):
    matches = []
    seeds = set()
    for name in question["kg_seed_entities"]:
        normalized = normalize_entity(name, domain_aliases=False)
        candidates = [node for node in catalog.nodes.values()
                      if normalize_entity(node["name"], domain_aliases=False) == normalized]
        filtered = [node for node in candidates if catalog.allowed(node)]
        filtered.sort(key=lambda node: (node["name"] != name, -node["degree"], node["name"], node["id"]))
        match = {"seed": name, "status": "matched" if filtered else ("filtered_node_type" if candidates else "unmatched"),
                 "nodes": [{key: node[key] for key in ("id", "name", "entity_type", "degree")} for node in filtered]}
        matches.append(match)
        seeds.update(node["id"] for node in filtered)

    expected = question["expected_relation_types"]
    targets = {doc_identity(d["filename"]) for key in ("target_manual_docs", "target_pr_docs") for d in question[key]}
    online_pairs = {(filename, chunk.chunk_id) for chunks in online_chunks.values() for chunk in chunks
                    for filename in chunk.source_files}

    def priority(edge):
        docs = {doc_identity(name) for name in edge["source_files"]} | {doc_identity(name) for name, _ in edge["locations"]}
        is_expected = any(value in (edge["relation"] or "") for value in expected)
        return (not is_expected, len(docs) < 2, -len(docs & targets), -len(docs),
                not ({edge["head_id"], edge["tail_id"]} <= seeds), not edge["locations"], edge["id"])

    direct = sorted({e["id"]: e for seed in seeds for e in incident[seed]}.values(), key=priority)
    retained = [(1, e) for e in direct[:30]]
    first_ids = {edge["id"] for _, edge in retained}
    first_vertices = {v for _, e in retained for v in (e["head_id"], e["tail_id"])} - seeds
    allowed_frontier = {node_id for node_id in first_vertices
                        if catalog.nodes[node_id]["degree"] <= cfg.second_hop_max_frontier_degree}
    second = {e["id"]: e for frontier in allowed_frontier for e in incident[frontier]
              if e["head_id"] not in seeds and e["tail_id"] not in seeds}
    used_frontier = Counter()
    for edge in sorted(second.values(), key=priority):
        vertices = [node_id for node_id in {edge["head_id"], edge["tail_id"]} & allowed_frontier
                    if used_frontier[node_id] < cfg.second_hop_neighbors_per_frontier]
        if edge["id"] in first_ids or not vertices:
            continue
        used_frontier.update(vertices)
        retained.append((2, edge))
        if len(retained) == 50:
            break
    if len(retained) < 50:
        retained.extend((1, e) for e in direct[30:30 + 50 - len(retained)])

    triples = []
    for hop, edge in sorted(retained, key=lambda item: (priority(item[1]), item[0])):
        files = set(edge["source_files"]) | {name for name, _ in edge["locations"]}
        triples.append({
            "head": edge["head"], "relation": edge["relation"] or edge["edge_type"], "tail": edge["tail"],
            "edge_id": edge["id"], "hop": hop, "source_docs": sorted({bare_name(name) for name in files}),
            "chunk_id": sorted({chunk_id for _, chunk_id in edge["locations"]}),
            "source_locations": [{"filename": bare_name(name), "chunk_id": chunk_id,
                                  "matches_spec_online_chunk": (name, chunk_id) in online_pairs}
                                 for name, chunk_id in edge["locations"]],
        })
    return matches, triples


def evidence_pack(args, clients, cfg):
    spec, questions = load_evidence_spec(args.questions)
    doc_keys = ("target_manual_docs", "target_pr_docs")
    documents = {doc["filename"]: doc for question in questions for key in doc_keys for doc in question[key]}
    online = exact_online_chunks(clients, documents)
    exact_count = sum(bool(chunks) for chunks in online.values())
    aliases = whitespace_only_aliases(clients, documents, online)
    alias_chunks = exact_online_chunks(clients, aliases.values())
    for spec_filename, indexed_filename in aliases.items():
        online[spec_filename] = alias_chunks[indexed_filename]
    catalog, incident = spec_graph_catalog(clients, cfg)
    records = []
    chunk_catalog = {}

    def register(chunk):
        item = {**chunk_metadata(chunk), "text": chunk.text}
        existing = chunk_catalog.setdefault(chunk.key, item)
        if existing != item:
            raise ValueError("chunk catalog collision")
        return chunk.key

    for question in questions:
        manual = []
        reports = []
        seen_reports = set()
        keywords = question["es_search_keywords"]
        for target in question["target_manual_docs"]:
            chunks = online[target["filename"]]
            picked = manual_selection(chunks, keywords)
            manual.append({
                **target, "actual_indexed_chunk_count": len(chunks),
                "status": ("not_found_by_exact_filename" if not chunks else "keyword_hit" if any(kw for _, kw in picked)
                           else "no_keyword_hit_in_retained_chunks" if picked else "no_nonempty_chunk"),
                "chunks": [{"chunk_key": register(chunk), "matched_keywords": matched} for chunk, matched in picked],
            })
        for target in question["target_pr_docs"]:
            filename = target["filename"]
            chunks = online[filename]
            key = doc_identity(filename)
            if key in seen_reports:
                reports.append({**target, "status": "duplicate_spec_variant_skipped", "chunks": []})
                continue
            if chunks:
                seen_reports.add(key)
            picked, sections, excluded, profile, roles, reason = pr_selection(chunks, keywords)
            reports.append({
                **target, **({"indexed_filename": aliases[filename],
                             "filename_resolution": "unique_stem_trailing_whitespace_with_same_doc_id"}
                            if filename in aliases else {}),
                "actual_indexed_chunk_count": len(chunks),
                "status": ("not_found_by_spec_filename" if not chunks else reason if picked else "no_usable_core_chunk"),
                "chunks": [{"chunk_key": register(chunk), "matched_keywords": profile[chunk.key],
                            "core_section_roles": sorted(roles[chunk.key])} for chunk in picked],
                "excluded_noise": dict(Counter(excluded.values())), "core_sections": sections,
            })
        links, triples = spec_subgraph(question, catalog, incident, online, cfg)
        stats = {
            "manual_chunks": sum(len(entry["chunks"]) for entry in manual),
            "pr_chunks": sum(len(entry["chunks"]) for entry in reports), "triples": len(triples),
        }
        identifier = question["question_id"]
        records.append({
            "question_id": identifier, "question": question["question"], "category": question.get("category"),
            "es_search_keywords": keywords, "expected_relation_types": question["expected_relation_types"],
            "manual_documents": manual, "pr_reports": reports, "kg_seed_matches": links, "graph_triples": triples,
            "counts": stats,
        })
        print(f"evidence {identifier} manual={stats['manual_chunks']} pr={stats['pr_chunks']} triples={stats['triples']}",
              file=sys.stderr, flush=True)
    return {
        "version": "v2", "spec_version": spec.get("spec_version"), "spec_sha256": hashlib.sha256(args.questions.read_bytes()).hexdigest(),
        "corpus_scope": spec["corpus_scope"], "codex_extraction_instructions": spec["codex_extraction_instructions"],
        "question_count": len(records),
        "filename_lookup": {"target_filenames": len(documents),
                                  "exact_matches": exact_count,
                                  "whitespace_only_aliases": aliases,
                                  "filenames_with_indexed_chunks": sum(bool(chunks) for chunks in online.values()),
                                  "unmatched_filenames": sorted(name for name, chunks in online.items() if not chunks)},
        "selection_notes": {
            "manual": "只有 spec 指定的精确索引文件名。每份手册按归一后的关键词覆盖数及关键词长度排名，索引非空块不超过 4 时全量。",
            "pr": "以 spec 指定文件为准。原名无命中时，仅接受唯一的扩展名前尾部空白差异，且须核对 doc_id。优先覆盖三类可读原文段落，每份最多 3 个块。纯图片、标记占位和纯运行小时表头不入包。",
            "pr_passages": "全文保存在 chunk_catalog。结构化段落保留原文文字，去掉 HTML 标签。段落跨越超过保留块时标记缺口。",
            "neo4j": "按 spec 种子归一精确链接，导出最多 50 条已过滤的业务边。优先预期关系和跨文档关系。每条边保留方向和原始来源位置。",
        },
        "question_counts": [{"question_id": record["question_id"], **record["counts"]} for record in records],
        "chunk_catalog": chunk_catalog, "questions": records,
    }


def write_evidence(path, payload, secrets):
    clean = redact(payload, secrets)
    if len(encode_json(clean)) <= 4_000_000:
        write_json(path, clean, ())
        return
    for part, group in enumerate((clean["questions"][:25], clean["questions"][25:]), 1):
        ids = {q["question_id"] for q in group}
        keys = {chunk["chunk_key"] for q in group for field in ("manual_documents", "pr_reports")
                for source in q[field] for chunk in source["chunks"]}
        result = {**clean, "part": part, "total_parts": 2, "question_count": len(group),
                  "question_counts": [row for row in clean["question_counts"] if row["question_id"] in ids],
                  "questions": group, "chunk_catalog": {key: clean["chunk_catalog"][key] for key in sorted(keys)}}
        write_json(path.with_name(f"{path.stem}_part{part}{path.suffix}"), result, ())



def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--settings", type=Path, help="Object of SettingsV2 field overrides")
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--graph-log-dir", type=Path, default=GRAPH_LOG_DIR)
    parser.add_argument("--cache-dir", type=Path)
    modes = parser.add_subparsers(dest="command", required=True)
    old = modes.add_parser("regression")
    old.add_argument("--formal", type=Path, required=True)
    old.add_argument("--coverage", type=Path, required=True)
    old.add_argument("--repeat", type=int, default=1, help="Hybrid retrieval checks per question")
    new = modes.add_parser("evidence")
    new.add_argument("--questions", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    overrides = read_json(args.settings) if args.settings else {}
    if args.command == "evidence":
        overrides = {"exclude_node_types": ("检修人员", "运行数据"), "exclude_entity_names": (), **overrides}
    elif args.repeat < 1:
        raise ValueError("repeat must be positive")
    settings = SettingsV2(**overrides)
    os.umask(0o077)
    guard_schema = args.command == "regression"
    try:
        with ClientsV2(args.source_root, args.graph_log_dir, settings.request_timeout) as clients:
            before = live_version(clients, schema=guard_schema)
            clients.open_text_snapshot()
            if args.command == "regression":
                payload = regression(args, clients, settings, before, clients.generation_defaults())
            else:
                payload = evidence_pack(args, clients, settings)
            if live_version(clients, schema=guard_schema) != before:
                raise ServiceError("snapshot", "changed_during_retrieval")
            payload["snapshot"] = {"es_index": ES_INDEX, "neo4j_database": GRAPH_DATABASE,
                                   "indexed_chunks": sum(s["live_docs"] for s in before["es"]["primaries"].values()),
                                   "stable_during_export": True,
                                   "finished_at_utc": datetime.now(timezone.utc).isoformat()}
            secrets = set(secret_values(clients._maint_config()))
            if args.command == "regression":
                secrets.update(secret_values(clients._chat_config()))
            secrets = sorted(secrets, key=len, reverse=True)
        if args.command == "regression":
            write_json(args.output, payload, secrets)
        else:
            write_evidence(args.output, payload, secrets)
    except ServiceError as error:
        print(f"{error.stage}: {error.code}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


