"""Read-only MAINT retrieval and answer generation for the v3.0 evaluation."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from dataclasses import asdict
import json
from pathlib import Path
import time

import v21_helpers as base
from conference_experiments import judge
from conference_experiments.clients import Generation, GRAPH_LOG_DIR, SOURCE_ROOT
from conference_experiments.retrieval_v2 import (
    ClientsV2, EntityCatalog, PROMPT_VERSION_V2, SYSTEM_PROMPT_V2, QuestionRetrievalV2,
    SettingsV2, build_context_v2, pr_document_key, source_kind,
)
from conference_experiments.runner import TEXT_HEADER, TRIPLE_HEADER, prompt_messages

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
OLD = ROOT / "eval50_v21_run"
ABLATION = ROOT / "eval50_v22_ablation"
INPUTS = OUT / "inputs"
PROTOCOL = INPUTS / "protocol.json"
NEW_ROWS = OUT / "new_generations.jsonl"
GEN_ROWS = OUT / "eval50_v30_generations.jsonl"
FREEZE = OUT / "generation_config.json"
SNAPSHOT = OUT / "snapshot.json"
SMOKE_REPORT = OUT / "smoke_check.json"
IDS = base.IDS
SMOKE = ("Q01", "Q20", "Q48")
RERUN = ("kg-rag", "hybrid")
REUSE = ("llm-only", "text-rag")
DOC = "SGC.SD.SE-203002-PR-003_0-调试.大唐佛山2号燃机RDS副推腔室无法正常保压问题.md"
NEW_SETTINGS = {"resolve_provenance_aliases": True, "adaptive_triple_gating": True, "short_query_max_chars": 40}


def read(path):
    return judge.read_json(path)


def source_hashes():
    hashes = {}
    pairs = (
        (OLD, ("eval50_v21_generations.jsonl", "eval50_v21_judge_raw.jsonl", "generation_config.json",
               "judge_config.json", "judge_prompt.md", "snapshot.json", "eval50_v21_summary.json")),
        (ABLATION, ("eval50_v22_generations.jsonl", "eval50_v22_judge_raw.jsonl", "generation_config.json",
                    "judge_config.json", "snapshot.json", "eval50_v22_ablation_summary.json")),
        (base.PROJECT / "results" / "formal-vllm-20261127", ("answers_full.jsonl", "freeze.json", "integrity.json")),
        (base.PROJECT / "results" / "judge-formal-qwen4-max-20261127-v2", ("judge_scores_raw.jsonl", "judge_config.json")),
    )
    for path, filenames in pairs:
        hashes.update({f"{path.name}/{name}": judge.file_sha(path / name) for name in filenames})
    return hashes


def dataset():
    rows = base.lines(ROOT / "eval_set_50.jsonl")
    base.validate_dataset(rows)
    return {row["question_id"]: row for row in rows}


def evidence(messages, question):
    if len(messages) != 2 or messages[0] != {"role": "system", "content": SYSTEM_PROMPT_V2}:
        raise RuntimeError("unexpected generation message envelope")
    prefix = prompt_messages(question, "")[1]["content"]
    user = messages[1]
    if user["role"] != "user" or not user["content"].startswith(prefix):
        raise RuntimeError("generation message does not match the frozen question")
    context = user["content"][len(prefix):]
    if not context or context.startswith(TEXT_HEADER):
        return context, context
    if not context.startswith(TRIPLE_HEADER):
        raise RuntimeError("unexpected evidence layout")
    _, delimiter, passages = context.partition("\n\n" + TEXT_HEADER)
    return context, TEXT_HEADER + passages if delimiter else ""


def checked_evidence(row, messages, generation):
    digest = judge.sha(judge.encode({"messages": messages, "generation": generation}).encode())
    if digest != row["request_sha256"]:
        raise RuntimeError(f"{row['question_id']} {row['mode']}: generation request hash mismatch")
    context, passages = evidence(messages, row["question"])
    if row["mode"] == "llm-only" and context or len(context) != row.get("context_chars", 0):
        raise RuntimeError("generation context length differs from its checkpoint")
    return context, passages


def setup():
    questions = dataset()
    prior = read(OLD / "generation_config.json")
    ablation = read(ABLATION / "generation_config.json")
    snapshot = read(OLD / "snapshot.json")
    current_snapshot = read(ABLATION / "snapshot.json")
    hashes = source_hashes()
    for directory, summary in ((OLD, "eval50_v21_summary.json"), (ABLATION, "eval50_v22_ablation_summary.json")):
        for name, digest in read(directory / summary)["artifact_sha256"].items():
            if hashes[f"{directory.name}/{name}"] != digest:
                raise RuntimeError(f"frozen artifact changed: {directory.name}/{name}")
    if not snapshot["es_stable"] or not snapshot["neo4j_stable"] or not all(current_snapshot["matches_v21"].values()) or (
        prior["database_version"] != snapshot["before"] or snapshot["before"] != snapshot["after"]
        or current_snapshot["before"] != snapshot["before"] or current_snapshot["after"] != snapshot["before"]
    ):
        raise RuntimeError("frozen snapshots do not match")
    if prior["dataset_sha256"] != judge.file_sha(ROOT / "eval_set_50.jsonl") or (
        prior["generation"] != ablation["generation"] or prior["generation_system_prompt"] != SYSTEM_PROMPT_V2
    ):
        raise RuntimeError("frozen generation configuration does not match")
    settings = {**ablation["settings_v2"], **NEW_SETTINGS}
    if json.loads(judge.encode(asdict(SettingsV2(**settings)))) != settings:
        raise RuntimeError("v3.0 settings did not validate")
    frozen = base.lines(OLD / "eval50_v21_generations.jsonl")
    if len(frozen) != 200 or {(r["question_id"], r["mode"]) for r in frozen} != {(q, m) for q in IDS for m in base.MODES}:
        raise RuntimeError("expected 200 unique historical generations")
    verified = []
    for row in frozen:
        if row["mode"] not in REUSE:
            continue
        q = row["question_id"]
        if row["question"] != questions[q]["问题"] or row["status"] != "ok" or row["finish_reason"] != "stop":
            raise RuntimeError(f"{q}: invalid historical generation")
        prepared = read(INPUTS / "v21_prepared" / f"{q}.json")[row["mode"]]
        _, passages = checked_evidence(row, prepared["messages"], prior["generation"])
        verified.append({"generation": row, "passages": passages})
    base.frozen(INPUTS / "reused_generations.json", verified)
    base.frozen(INPUTS / "questions.json", [{"question_id": q, "category": row["category"], "question": row["问题"]}
                                           for q, row in questions.items()])
    base.frozen(PROTOCOL, {
        "settings": settings, "previous_settings": ablation["settings_v2"], "previous_generation": prior,
        "snapshot": snapshot["before"], "source_hashes": hashes,
        "route": read(OLD / "inputs" / "formal_baseline.json")["backend"],
        "reused_request_hashes_verified": len(verified),
    })
    print("frozen inputs and all 100 reused generation request hashes validated", flush=True)
    return 0


def prepare(question, clients, settings, selection, catalog):
    q = question["question"]
    search = QuestionRetrievalV2(clients, settings, selection, q, catalog)
    inputs = {}
    for mode in RERUN:
        started = time.perf_counter()
        result = search.run(mode)
        context, messages = build_context_v2(result, settings, q)
        by_key = {hit.chunk.key: hit.chunk for hit in result.chunks}
        sources = []
        for item in context["chunks"]:
            chunk = by_key[item["key"]]
            sources.extend({"chunk_key": chunk.key, "filename": name, "chunk_id": chunk.chunk_id,
                            "source_kind": source_kind(name, chunk.section_path)}
                           for name in chunk.source_files or ("",))
        graph = search.trace["graph"]
        fields = {"alias_resolved_locations": graph.get("alias_resolved_locations", 0),
                  "alias_resolved_document_only_locations": graph.get("alias_resolved_document_only_locations", 0),
                  "alias_resolved_samples": graph.get("alias_resolved_samples", []),
                  "alias_resolved_edge_ids": graph.get("alias_resolved_edge_ids", []),
                  "alias_resolved_targets": graph.get("alias_resolved_targets", [])}
        headers = {base.LABELS[c["source_kind"]] + (" " + c["filename"] if c["filename"] else "") for c in sources}
        inputs[mode] = {"messages": messages, "record": {
            **question, "mode": mode, "prompt_version": PROMPT_VERSION_V2, "retrieval_version": "v3.0",
            "retrieval_status": result.status, "retrieval_reason": result.reason,
            "retrieval_elapsed_s": round(time.perf_counter() - started, 6),
            "selected_entities": [{k: n[k] for k in ("name", "entity_type", "match_kind")}
                                  for n in graph.get("selected_entities", [])],
            "hop_edge_counts": graph.get("hop_edge_counts", {}), "triples_in_context": context["triple_count"],
            "chunks_in_context": context["chunk_count"], "context_chars": context["length_chars"],
            "context_chunk_sources": sources, "context_truncation": context["truncation"],
            "source_labels_in_context_headers": sorted({base.LABELS[c["source_kind"]] for c in sources}),
            "context_source_headers_valid": all(header in context["text"] for header in headers),
            "entity_vector_error": graph.get("entity_vector_error"), **fields,
            **({"adaptive_triple_gate": search.trace["adaptive_triple_gate"]} if mode == "hybrid" else {}),
        }}
    return {"inputs": inputs, "graph": search.trace["graph"], "hybrid_final": search.trace["hybrid_final"]}


def new_records():
    return [read(p) for q in IDS for m in RERUN
            if (p := OUT / "generation_checkpoints" / f"{q}-{m}.json").exists()]


def smoke_digest(rows):
    rows = [r for r in rows if r["question_id"] in SMOKE]
    return judge.sha(judge.encode(rows).encode())


def approved(rows):
    report = read(SMOKE_REPORT)
    if not report["passed"] or report["smoke_rows_sha256"] != smoke_digest(rows) or (
        report["generation_config_sha256"] != judge.file_sha(FREEZE)
    ):
        raise RuntimeError("missing v3.0 smoke approval or its frozen records changed")


def generate(full, workers):
    protocol = read(PROTOCOL)
    settings = SettingsV2(**protocol["settings"])
    prior = protocol["previous_generation"]
    generation = Generation(**prior["generation"])
    qids = IDS if full else SMOKE
    if full:
        approved(new_records())
    prep, records = OUT / "prepared", OUT / "generation_checkpoints"
    for directory in (prep, records):
        directory.mkdir(exist_ok=True)
    with judge.lock_run(OUT / "generation.lock"), ClientsV2(SOURCE_ROOT, GRAPH_LOG_DIR, settings.request_timeout) as clients:
        before = base.live_version(clients, schema=True)
        if before != protocol["snapshot"]:
            raise RuntimeError("live ES/Neo4j snapshot differs from v2.1/v2.2")
        pit = clients.open_text_snapshot()
        if base.live_version(clients, schema=True) != before:
            raise RuntimeError("database changed while opening PIT")
        cfg, registration = base.backend(clients, protocol["route"])
        selection = clients.generation_defaults()
        if registration != prior["model_registration"] or asdict(selection) != prior["entity_selection_generation"]:
            raise RuntimeError("generation or entity selection model differs from v2.1")
        index = clients.provenance_catalog()
        base.frozen(OUT / "es_provenance_manifest.json", {
            "file_count": len(index.files), "filename_chunk_pair_count": sum(map(len, index.files.values())),
            "single_chunk_pr_txt": sorted(index.single_chunk_pr_txt),
            "files": {name: sorted(ids) for name, ids in sorted(index.files.items())},
        })
        code = {p.name: judge.file_sha(p) for p in sorted((OUT / "frozen_code" / "conference_experiments").glob("*.py"))}
        if any(code.get(name) != digest for name, digest in prior["code_sha256"].items() if name != "retrieval_v2.py"):
            raise RuntimeError("non-retrieval dependencies differ from v2.1")
        base.frozen(FREEZE, {
            "retrieval_version": "v3.0", "settings": protocol["settings"], "generation": asdict(generation),
            "generation_system_prompt": SYSTEM_PROMPT_V2, "prompt_version": PROMPT_VERSION_V2,
            "database_version": before, "model_registration": registration, "entity_selection_generation": asdict(selection),
            "dataset_sha256": prior["dataset_sha256"], "code_sha256": code, "runner_sha256": judge.file_sha(Path(__file__)),
            "questions_sha256": judge.file_sha(INPUTS / "questions.json"),
            "provenance_manifest_sha256": judge.file_sha(OUT / "es_provenance_manifest.json"),
        })
        catalog, pending = EntityCatalog(clients, settings, OUT / "embedding_cache"), {}

        def finish(done):
            for future in done:
                question_id, mode = pending.pop(future)
                row = future.result()
                print(question_id, mode, row["status"], row["finish_reason"], flush=True)
            base.export(NEW_ROWS, new_records())

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for question in read(INPUTS / "questions.json"):
                q = question["question_id"]
                if q not in qids:
                    continue
                path = prep / f"{q}.json"
                if path.exists():
                    prepared = read(path)
                else:
                    prepared, errors = base.retry(lambda: prepare(question, clients, settings, selection, catalog))
                    if prepared is None:
                        judge.save(OUT / "generation_failure.json", {"question_id": q, "errors": errors})
                        raise RuntimeError(f"{q}: retrieval failed: {errors}")
                    judge.save(path, prepared)
                for mode in RERUN:
                    future = pool.submit(base.generation_record, prepared["inputs"][mode], records / f"{q}-{mode}.json",
                                         generation, cfg, settings.request_timeout)
                    pending[future] = (q, mode)
                if len(pending) >= workers * 2:
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    finish(done)
            for future in as_completed(list(pending)):
                finish((future,))
        after = base.live_version(clients, schema=True)
        base.backend(clients, protocol["route"])
        matches = {k: before[k] == after[k] == protocol["snapshot"][k] for k in ("es", "neo4j")}
        sessions = read(SNAPSHOT)["sessions"] if SNAPSHOT.exists() else []
        judge.save(SNAPSHOT, {"before": before, "after": after, "matches_frozen": matches, "sessions": [*sessions,
            {"scope": "full" if full else "smoke", "matches_frozen": matches, "pit_sha256": pit, "finished_at_utc": judge.now()}]})
        return int(not all(matches.values()) or sum(r["status"] == "ok" for r in new_records() if r["question_id"] in qids) != len(qids) * 2)


def txt_files(row, canonical):
    return {entry["filename"] for entry in row["context_chunk_sources"] if entry["filename"] in canonical}


def smoke():
    rows = base.lines(NEW_ROWS)
    got = {(r["question_id"], r["mode"]): r for r in rows}
    if set(got) != {(q, m) for q in SMOKE for m in RERUN} or len(rows) != 6:
        raise RuntimeError("expected six v3.0 smoke rows")
    q01, q20, q48 = got["Q01", "kg-rag"], got["Q20", "hybrid"], got["Q48", "hybrid"]
    canonical = set(read(OUT / "es_provenance_manifest.json")["single_chunk_pr_txt"])
    prior_q01, = [r for r in base.lines(OLD / "eval50_v21_generations.jsonl")
                  if (r["question_id"], r["mode"]) == ("Q01", "kg-rag")]
    q20_chunks = sorted({c["chunk_id"] for c in q20["context_chunk_sources"]
                         if pr_document_key(c["filename"]) == pr_document_key(DOC)}, key=str)
    before = txt_files(prior_q01, canonical)
    after = txt_files(q01, canonical)
    checks = {
        "q01_adds_canonical_txt_and_resolves_aliases": bool(after - before and q01["alias_resolved_locations"]),
        "q20_long_query_and_more_than_two_pr_chunks": not q20["triples_in_context"] and
            not q20["adaptive_triple_gate"]["include_triples"] and len(q20_chunks) > 2,
        "q48_short_query_includes_triples": q48["adaptive_triple_gate"]["include_triples"] and q48["triples_in_context"] > 0,
        "snapshots_match": all(read(SNAPSHOT)["matches_frozen"].values()),
        "valid_generations": all(r["status"] == "ok" and r["finish_reason"] == "stop" and r["context_source_headers_valid"]
                                 for r in rows),
    }
    report = {"passed": all(checks.values()), "checks": checks, "q01_txt_before": sorted(before),
              "q01_txt_after": sorted(after), "q01_alias_resolved": q01["alias_resolved_locations"],
              "q20_pr_chunks": q20_chunks, "q48_triples_in_context": q48["triples_in_context"],
              "smoke_rows_sha256": smoke_digest(rows), "generation_config_sha256": judge.file_sha(FREEZE)}
    judge.save(SMOKE_REPORT, report)
    print(judge.encode(report), flush=True)
    return int(not report["passed"])


def merge():
    new = base.lines(NEW_ROWS)
    approved(new)
    generations = read(FREEZE)["generation"]
    reused = read(INPUTS / "reused_generations.json")
    joined = {(a["generation"]["question_id"], a["generation"]["mode"]): a["generation"] for a in reused}
    passages = {(a["generation"]["question_id"], a["generation"]["mode"]): a["passages"] for a in reused}
    if len(joined) != 100 or len(new) != 100 or len({(r["question_id"], r["mode"]) for r in new}) != 100:
        raise RuntimeError("expected 100 new and 100 reused generations")
    for row in new:
        q, mode = row["question_id"], row["mode"]
        if mode not in RERUN or row["status"] != "ok" or row["finish_reason"] != "stop":
            raise RuntimeError(f"{q} {mode}: failed new generation")
        messages = read(OUT / "prepared" / f"{q}.json")["inputs"][mode]["messages"]
        _, wording = checked_evidence(row, messages, generations)
        joined[q, mode] = row
        passages[q, mode] = wording
    order = [(q, mode) for q in IDS for mode in base.MODES]
    if set(joined) != set(order):
        raise RuntimeError("v3.0 generation matrix is incomplete")
    base.export(GEN_ROWS, [joined[k] for k in order])
    base.export(OUT / "judge_contexts.jsonl", [{"question_id": q, "mode": mode, "passages": passages[q, mode],
                "generation_request_sha256": joined[q, mode]["request_sha256"]} for q, mode in order])
    print("merged 100 verified frozen answers and 100 new generations", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("setup", "generate", "smoke-check", "merge"))
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.workers <= 12:
        parser.error("--workers must be 1 to 12")
    if args.command == "generate":
        return generate(args.full, args.workers)
    return {"setup": setup, "smoke-check": smoke, "merge": merge}[args.command]()


if __name__ == "__main__":
    raise SystemExit(main())
