"""Isolated v2.1 evaluation, with durable generation and blind scoring checkpoints."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random
from statistics import mean, median, stdev
import sys
import time
from urllib.parse import urlsplit

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[1] / "intelligent_KG_System_code_conference"
sys.path.insert(0, str(OUT / "frozen_code" if (OUT / "frozen_code").exists() else PROJECT))
from conference_experiments import judge
from conference_experiments.clients import Generation, GRAPH_LOG_DIR, LiveClients, SOURCE_ROOT, ServiceError
from conference_experiments.export_v2 import live_version
from conference_experiments.retrieval_v2 import (
    ClientsV2, EntityCatalog, PROMPT_VERSION_V2, RETRIEVAL_VERSION, SYSTEM_PROMPT_V2,
    QuestionRetrievalV2, SettingsV2, build_context_v2, source_kind,
)

MODES = judge.MODES
SMOKE = ("Q01", "Q43")
IDS = tuple(f"Q{i:02}" for i in range(1, 51))
LABELS = {"overhaul_manual": "[大修手册]", "field_pr": "[现场PR案例]", "unclassified": "[未分类来源]"}
GEN_FILE = OUT / "eval50_v21_generations.jsonl"
SCORE_FILE = OUT / "eval50_v21_judge_raw.jsonl"
SETTINGS = OUT / "inputs" / "regression.json"
SOURCE = OUT.parent / "eval_set_50.jsonl"
FREEZE = OUT / "generation_config.json"
SNAPSHOT = OUT / "snapshot.json"
GENERATOR = "deepseek-v4-flash"
SEED = 20261130


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def export(path, rows):
    judge.atomic_lines(path, (judge.encode(row) + "\n" for row in rows))


def frozen(path, expected):
    if path.exists():
        if judge.read_json(path) != expected:
            raise RuntimeError(f"frozen configuration differs: {path.name}")
    else:
        judge.save(path, expected)


def validate_dataset(rows):
    if tuple(row["question_id"] for row in rows) != IDS or Counter(row["category"][0] for row in rows) != Counter(A=18, B=12, C=12, D=8):
        raise RuntimeError("unexpected assessment question IDs or categories")
    if any(not row["问题"].strip() or not row["参考原文"].strip()
           or row["参考答案"].count("【核心评分要点】") != 1 for row in rows):
        raise RuntimeError("missing question, reference text, or score points")


def setup():
    rows = lines(SOURCE)
    validate_dataset(rows)
    inputs = OUT / "inputs"
    inputs.mkdir(exist_ok=True)
    questions = [{"question_id": r["question_id"], "category": r["category"], "question": r["问题"]} for r in rows]
    frozen(inputs / "questions.json", questions)
    frozen(inputs / "dataset_hashes.json", {"eval_set_sha256": judge.file_sha(SOURCE)})
    regression = judge.read_json(OUT.parent / "05_v2_regression_check.json")
    expected = json.loads(judge.encode(asdict(SettingsV2())))
    if regression["settings_v2"] != expected or regression["version"] != RETRIEVAL_VERSION or (
        regression["system_prompt"], regression["prompt_version"]
    ) != (SYSTEM_PROMPT_V2, PROMPT_VERSION_V2):
        raise RuntimeError("retrieval configuration differs from accepted regression")
    frozen(SETTINGS, {key: regression[key] for key in ("settings_v2", "version", "prompt_version", "system_prompt", "snapshot")})
    prior = PROJECT / "results" / "formal-vllm-20261127" / "freeze.json"
    manifest = judge.read_json(prior)
    if manifest["generation"] != {"model": GENERATOR, "temperature": 0.0, "max_tokens": 4096}:
        raise RuntimeError("unexpected formal generation parameters")
    frozen(inputs / "formal_baseline.json", {key: manifest[key] for key in ("generation", "backend", "database_version", "run_id")})
    print("validated 50 questions, regression SettingsV2, prompts and original generation settings", flush=True)


class DirectClient(LiveClients):
    def __init__(self, cfg, timeout):
        super().__init__(SOURCE_ROOT, GRAPH_LOG_DIR, timeout)
        self._chat = cfg

    def __enter__(self):
        import requests
        super().__enter__()
        self._http = self._stack.enter_context(requests.Session())
        self._http.trust_env = False
        return self

    def _post(self, endpoint, cfg, payload, stage, *, stream=False):
        if endpoint == "/chat/completions" and stream:
            payload = {**payload, "stream_options": {"include_usage": True}}
        return super()._post(endpoint, cfg, payload, stage, stream=stream)


def backend(clients, baseline):
    import requests
    cfg = clients._maint_config()["llm"]["remote_api"]
    base = cfg["base_url"].rstrip("/")
    url = urlsplit(base)
    if url.scheme != "http" or url.hostname not in ("10.12.1.191", "127.0.0.1", "localhost") or (
        url.port, url.path, cfg["model_name"]
    ) != (8001, "/v1", GENERATOR) or url.username or url.password or url.query or url.fragment:
        raise RuntimeError("unexpected direct vLLM route")
    if base + "/chat/completions" != baseline["endpoint"]:
        raise RuntimeError("vLLM endpoint differs from original formal run")
    try:
        with requests.Session() as session:
            session.trust_env = False
            response = session.get(base + "/models", headers={"Authorization": "Bearer " + cfg["api_key"]}, timeout=15)
            response.raise_for_status()
            registered, = [m for m in response.json()["data"] if m["id"] == GENERATOR]
    except (requests.RequestException, ValueError, KeyError):
        raise RuntimeError("cannot verify vLLM model registration") from None
    model = {key: registered[key] for key in baseline["registered_model"]}
    if model != baseline["registered_model"]:
        raise RuntimeError("vLLM model registration differs from original formal run")
    return cfg, model


def retry(fun, tries=4):
    errors = []
    retry_codes = {"408", "425", "429", "500", "502", "503", "504", "ReadTimeout", "ConnectTimeout",
                   "ConnectionError", "ConnectionTimeout", "SessionExpired", "ServiceUnavailable",
                   "ChunkedEncodingError", "incomplete_stream", "empty_response"}
    for attempt in range(tries):
        try:
            return fun(), errors
        except ServiceError as exc:
            errors.append({"stage": exc.stage, "code": exc.code})
            if attempt + 1 == tries or exc.code not in retry_codes:
                return None, errors
            time.sleep(min(2 ** attempt, 8))


def prepare(question, clients, settings, catalog, selection):
    text = question["question"]
    search = QuestionRetrievalV2(clients, settings, selection, text, catalog)
    prepared = {}
    for mode in MODES:
        start = time.perf_counter()
        result = search.run(mode)
        context, messages = build_context_v2(result, settings, text)
        hits = {hit.chunk.key: hit.chunk for hit in result.chunks}
        sources = []
        for chunk in context["chunks"]:
            hit = hits[chunk["key"]]
            sources.extend({"chunk_key": hit.key, "filename": f, "chunk_id": hit.chunk_id,
                            "source_kind": source_kind(f, hit.section_path)}
                           for f in (hit.source_files or ("",)))
        graph = search.trace.get("graph", {}) if mode in ("kg-rag", "hybrid") else {}
        record = {**question, "mode": mode, "prompt_version": PROMPT_VERSION_V2,
                  "retrieval_status": result.status, "retrieval_reason": result.reason,
                  "retrieval_elapsed_s": round(time.perf_counter() - start, 6)}
        if mode != "llm-only":
            record.update(
                selected_entities=[{k: entity[k] for k in ("name", "entity_type", "match_kind")}
                                   for entity in graph.get("selected_entities", [])],
                hop_edge_counts=graph.get("hop_edge_counts", {}),
                triples_in_context=context["triple_count"], chunks_in_context=context["chunk_count"],
                context_chars=context["length_chars"], context_chunk_sources=sources,
                context_truncation=context["truncation"],
                source_labels_in_context_headers=sorted({LABELS[src["source_kind"]] for src in sources
                    if (LABELS[src["source_kind"]] + (" " + src["filename"] if src["filename"] else "")) in context["text"]}),
                context_source_headers_valid=all(
                    LABELS[src["source_kind"]] + (" " + src["filename"] if src["filename"] else "") in context["text"]
                    for src in sources
                ),
                entity_vector_error=graph.get("entity_vector_error"),
            )
        elif context["text"] or context["chunks"] or context["triples"]:
            raise RuntimeError("llm-only context was not empty")
        prepared[mode] = {"record": record, "messages": messages}
    return prepared


def generation_record(inp, path, generation, cfg, timeout):
    messages = inp["messages"]
    request_sha = judge.sha(judge.encode({"messages": messages, "generation": asdict(generation)}).encode())
    previous = judge.read_json(path) if path.exists() else {}
    if previous and previous["request_sha256"] != request_sha:
        raise RuntimeError("generation checkpoint request mismatch")
    if previous.get("status") == "ok":
        return previous

    def call():
        with DirectClient(cfg, timeout) as gateway:
            return gateway.chat(messages, generation, "generation")

    started = time.perf_counter()
    response, errors = retry(call)
    finish = response.finish_reason if response else None
    status = "ok" if finish == "stop" else "error"
    record = {**inp["record"], "answer": response.text if response else "", "model": generation.model,
              "status": status, "finish_reason": finish, "generation_truncated": finish == "length",
              "usage": response.usage if response else None, "request_sha256": request_sha,
              "elapsed_s": round(time.perf_counter() - started, 6),
              "attempt_errors": previous.get("attempt_errors", []) + errors,
              "error": None if status == "ok" else (errors[-1] if errors else {"stage": "generation", "code": f"finish_{finish}"})}
    judge.save(path, record)
    return record


def current_generations(checkpoints):
    return [judge.read_json(p) for q in IDS for m in MODES
            if (p := checkpoints / f"{q}-{m}.json").exists()]


def enforce_smoke_approval():
    approval = judge.read_json(OUT / "smoke_check.json")
    smoke = [row for row in lines(GEN_FILE) if row["question_id"] in SMOKE]
    if not approval.get("passed") or approval["generation_config_sha256"] != judge.file_sha(FREEZE) or (
        approval["generation_rows_sha256"] != judge.sha(judge.encode(smoke).encode())
    ):
        raise RuntimeError("smoke approval missing or does not match generation checkpoints")


def generate(full, workers, cache):
    inputs = OUT / "inputs"
    questions = judge.read_json(inputs / "questions.json")
    baseline = judge.read_json(inputs / "formal_baseline.json")
    accepted = judge.read_json(SETTINGS)
    settings = SettingsV2(**accepted["settings_v2"])
    if json.loads(judge.encode(asdict(SettingsV2()))) != accepted["settings_v2"]:
        raise RuntimeError("retrieval defaults changed")
    generation = Generation(**baseline["generation"])
    prepared_dir, checkpoints = OUT / "prepared", OUT / "generation_checkpoints"
    for directory in (prepared_dir, checkpoints):
        directory.mkdir(exist_ok=True)
    if full:
        enforce_smoke_approval()
    query_ids = IDS if full else SMOKE
    with judge.lock_run(OUT / "generation.lock"), ClientsV2(SOURCE_ROOT, GRAPH_LOG_DIR, settings.request_timeout) as clients:
        before = live_version(clients, schema=True)
        pit_identifier = clients.open_text_snapshot()
        if live_version(clients, schema=True) != before:
            raise RuntimeError("database changed while opening PIT")
        cfg, registered = backend(clients, baseline["backend"])
        selection = clients.generation_defaults()
        frozen(FREEZE, {
            "settings_v2": accepted["settings_v2"], "retrieval_version": RETRIEVAL_VERSION,
            "prompt_version": PROMPT_VERSION_V2, "generation_system_prompt": SYSTEM_PROMPT_V2,
            "generation": asdict(generation), "entity_selection_generation": asdict(selection),
            "model_registration": registered, "questions_sha256": judge.file_sha(inputs / "questions.json"),
            "dataset_sha256": judge.read_json(inputs / "dataset_hashes.json")["eval_set_sha256"],
            "code_sha256": {p.name: judge.file_sha(p) for p in sorted((OUT / "frozen_code" / "conference_experiments").glob("*.py"))},
            "runner_sha256": judge.file_sha(Path(__file__)), "database_version": before,
        })
        catalog = EntityCatalog(clients, settings, cache)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for question in questions:
                identifier = question["question_id"]
                if identifier not in query_ids:
                    continue
                path = prepared_dir / f"{identifier}.json"
                if path.exists():
                    prepared = judge.read_json(path)
                else:
                    prepared, errors = retry(lambda: prepare(question, clients, settings, catalog, selection))
                    if prepared is None:
                        judge.save(OUT / "last_retrieval_failure.json", {"question_id": identifier, "errors": errors})
                        raise RuntimeError(f"{identifier}: retrieval failed ({errors[-1]})")
                    judge.save(path, prepared)
                futures = {pool.submit(generation_record, prepared[m], checkpoints / f"{identifier}-{m}.json", generation,
                                       cfg, settings.request_timeout): m for m in MODES}
                outputs = [future.result() for future in as_completed(futures)]
                export(GEN_FILE, current_generations(checkpoints))
                print(identifier, ", ".join(f"{r['mode']}={r['status']}/{r['finish_reason']}" for r in outputs), flush=True)
        after = live_version(clients, schema=True)
        backend(clients, baseline["backend"])
        checks = {key: before[key] == after[key] for key in ("es", "neo4j")}
        rows = current_generations(checkpoints)
        previous = judge.read_json(SNAPSHOT) if SNAPSHOT.exists() else {"sessions": []}
        judge.save(SNAPSHOT, {"es_stable": checks["es"], "neo4j_stable": checks["neo4j"],
            "matches_formal_122": {key: before[key] == baseline["database_version"][key] for key in checks},
            "before": before, "after": after, "sessions": [*previous["sessions"],
                {"scope": "full" if full else "smoke", "pit_id_sha256": pit_identifier, "stable": checks,
                 "records": len(rows), "finished_at": judge.now()}]})
        return int(not all(checks.values()) or sum(r["status"] == "ok" for r in rows if r["question_id"] in query_ids) != len(query_ids) * 4)


def scoring_jobs(data, generations):
    by_key = {(row["question_id"], row["mode"]): row for row in generations}
    for order, (qid, mode) in enumerate(scoring_order(), 1):
        row = by_key.get((qid, mode))
        if not row or row["status"] != "ok":
            continue
        src = data[qid]
        aid = f"{qid}-{mode}"
        blind = judge.sha(f"eval50-v21|{aid}".encode())[:16]
        ref = judge.Reference(src["问题"], src["参考原文"], src["参考答案"])
        yield judge.Job(blind, qid, aid, mode, ref, row["answer"], order)


def scoring_order():
    rng = random.Random(SEED)
    first = [(q, mode) for q in SMOKE for mode in MODES]
    rest = [(q, mode) for q in IDS if q not in SMOKE for mode in MODES]
    rng.shuffle(first)
    rng.shuffle(rest)
    return first + rest


def validate_scored(row, job, prompt):
    messages = judge.prompt_for(job, prompt)
    response = row["provider_response"]
    choice = response["choices"][0]
    if any(row.get(k) != v for k, v in judge.task_metadata(job).items()) or (
        row["messages"] != messages or row["request_sha256"] != judge.request_hash(messages)
        or row["status"] != "ok" or row["response_model"] != judge.MODEL
        or response["model"] != judge.MODEL or not row["response_id"] or response["id"] != row["response_id"]
        or choice["finish_reason"] != "stop" or json.loads(choice["message"]["content"]) != row["scores"]
        or judge.validate_score(row["scores"]) != row["total_score"]
    ):
        raise RuntimeError(f"{job.blind_id}: invalid judge record")
    fields = json.loads(messages[1]["content"])
    if fields["参考答案"] != job.reference.answer or len(fields) != 4:
        raise RuntimeError(f"{job.blind_id}: Judge reference answer or scoring points were altered")


def score(full, workers):
    project_prompt = judge.PROMPT_PATH.read_text(encoding="utf-8").strip()
    if judge.PROMPT_VERSION != "maint-judge-v2.1" or "辅助裁判核对出处" not in project_prompt:
        raise RuntimeError("the approved judge v2.1 prompt is required")
    key = os.environ["DASHSCOPE_API_KEY"].strip()
    address = judge.check_endpoint(os.environ["DASHSCOPE_BASE_URL"])
    if not key:
        raise RuntimeError("missing Judge API key")
    data = lines(SOURCE)
    validate_dataset(data)
    launch = judge.read_json(FREEZE)
    if launch["dataset_sha256"] != judge.file_sha(SOURCE) or judge.MODEL == launch["generation"]["model"]:
        raise RuntimeError("judge dataset or independent model mismatch")
    if full:
        enforce_smoke_approval()
    generations = lines(GEN_FILE)
    expected = 200 if full else 8
    if len(generations) != expected or len({(r["question_id"], r["mode"]) for r in generations}) != expected or (
        any(r["status"] != "ok" or r["finish_reason"] != "stop" for r in generations)
    ):
        raise RuntimeError("generation records are incomplete or invalid for requested scoring phase")
    jobs = list(scoring_jobs({r["question_id"]: r for r in data}, generations))
    if len(jobs) != expected:
        raise RuntimeError("incomplete scoring schedule")
    for job in jobs:
        if json.loads(judge.prompt_for(job, project_prompt)[1]["content"])["参考答案"] != job.reference.answer:
            raise RuntimeError("Judge reference answer would change in transit")
    state = OUT / "judge_checkpoints"
    for d in (state / "records", state / "attempts"):
        d.mkdir(parents=True, exist_ok=True)
    with judge.lock_run(OUT / "judge.lock"):
        frozen(OUT / "judge_config.json", {
            "prompt_version": judge.PROMPT_VERSION, "prompt_sha256": judge.sha(project_prompt.encode()),
            "request_parameters": judge.PROVIDER_FIELDS, "endpoint": address.geturl(),
            "eval_set_sha256": judge.file_sha(SOURCE), "generation_config_sha256": judge.file_sha(FREEZE),
            "task_order_seed": SEED, "judge_code_sha256": judge.file_sha(Path(judge.__file__)),
        })
        judge.atomic_lines(OUT / "judge_prompt.md", (project_prompt + "\n",))
        results, errors = {}, {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {pool.submit(judge.run_job, job, project_prompt, address, key, state, 120, 4): job for job in jobs}
            for future in as_completed(pending):
                job = pending[future]
                try:
                    row, reused = future.result()
                    validate_scored(row, job, project_prompt)
                    results[job.blind_id] = row
                    print(f"{len(results)}/{expected} {'reused' if reused else 'scored'} {job.blind_id}", flush=True)
                except judge.JudgeError as exc:
                    errors[job.blind_id] = exc.code
                    print(f"failed {job.blind_id}: {exc.code}", flush=True)
        ordered = [results[job.blind_id] for job in jobs if job.blind_id in results]
        export(SCORE_FILE, ordered)
        unique = len({row["response_id"] for row in ordered}) == len(ordered)
        judge.save(OUT / "judge_integrity.json", {"count": len(ordered), "expected": expected,
                    "unique_provider_responses": unique, "errors": errors, "valid": len(ordered) == expected and unique and not errors})
    return int(len(ordered) != expected or not unique or bool(errors))


def smoke_check():
    rows, scores = lines(GEN_FILE), lines(SCORE_FILE)
    integrity = judge.read_json(OUT / "judge_integrity.json")
    snapshot = judge.read_json(SNAPSHOT)
    required_labels = {LABELS["overhaul_manual"], LABELS["field_pr"]}
    details = []
    for row in rows:
        labels = set(row.get("source_labels_in_context_headers", []))
        is_only = row["mode"] == "llm-only"
        budget = row.get("context_truncation", {})
        details.append({"question_id": row["question_id"], "mode": row["mode"],
                        "labels": sorted(labels), "missing_requested_labels": [] if is_only else sorted(required_labels - labels),
                        "headers_valid": row.get("context_source_headers_valid", True),
                        "context_budget_truncation": bool(budget and (budget["shortened_chunk_key"] or
                        budget["chunks_omitted_by_budget"] or budget["triples_omitted_by_budget"])),
                        "generation_valid": row["status"] == "ok" and row["finish_reason"] == "stop",
                        "retrieval_error": row.get("entity_vector_error")})
    checks = {
        "question_mode_matrix": {(r["question_id"], r["mode"]) for r in rows} == {(q, m) for q in SMOKE for m in MODES}
            and len(rows) == len(scores) == 8,
        "source_labels": all(not d["missing_requested_labels"] and d["headers_valid"] for d in details),
        "judge_schema_and_finish": integrity["valid"] and all(judge.validate_score(r["scores"]) == r["total_score"] for r in scores),
        "generation_no_errors_or_truncation": all(d["generation_valid"] and not d["context_budget_truncation"]
                                                   and not d["retrieval_error"] for d in details),
        "snapshot_stable": snapshot["es_stable"] and snapshot["neo4j_stable"],
    }
    report = {"passed": all(checks.values()), "checks": checks, "rows": details,
              "generation_rows_sha256": judge.sha(judge.encode(rows).encode()),
              "generation_config_sha256": judge.file_sha(FREEZE), "judge_raw_sha256": judge.file_sha(SCORE_FILE)}
    judge.save(OUT / "smoke_check.json", report)
    print(judge.encode(report), flush=True)
    return int(not report["passed"])


def summarize():
    enforce_smoke_approval()
    data = {r["question_id"]: r for r in lines(SOURCE)}
    generations, scores = lines(GEN_FILE), lines(SCORE_FILE)
    snapshot = judge.read_json(SNAPSHOT)
    if len(generations) != 200 or len(scores) != 200 or not judge.read_json(OUT / "judge_integrity.json")["valid"]:
        raise RuntimeError("200 valid generated-and-scored answers are required")
    by_id = {row["blind_id"]: row for row in scores}
    jobs = list(scoring_jobs(data, generations))
    if len(by_id) != 200 or len(jobs) != 200 or len({r["response_id"] for r in scores}) != 200:
        raise RuntimeError("score matrix contains duplicate identifiers")
    prompt = (OUT / "judge_prompt.md").read_text(encoding="utf-8").strip()
    paired = {}
    for job in jobs:
        row = by_id[job.blind_id]
        validate_scored(row, job, prompt)
        paired[job.question_id, job.mode] = row
    if not snapshot["es_stable"] or not snapshot["neo4j_stable"] or not all(
        all(session["stable"].values()) for session in snapshot["sessions"]
    ):
        raise RuntimeError("snapshot was not stable throughout evaluation")
    results = {}
    for group in ("overall", "A", "B", "C", "D"):
        ids = [q for q in IDS if group == "overall" or data[q]["category"].startswith(group)]
        modes, comparisons = {}, {}
        for mode in MODES:
            rows = [paired[q, mode] for q in ids]
            totals = [r["total_score"] for r in rows]
            modes[mode] = {"n": len(rows), "mean": mean(totals), "median": median(totals), "sample_std": stdev(totals),
                "dimension_means": {d: mean(r["scores"][d]["score"] for r in rows) for d in judge.LIMITS},
                "manual_review": sum(r["scores"]["manual_review"]["required"] for r in rows),
                "reference_conflict": {state: sum(r["scores"]["reference_conflict"]["category"] == state for r in rows)
                                       for state in judge.REFERENCE_CATEGORIES}}
        for mode in ("text-rag", "kg-rag"):
            differences = [paired[q, "hybrid"]["total_score"] - paired[q, mode]["total_score"] for q in ids]
            comparisons[mode] = {"wins": sum(d > 0 for d in differences), "ties": differences.count(0),
                                 "losses": sum(d < 0 for d in differences)}
        results[group] = {"question_count": len(ids), "modes": modes, "hybrid_vs": comparisons}
    totals = Counter(r["scores"]["reference_conflict"]["category"] for r in scores)
    result = {"question_count": 50, "generation_count": 200, "judge_count": 200, "groups": results,
              "manual_review": sum(r["scores"]["manual_review"]["required"] for r in scores),
              "reference_conflict": {key: totals[key] for key in judge.REFERENCE_CATEGORIES},
              "es_neo4j_snapshot": {key: snapshot[key] for key in ("es_stable", "neo4j_stable", "matches_formal_122", "sessions")},
              "artifact_sha256": {p.name: judge.file_sha(p) for p in (GEN_FILE, SCORE_FILE, FREEZE, SNAPSHOT, OUT / "judge_config.json")}}
    judge.save(OUT / "eval50_v21_summary.json", result)
    print(judge.encode(result), flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("setup", "generate", "score", "smoke-check", "summary"))
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache", type=Path, default=OUT / "embedding_cache")
    args = parser.parse_args()
    if args.command == "setup":
        setup()
        return 0
    if args.command == "generate":
        return generate(args.full, args.workers, args.cache)
    if args.command == "score":
        return score(args.full, args.workers)
    if args.command == "smoke-check":
        return smoke_check()
    return summarize()


if __name__ == "__main__":
    raise SystemExit(main())
