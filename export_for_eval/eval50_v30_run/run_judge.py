"""Score the v3.0 comparison under one frozen, evidence-aware blind rubric."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import importlib.util
from itertools import combinations
import json
import os
from pathlib import Path
import random
import re
from statistics import mean, median, stdev
import sys

import run_retrieval as run
import relay_provider as relay
from conference_experiments import judge

OUT = run.OUT
PROMPT = OUT / "judge_prompt_v22.md"
CONTEXTS = OUT / "judge_contexts.jsonl"
SCORES = OUT / "eval50_v30_judge_raw.jsonl"
CONFIG = OUT / "judge_config.json"
AUDIT = OUT / "judge_integrity.json"
PARAMETERS = {**judge.PROVIDER_FIELDS, "max_tokens": 4096}
RELAY_PARAMETERS = {key: value for key, value in PARAMETERS.items() if key != "response_format"}
OFFICIAL_CODE = OUT / "initial_judge_runner.py"
FALLBACK_CONFIG = OUT / "judge_fallback_config.json"
FORMAT_RECOVERY = OUT / "judge_json_format_recovery.json"
FORMAT_RECOVERY_ID = "ad9d526e1085bce6"
MODE_LABEL = re.compile(
    r"(?<![\w-])(?:hybrid(?:[-\s_]+v?\d+(?:\.\d+)*)?|text[_-]rag|kg[_-]rag|llm[_-]only)(?![\w-])"
    r"|(?:知识)?图谱(?:三元组(?:（辅助）)?|关系|检索)?|三元组|向量检索|混合检索",
    re.IGNORECASE | re.ASCII,
)
NAMES = {"llm-only": "llm-only", "kg-rag": "kg-rag-v3", "text-rag": "text-rag", "hybrid": "hybrid-v3"}
SEED = run.base.SEED
VERSION = "maint-judge-v2.2"


@dataclass(frozen=True)
class FaithfulnessJob(judge.Job):
    passages: str


def messages_for(job, prompt):
    fields = {
        "问题": job.reference.question, "参考原文": job.reference.source, "参考答案": job.reference.answer,
        "待评价答案": job.answer, "检索上下文原文": job.passages,
    }
    values = {name: MODE_LABEL.sub("资料", judge.METHOD_LABEL.sub("资料", value))
              for name, value in fields.items()}
    if any(values[name] != fields[name] for name in ("问题", "参考原文", "参考答案")):
        raise RuntimeError("method masking would alter a frozen reference")
    if job.mode == "llm-only" and job.passages:
        raise RuntimeError("closed-book answer was assigned evidence")
    return [{"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(values, ensure_ascii=False, indent=2)}]


def provider_module(use_relay=False, recovery_messages=None):
    name = "conference_experiments._v30_judge_relay" if use_relay else "conference_experiments._v30_judge"
    spec = importlib.util.spec_from_file_location(name, judge.__file__)
    provider = importlib.util.module_from_spec(spec)
    sys.modules[name] = provider
    spec.loader.exec_module(provider)
    provider.PROVIDER_FIELDS = RELAY_PARAMETERS if use_relay else PARAMETERS
    provider.prompt_for = messages_for
    if use_relay:
        provider.provider_request = relay.create_request(provider, recovery_messages)
    return provider


def jobs():
    refs = run.dataset()
    generations = run.base.lines(run.GEN_ROWS)
    source_contexts = run.base.lines(CONTEXTS)
    expected = {(q, mode) for q in run.IDS for mode in run.base.MODES}
    by_pair = {(row["question_id"], row["mode"]): row for row in generations}
    contexts = {(row["question_id"], row["mode"]): row for row in source_contexts}
    if len(generations) != 200 or len(source_contexts) != 200 or set(by_pair) != expected or set(contexts) != expected:
        raise RuntimeError("expected paired generation and context records for 200 answers")
    ordered = sorted(expected)
    random.Random(SEED).shuffle(ordered)
    collected = []
    for pos, (q, mode) in enumerate(ordered, 1):
        row, context, ref = by_pair[q, mode], contexts[q, mode], refs[q]
        if row["status"] != "ok" or row["finish_reason"] != "stop" or (
            context["generation_request_sha256"] != row["request_sha256"] or row["question"] != ref["问题"]
        ):
            raise RuntimeError(f"{q}/{mode}: generation or evidence mismatch")
        aid = f"{q}-{mode}-v30"
        blind = judge.sha(f"eval50-v30|{SEED}|{aid}".encode())[:16]
        reference = judge.Reference(ref["问题"], ref["参考原文"], ref["参考答案"])
        collected.append(FaithfulnessJob(blind, q, aid, mode, reference, row["answer"], pos, context["passages"]))
    return collected


def validate(row, job, prompt):
    messages = messages_for(job, prompt)
    provider = row.get("judge_provider", "official_bailian")
    if provider not in ("official_bailian", "oreniva_relay"):
        raise RuntimeError("unexpected Judge provider")
    parameters = RELAY_PARAMETERS if provider == "oreniva_relay" else PARAMETERS
    request_sha = judge.sha(judge.encode({**parameters, "messages": messages}).encode())
    response = row["provider_response"]
    choice = response["choices"][0]
    if provider == "oreniva_relay":
        parsed, normalized = relay.parse_result(choice["message"]["content"], job.blind_id == FORMAT_RECOVERY_ID)
    else:
        parsed, normalized = json.loads(choice["message"]["content"]), False
    if any(row.get(k) != v for k, v in judge.task_metadata(job).items()) or (
        row["messages"] != messages or row["request_sha256"] != request_sha or row["status"] != "ok"
        or row["response_model"] != judge.MODEL or response["model"] != judge.MODEL
        or not row["response_id"] or response["id"] != row["response_id"] or choice["finish_reason"] != "stop"
        or parsed != row["scores"] or judge.validate_score(row["scores"]) != row["total_score"]
        or normalized != (row.get("judge_json_normalization") == "escape_unescaped_quotes_in_reason_strings")
    ):
        raise RuntimeError(f"{job.blind_id}: Judge response failed integrity check")


def score(workers, use_relay=False):
    provider = provider_module()
    address = judge.check_endpoint(os.environ["DASHSCOPE_BASE_URL"])
    key = os.environ["DASHSCOPE_API_KEY"].strip()
    if not key:
        raise RuntimeError("missing official Bailian Judge credential")
    prior = run.read(run.OLD / "judge_config.json")
    if address.geturl() != prior["endpoint"] or judge.MODEL == run.read(run.FREEZE)["generation"]["model"]:
        raise RuntimeError("official independent Judge endpoint or model does not match")
    prompt = PROMPT.read_text(encoding="utf-8").strip()
    work = jobs()
    for job in work:
        messages_for(job, prompt)
    checkpoint = OUT / "judge_checkpoints"
    for subdir in ("records", "attempts"):
        (checkpoint / subdir).mkdir(parents=True, exist_ok=True)
    with judge.lock_run(OUT / "judge.lock"):
        official_code = OFFICIAL_CODE if OFFICIAL_CODE.exists() else Path(__file__)
        run.base.frozen(CONFIG, {
            "model_provider": "official_bailian", "endpoint": address.geturl(), "request_parameters": PARAMETERS,
            "prompt_version": VERSION, "prompt_sha256": judge.sha(prompt.encode()), "seed": SEED,
            "input_sha256": {path.name: judge.file_sha(path) for path in (run.GEN_ROWS, CONTEXTS, run.FREEZE, run.ROOT / "eval_set_50.jsonl")},
            "task_order": [job.blind_id for job in work], "judge_code_sha256": judge.file_sha(official_code),
        })
        eligible = set()
        relay_runtime, relay_key = None, None
        if use_relay:
            probe = run.read(OUT / "official_quota_probe.json")
            prior_audit = run.read(OUT / "judge_integrity_official.json")
            if probe["error_code"] != "Arrearage" or probe["http_status"] != 400 or prior_audit["valid"]:
                raise RuntimeError("official account denial must be verified before relay fallback")
            eligible = {k for k, v in prior_audit["errors"].items() if v == "http_400"}
            if len(eligible) != len(prior_audit["errors"]) or len(eligible) + prior_audit["records"] != 200:
                raise RuntimeError("unexpected fallback input matrix")
            for job in work:
                if job.blind_id not in eligible:
                    validate(run.read(checkpoint / "records" / f"{job.blind_id}.json"), job, prompt)
            relay_key = (run.base.PROJECT.parent / "LLM-as-a-Judge" / ".oreniva_api_key").read_text(encoding="utf-8").strip()
            if not relay_key or any(c.isspace() for c in relay_key):
                raise RuntimeError("invalid relay credential")
            recovery_job = next(job for job in work if job.blind_id == FORMAT_RECOVERY_ID)
            if recovery_job.blind_id not in eligible:
                raise RuntimeError("JSON format recovery does not belong to an eligible relay record")
            if not FORMAT_RECOVERY.exists() and run.read(AUDIT)["errors"].get(FORMAT_RECOVERY_ID) != "unparseable_provider_score":
                raise RuntimeError("expected a verified unparseable relay response")
            run.base.frozen(FORMAT_RECOVERY, {
                "blind_id": recovery_job.blind_id, "question_id": recovery_job.question_id, "mode": recovery_job.mode,
                "reason": "provider emitted unescaped quotes inside reason strings",
                "normalization": "escape_unescaped_quotes_in_reason_strings",
                "adapter_sha256": judge.file_sha(Path(relay.__file__)), "runner_sha256": judge.file_sha(Path(__file__)),
                "retains_original_provider_response": True,
            })
            relay_runtime = provider_module(use_relay=True, recovery_messages=messages_for(recovery_job, prompt))
            run.base.frozen(FALLBACK_CONFIG, {
                "provider": "oreniva_relay", "endpoint": relay.ENDPOINT.geturl(), "request_parameters": RELAY_PARAMETERS,
                "eligible_blind_ids": sorted(eligible), "fallback_reason": "official_bailian_Arrearage",
                "output_validation": "local_strict_json_and_frozen_schema_with_deduction_checks",
                "prompt_sha256": judge.sha(prompt.encode()), "official_config_sha256": judge.file_sha(CONFIG),
                "adapter_sha256": judge.file_sha(OUT / "initial_relay_provider.py"),
                "runner_sha256": judge.file_sha(OUT / "initial_fallback_judge_runner.py"),
            })
        elif FALLBACK_CONFIG.exists():
            raise RuntimeError("resume this mixed-provider run with --use-relay-after-arrearage")
        complete, errors = {}, {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {}
            for job in work:
                on_relay = job.blind_id in eligible
                runtime = relay_runtime if on_relay else provider
                pending[pool.submit(runtime.run_job, job, prompt, relay.ENDPOINT if on_relay else address,
                                    relay_key if on_relay else key, checkpoint, 180, 4)] = (job, runtime)
            for future in as_completed(pending):
                job, runtime = pending[future]
                try:
                    row, reused = future.result()
                    row = {**row, "judge_provider": "oreniva_relay" if runtime is relay_runtime else "official_bailian"}
                    if job.blind_id == FORMAT_RECOVERY_ID and runtime is relay_runtime:
                        _, normalized = relay.parse_result(row["provider_response"]["choices"][0]["message"]["content"], True)
                        if normalized:
                            row["judge_json_normalization"] = "escape_unescaped_quotes_in_reason_strings"
                    if use_relay and runtime is provider and not reused:
                        raise RuntimeError("an approved official score was unexpectedly regenerated")
                    validate(row, job, prompt)
                except runtime.JudgeError as exc:
                    errors[job.blind_id] = exc.code
                    print("judge failed", job.blind_id, exc.code, flush=True)
                    continue
                complete[job.blind_id] = row
                print(f"{len(complete)}/200 {'reused' if reused else 'scored'} {job.blind_id}", flush=True)
        ordered = [complete[job.blind_id] for job in work if job.blind_id in complete]
        run.base.export(SCORES, ordered)
        unique = len({row["response_id"] for row in ordered}) == len(ordered)
        valid = len(ordered) == 200 and unique and not errors
        judge.save(AUDIT, {"records": len(ordered), "expected": 200, "unique_response_ids": unique,
                          "errors": errors, "valid": valid, "models": sorted({row["response_model"] for row in ordered}),
                          "provider_counts": dict(Counter(row["judge_provider"] for row in ordered)),
                          "quote_normalization_records": sum("judge_json_normalization" in row for row in ordered),
                          "retried_records": sum(len(row["attempts"]) > 1 for row in ordered)})
        return int(not valid)


def retrieval_report(generations):
    canonical = set(run.read(OUT / "es_provenance_manifest.json")["single_chunk_pr_txt"])
    old = [r for r in run.base.lines(run.OLD / "eval50_v21_generations.jsonl") if r["mode"] == "kg-rag"]
    new = [r for r in generations if r["mode"] == "kg-rag"]
    before_map = {r["question_id"]: run.txt_files(r, canonical) for r in old}
    after_map = {r["question_id"]: run.txt_files(r, canonical) for r in new}

    def totals(items):
        return {"question_document_hits": sum(map(len, items.values())),
                "questions_with_hit": sum(bool(hits) for hits in items.values()),
                "unique_documents": len(set().union(*items.values()))}

    return {
        "definition": "Canonical single-chunk PR .txt files (chunk_id=0) actually entering the KG-RAG prompt.",
        "canonical_indexed_count": len(canonical), "before_v21": totals(before_map), "after_v30": totals(after_map),
        "alias_resolved_location_sum": sum(r["alias_resolved_locations"] for r in new),
        "alias_resolved_document_only_location_sum": sum(r["alias_resolved_document_only_locations"] for r in new),
        "questions_with_resolved_aliases": sum(r["alias_resolved_locations"] > 0 for r in new),
        "edge_question_hits_with_restored_provenance": sum(len(r["alias_resolved_edge_ids"]) for r in new),
        "unique_edges_with_restored_provenance": len({edge for r in new for edge in r["alias_resolved_edge_ids"]}),
        "per_question": [{"question_id": r["question_id"], "before_txt_files": sorted(before_map[r["question_id"]]),
                          "after_txt_files": sorted(after_map[r["question_id"]]), "resolved_locations": r["alias_resolved_locations"],
                          "resolved_edges": len(r["alias_resolved_edge_ids"])} for r in new],
    }


def summarize():
    if not run.read(AUDIT)["valid"]:
        raise RuntimeError("200 valid scores required")
    protocol = run.read(run.PROTOCOL)
    if run.source_hashes() != protocol["source_hashes"]:
        raise RuntimeError("v2.1, v2.2, or 122-question frozen artifacts changed")
    snapshot = run.read(run.SNAPSHOT)
    if not all(snapshot["matches_frozen"].values()) or snapshot["before"] != protocol["snapshot"] or (
        snapshot["after"] != protocol["snapshot"]
    ):
        raise RuntimeError("v3.0 snapshot differs from the frozen results")
    scores = run.base.lines(SCORES)
    tasks = {job.blind_id: job for job in jobs()}
    prompt = PROMPT.read_text(encoding="utf-8").strip()
    by_pair = {}
    for row in scores:
        validate(row, tasks[row["blind_id"]], prompt)
        by_pair[row["question_id"], row["mode"]] = row
    if len(scores) != 200 or len(by_pair) != 200 or len({row["response_id"] for row in scores}) != 200:
        raise RuntimeError("duplicate or missing score records")
    generations = run.base.lines(run.GEN_ROWS)
    baseline = {(row["question_id"], row["mode"]): row for row in run.base.lines(run.OLD / "eval50_v21_generations.jsonl")}
    if sum(row == baseline[row["question_id"], row["mode"]] for row in generations if row["mode"] in run.REUSE) != 100:
        raise RuntimeError("reused generation was altered")
    questions = run.dataset()
    groups = {}
    for group in ("overall", "A", "B", "C", "D"):
        qids = [q for q in run.IDS if group == "overall" or questions[q]["category"].startswith(group)]
        methods = {}
        for mode, label in NAMES.items():
            rows = [by_pair[q, mode] for q in qids]
            totals = [row["total_score"] for row in rows]
            methods[label] = {
                "n": len(totals), "mean": mean(totals), "median": median(totals), "sample_std": stdev(totals),
                "dimension_means": {k: mean(row["scores"][k]["score"] for row in rows) for k in judge.LIMITS},
                "manual_review": sum(row["scores"]["manual_review"]["required"] for row in rows),
                "judge_provider_counts": dict(Counter(row.get("judge_provider", "official_bailian") for row in rows)),
                "reference_status": dict(Counter(row["scores"]["reference_conflict"]["category"] for row in rows)),
            }
        comparison = []
        for left, right in combinations(("hybrid", "kg-rag", "text-rag", "llm-only"), 2):
            diffs = [by_pair[q, left]["total_score"] - by_pair[q, right]["total_score"] for q in qids]
            comparison.append({"left": NAMES[left], "right": NAMES[right], "wins": sum(d > 0 for d in diffs),
                               "ties": diffs.count(0), "losses": sum(d < 0 for d in diffs), "mean_difference": mean(diffs)})
        groups[group] = {"question_count": len(qids), "methods": methods, "paired": comparison}
    result = {
        "question_count": 50, "generated": 200, "reused_generations": 100, "new_generations": 100, "judge_records": 200,
        "judge_prompt_version": VERSION, "groups": groups, "provenance": retrieval_report(generations),
        "judge_provider_counts": dict(Counter(row.get("judge_provider", "official_bailian") for row in scores)),
        "database_snapshot_matches_frozen": snapshot["matches_frozen"], "frozen_artifacts_unchanged": True,
        "artifact_sha256": {p.name: judge.file_sha(p) for p in
                            (run.GEN_ROWS, CONTEXTS, SCORES, PROMPT, CONFIG, run.SNAPSHOT, FALLBACK_CONFIG, FORMAT_RECOVERY,
                             OUT / "official_quota_probe.json") if p.exists()},
    }
    judge.save(OUT / "eval50_v30_summary.json", result)
    print("200 scores verified, immutable baselines confirmed and summary written", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("score", "summary"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--use-relay-after-arrearage", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 12:
        parser.error("--workers must be 1 to 12")
    return score(args.workers, args.use_relay_after_arrearage) if args.command == "score" else summarize()


if __name__ == "__main__":
    raise SystemExit(main())
