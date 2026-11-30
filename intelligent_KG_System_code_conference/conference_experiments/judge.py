"""Blind, resumable Qwen4-Max scoring for the MAINT pilot and formal run."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import http.client
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from urllib.parse import urlsplit
from uuid import uuid4

MODEL = "qwen4-max"
MODES = ("llm-only", "text-rag", "kg-rag", "hybrid")
LIMITS = {"correctness": 60, "completeness": 20, "logic": 20}
ANSWER_COUNT = 488
QUESTION_COUNT = 122
PILOT_COUNT = 5
PROMPT_VERSION = "maint-judge-v2.1"
PROMPT_PATH = Path(__file__).with_name("judge_prompt.md")
REFERENCE_CATEGORIES = ("none", "insufficient_evidence", "substantive_conflict")


def json_object_schema(properties):
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


DEDUCTION_SCHEMA = json_object_schema({"points": {"type": "integer"}, "reason": {"type": "string"}})
DIMENSION_SCHEMA = json_object_schema({
    "score": {"type": "integer"}, "deductions": {"type": "array", "items": DEDUCTION_SCHEMA},
})
RESPONSE_SCHEMA = json_object_schema({
    **dict.fromkeys(LIMITS, DIMENSION_SCHEMA),
    "reference_conflict": json_object_schema({
        "category": {"type": "string", "enum": list(REFERENCE_CATEGORIES)},
        "exists": {"type": "boolean"}, "reason": {"type": "string"},
    }),
    "manual_review": json_object_schema({"required": {"type": "boolean"}, "reason": {"type": "string"}}),
})
PROVIDER_FIELDS = {
    "model": MODEL, "temperature": 0, "max_tokens": 2048, "reasoning_effort": "none",
    "response_format": {"type": "json_schema", "json_schema": {
        "name": "maint_answer_grade_v2", "strict": True, "schema": RESPONSE_SCHEMA,
    }},
    "stream": False,
}
METHOD_LABEL = re.compile(
    r"(?<![A-Za-z])(?:LLM[\s_-]+Only|Text[\s_-]*RAG|(?:Hybrid[\s_-]+)?KG[\s_-]*RAG|Hybrid[\s_-]*RAG|TextRAG|KGRAG)(?![A-Za-z])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Reference:
    question: str
    source: str
    answer: str


@dataclass(frozen=True)
class Job:
    blind_id: str
    question_id: str
    answer_id: str
    mode: str
    reference: Reference
    answer: str
    order: int


class JudgeError(RuntimeError):
    def __init__(self, code: str, retryable: bool = False):
        super().__init__(code)
        self.code = code
        self.retryable = retryable


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def encode(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_lines(path, lines):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            stream.writelines(lines)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save(path, value):
    atomic_lines(path, (encode(value) + "\n",))


@contextmanager
def lock_run(path):
    # The OS releases either lock automatically when an interrupted process exits.
    with path.open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            lock = lambda: msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            unlock = lambda: msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            lock = lambda: fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            unlock = lambda: fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        try:
            lock()
        except OSError:
            raise JudgeError("output_directory_already_in_use") from None
        try:
            yield
        finally:
            unlock()


def load_references(path):
    import openpyxl

    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows = workbook["Sheet1"].iter_rows(min_col=1, max_col=5, values_only=True)
        if tuple(next(rows)) != ("序号", "章节号", "问题", "语料原文", "参考回答"):
            raise JudgeError("unexpected_workbook_columns")
        references = {}
        for identifier, _, question, source, answer in rows:
            if not isinstance(question, str) or not question.strip():
                continue
            key = str(identifier).strip()
            if not key.isdecimal() or key in references:
                raise JudgeError("invalid_or_duplicate_reference_id")
            if not all(isinstance(t, str) and t.strip() for t in (source, answer)):
                raise JudgeError("missing_reference_material")
            references[key] = Reference(question.strip(), source, answer)
    finally:
        workbook.close()
    if len(references) != QUESTION_COUNT:
        raise JudgeError("unexpected_reference_count")
    return references


def load_answers(path, references):
    freeze = read_json(path.with_name("freeze.json"))
    audit = read_json(path.with_name("integrity.json"))
    if (
        freeze["generation"]["model"] != "deepseek-v4-flash"
        or not audit["valid"] or audit["records"] != ANSWER_COUNT
        or audit["run_id"] != freeze["run_id"]
        or audit["answer_outputs_sha256"]["answers_full.jsonl"] != file_sha(path)
    ):
        raise JudgeError("answers_are_not_the_verified_deepseek_run")
    answers = {}
    answer_ids = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            identifier = row["question_id"]
            key = identifier, row["mode"]
            if (
                key in answers or identifier not in references or row["mode"] not in MODES
                or row["answer_id"] in answer_ids or row["question"].strip() != references[identifier].question
                or row["run_id"] != freeze["run_id"] or row["status"] != "ok"
                or not isinstance(row["answer"], str) or not row["answer"].strip()
            ):
                raise JudgeError("unmatched_duplicate_or_invalid_answer")
            answers[key] = row["answer_id"], row["answer"]
            answer_ids.add(row["answer_id"])
    if set(answers) != {(identifier, mode) for identifier in references for mode in MODES}:
        raise JudgeError("incomplete_question_mode_matrix")
    return freeze, answers, audit["answer_outputs_sha256"]["answers_full.jsonl"]


def make_jobs(references, answers, seed, full=False):
    rng = random.Random(seed)
    selected = rng.sample(sorted(references, key=int), PILOT_COUNT)
    pairs = [(q, mode) for q in selected for mode in MODES]
    rng.shuffle(pairs)
    if full:
        remaining = [(q, mode) for q in sorted(references, key=int) if q not in selected for mode in MODES]
        rng.shuffle(remaining)
        pairs.extend(remaining)
        selected = sorted(references, key=int)
    jobs = []
    for order, (identifier, mode) in enumerate(pairs, 1):
        aid, answer = answers[identifier, mode]
        blind = sha(f"maint-judge-v1|{seed}|{aid}".encode())[:16]
        jobs.append(Job(blind, identifier, aid, mode, references[identifier], answer, order))
    return selected, jobs


def prompt_for(job, system):
    # Identifiers, method labels, prior scores, and retrieval traces stay local.
    fields = {
        "问题": job.reference.question, "参考原文": job.reference.source,
        "参考答案": job.reference.answer, "待评价答案": job.answer,
    }
    blind_fields = {key: METHOD_LABEL.sub("〔已隐藏实验方法名〕", value) for key, value in fields.items()}
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(blind_fields, ensure_ascii=False, indent=2)},
    ]


def validate_score(value):
    if not isinstance(value, dict) or set(value) != {*LIMITS, "reference_conflict", "manual_review"}:
        raise JudgeError("wrong_score_fields", retryable=True)
    for key, ceiling in LIMITS.items():
        item = value[key]
        if not isinstance(item, dict) or set(item) != {"score", "deductions"}:
            raise JudgeError("wrong_dimension_fields", retryable=True)
        points, deductions = item["score"], item["deductions"]
        if type(points) is not int or not 0 <= points <= ceiling or not isinstance(deductions, list):
            raise JudgeError("invalid_dimension_score", retryable=True)
        for d in deductions:
            if (
                not isinstance(d, dict) or set(d) != {"points", "reason"}
                or type(d["points"]) is not int or d["points"] <= 0
                or not isinstance(d["reason"], str) or not d["reason"].strip()
            ):
                raise JudgeError("invalid_deduction", retryable=True)
        if sum(d["points"] for d in deductions) != ceiling - points:
            raise JudgeError("deductions_do_not_balance", retryable=True)
    conflict = value["reference_conflict"]
    if (
        not isinstance(conflict, dict) or set(conflict) != {"category", "exists", "reason"}
        or conflict["category"] not in REFERENCE_CATEGORIES
        or type(conflict["exists"]) is not bool or not isinstance(conflict["reason"], str)
        or conflict["exists"] != (conflict["category"] == "substantive_conflict")
        or bool(conflict["reason"].strip()) != (conflict["category"] != "none")
    ):
        raise JudgeError("invalid_reference_conflict", retryable=True)
    review = value["manual_review"]
    if (
        not isinstance(review, dict) or set(review) != {"required", "reason"}
        or type(review["required"]) is not bool or not isinstance(review["reason"], str)
        or bool(review["reason"].strip()) != review["required"]
    ):
        raise JudgeError("invalid_manual_review", retryable=True)
    return sum(value[key]["score"] for key in LIMITS)


def check_endpoint(value):
    address = urlsplit(value.rstrip("/"))
    if (
        address.scheme != "https" or not address.hostname or not address.hostname.endswith(".aliyuncs.com")
        or address.username or address.password or address.query or address.fragment
        or address.port not in (None, 443) or address.path != "/compatible-mode/v1"
    ):
        raise JudgeError("expected_model_studio_https_endpoint")
    return address


def provider_request(address, api_key, messages, timeout):
    conn = http.client.HTTPSConnection(address.hostname, port=address.port, timeout=timeout)
    try:
        conn.request(
            "POST", address.path + "/chat/completions",
            body=encode({**PROVIDER_FIELDS, "messages": messages}).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        response = conn.getresponse()
        data = response.read()
    except (OSError, http.client.HTTPException) as exc:
        raise JudgeError(type(exc).__name__, retryable=True) from None
    finally:
        conn.close()
    if response.status != 200:
        raise JudgeError(f"http_{response.status}", retryable=response.status in (408, 429) or response.status >= 500)
    # Never persist an echoed credential, including an escaped value in the JSON envelope.
    if api_key.encode() in data:
        raise JudgeError("unexpected_credential_echo")
    try:
        raw = json.loads(data)
        if api_key in encode(raw):
            raise JudgeError("unexpected_credential_echo")
        choice = raw["choices"][0]
        if choice["finish_reason"] != "stop":
            code = "finish_reason_length" if choice["finish_reason"] == "length" else "unexpected_finish_reason"
            raise JudgeError(code, retryable=True)
        if not isinstance(raw["model"], str) or not re.fullmatch(r"qwen4-max(?:[-.][\w.-]+)?", raw["model"]):
            raise JudgeError("unexpected_response_model")
        score = json.loads(choice["message"]["content"])
        total = validate_score(score)
    except (ValueError, KeyError, IndexError, TypeError):
        raise JudgeError("unparseable_provider_score", retryable=True) from None
    return raw, score, total


def task_metadata(job):
    return {
        "blind_id": job.blind_id, "question_id": job.question_id, "answer_id": job.answer_id,
        "task_order": job.order, "mode": job.mode,
    }


def request_hash(messages):
    return sha(encode({**PROVIDER_FIELDS, "messages": messages}).encode())


def run_job(job, system, address, key, out, timeout, max_attempts):
    target = out / "records" / f"{job.blind_id}.json"
    ledger = out / "attempts" / target.name
    messages = prompt_for(job, system)
    request_sha = request_hash(messages)
    meta = {**task_metadata(job), "request_sha256": request_sha}
    if target.exists():
        current = read_json(target)
        if any(current.get(k) != v for k, v in meta.items()) or current.get("status") != "ok":
            raise JudgeError("stored_record_does_not_match_task")
        if validate_score(current["scores"]) != current["total_score"]:
            raise JudgeError("stored_total_does_not_match_scores")
        return current, True

    attempts = read_json(ledger) if ledger.exists() else []
    if attempts and attempts[-1]["status"] == "started":
        attempts[-1].update(status="interrupted", finished_at_utc=now())
    for trial in range(max_attempts):
        attempt = {"number": len(attempts) + 1, "started_at_utc": now(), "status": "started"}
        attempts.append(attempt)
        save(ledger, attempts)
        start = time.perf_counter()
        try:
            raw, scores, total = provider_request(address, key, messages, timeout)
        except JudgeError as error:
            attempt.update(status="failed", error=error.code, elapsed_s=round(time.perf_counter() - start, 4), finished_at_utc=now())
            save(ledger, attempts)
            if not error.retryable or trial + 1 == max_attempts:
                raise
            time.sleep(min(2 ** trial, 8))
            continue
        elapsed = round(time.perf_counter() - start, 4)
        attempt.update(status="ok", elapsed_s=elapsed, finished_at_utc=now())
        result = {
            **meta, "status": "ok", "messages": messages,
            "response_model": raw["model"], "response_id": raw.get("id"),
            "usage": raw.get("usage"), "elapsed_s": elapsed,
            "scores": scores, "total_score": total,
            "attempts": attempts, "provider_response": raw,
        }
        save(target, result)
        save(ledger, attempts)
        return result, False
    raise JudgeError("retry_limit_reached")


def manifest_for(args, freeze, source_sha, reference_sha, system, selected, jobs, address):
    return {
        "schema_version": 1,
        "source_run_id": freeze["run_id"], "source_generation_model": freeze["generation"]["model"],
        "answers_sha256": source_sha, "reference_workbook_sha256": reference_sha,
        "reference_column_mapping": {"id": "A", "question": "C", "reference_source": "D", "reference_answer": "E"},
        "rubric": LIMITS, "prompt_version": PROMPT_VERSION, "prompt_sha256": sha(system.encode()),
        "code_sha256": file_sha(Path(__file__)),
        "endpoint": address.geturl() + "/chat/completions", "request_parameters": PROVIDER_FIELDS,
        "seed": args.seed, "questions": selected, "task_order": [task_metadata(job) for job in jobs],
    }


def verified_pilot(directory, manifest, jobs, system):
    config = read_json(directory / "judge_config.json")
    audit = read_json(directory / "judge_integrity.json")
    raw_path = directory / "judge_scores_raw.jsonl"
    rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines()]
    frozen_keys = (
        "schema_version", "source_run_id", "source_generation_model", "answers_sha256",
        "reference_workbook_sha256", "reference_column_mapping", "rubric", "prompt_version",
        "prompt_sha256", "endpoint", "request_parameters", "seed",
    )
    if (
        any(config.get(key) != manifest[key] for key in frozen_keys)
        or (directory / "judge_prompt.md").read_text(encoding="utf-8").strip() != system
        or config.get("task_order") != [task_metadata(job) for job in jobs]
        or len(rows) != len(jobs) or not audit.get("valid") or audit.get("records") != len(jobs)
        or config.get("actual_models") != [MODEL] or audit.get("actual_models") != [MODEL]
    ):
        raise JudgeError("pilot_configuration_or_coverage_mismatch")
    response_ids = set()
    for row, job in zip(rows, jobs, strict=True):
        messages = prompt_for(job, system)
        raw = row["provider_response"]
        choice = raw["choices"][0]
        response_id = row.get("response_id")
        if (
            any(row.get(k) != v for k, v in task_metadata(job).items())
            or row.get("status") != "ok" or row.get("messages") != messages
            or row.get("request_sha256") != request_hash(messages)
            or raw.get("model") != MODEL or row.get("response_model") != MODEL
            or not response_id or raw.get("id") != response_id or response_id in response_ids
            or choice.get("finish_reason") != "stop" or json.loads(choice["message"]["content"]) != row["scores"]
            or validate_score(row["scores"]) != row["total_score"]
            or read_json(directory / "records" / f"{job.blind_id}.json") != row
            or read_json(directory / "attempts" / f"{job.blind_id}.json") != row["attempts"]
        ):
            raise JudgeError("pilot_record_does_not_match_frozen_request")
        response_ids.add(response_id)
    return rows, {
        "records": len(rows), "blind_ids": [row["blind_id"] for row in rows],
        "question_ids": config["questions"], "raw_sha256": file_sha(raw_path),
        "configuration_sha256": file_sha(directory / "judge_config.json"),
    }


def run(args):
    key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not key or any(ch.isspace() for ch in key):
        raise JudgeError("missing_or_invalid_DASHSCOPE_API_KEY")
    address = check_endpoint(os.environ.get("DASHSCOPE_BASE_URL", ""))
    system = PROMPT_PATH.read_text(encoding="utf-8").strip()
    reference_sha = file_sha(args.references)
    references = load_references(args.references)
    if file_sha(args.references) != reference_sha:
        raise JudgeError("reference_workbook_changed_while_reading")
    freeze, answers, source_sha = load_answers(args.answers, references)
    selected, jobs = make_jobs(references, answers, args.seed, full=args.full)
    out = args.output_dir
    if args.reuse_pilot and args.reuse_pilot.resolve() == out.resolve():
        raise JudgeError("pilot_and_formal_output_must_be_separate")
    out.mkdir(parents=True, exist_ok=True)
    with lock_run(out / "run.lock"):
        for name in ("records", "attempts"):
            (out / name).mkdir(exist_ok=True)
        manifest = manifest_for(args, freeze, source_sha, reference_sha, system, selected, jobs, address)
        pilot_rows = []
        if args.full:
            manifest.update(scope="formal", response_schema_sha256=sha(encode(RESPONSE_SCHEMA).encode()),
                            order_policy="seeded_shuffled_pilot_then_seeded_shuffled_remaining")
        if args.reuse_pilot:
            pilot_rows, provenance = verified_pilot(args.reuse_pilot, manifest, jobs[:PILOT_COUNT * len(MODES)], system)
            manifest["pilot_reuse"] = provenance
        config_path = out / "judge_config.json"
        if config_path.exists():
            config = read_json(config_path)
            if any(config.get(k) != v for k, v in manifest.items()):
                raise JudgeError("resume_configuration_mismatch")
        else:
            config = {**manifest, "created_at_utc": now(), "executions": []}
        config["executions"].append({
            "started_at_utc": now(), "workers": args.workers, "timeout_s": args.timeout, "max_attempts": args.max_attempts,
        })
        save(config_path, config)
        atomic_lines(out / "judge_prompt.md", (system + "\n",))
        for row in pilot_rows:
            name = f"{row['blind_id']}.json"
            target = out / "records" / name
            ledger = out / "attempts" / name
            if target.exists() and read_json(target) != row:
                raise JudgeError("formal_record_conflicts_with_reused_pilot")
            if ledger.exists() and read_json(ledger) != row["attempts"]:
                raise JudgeError("formal_attempts_conflict_with_reused_pilot")
            if not ledger.exists():
                save(ledger, row["attempts"])
            if not target.exists():
                save(target, row)
        print("selected_question_ids", ",".join(selected), "tasks", len(jobs), flush=True)

        values = {}
        failures = {}
        skipped_count = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_job, job, system, address, key, out, args.timeout, args.max_attempts): job
                       for job in jobs}
            for future in as_completed(futures):
                job = futures[future]
                try:
                    record, skipped = future.result()
                    values[job.blind_id] = record
                    skipped_count += int(skipped)
                    print("skipped" if skipped else "saved", job.blind_id, f"{len(values)}/{len(jobs)}", flush=True)
                except JudgeError as error:
                    failures[job.blind_id] = error.code
                    print("failed", job.blind_id, error.code, flush=True)
        ordered = [values[j.blind_id] for j in jobs if j.blind_id in values]
        atomic_lines(out / "judge_scores_raw.jsonl", (encode(row) + "\n" for row in ordered))
        models = sorted({row["response_model"] for row in ordered})
        summary = {
            "finished_at_utc": now(), "records": len(ordered), "expected": len(jobs),
            "actual_models": models, "skipped_existing": skipped_count, "failures": failures,
            "reference_conflicts": sum(row["scores"]["reference_conflict"]["exists"] for row in ordered),
            "reference_material_categories": dict(Counter(
                row["scores"]["reference_conflict"]["category"] for row in ordered
            )),
            "manual_review_flags": sum(row["scores"]["manual_review"]["required"] for row in ordered),
            "retry_events": sum(len(row["attempts"]) - 1 for row in ordered),
            "method_counts": dict(Counter(row["mode"] for row in ordered)),
            "valid": len(ordered) == len(jobs) and len(models) == 1 and not failures,
        }
        save(out / "judge_integrity.json", summary)
        config.update(actual_models=models, last_execution=summary)
        save(config_path, config)
        print(encode(summary), flush=True)
    return int(not summary["valid"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("answers", "references", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--max-attempts", type=int, default=4)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--reuse-pilot", type=Path, help="Import only exact matching validated pilot records")
    args = parser.parse_args()
    if not 1 <= args.workers <= 20 or not 1 <= args.max_attempts <= 8 or args.timeout <= 0:
        parser.error("invalid workers, timeout, or retry limit")
    if args.reuse_pilot and not args.full:
        parser.error("--reuse-pilot requires --full")
    try:
        return run(args)
    except JudgeError as error:
        print(error.code, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

