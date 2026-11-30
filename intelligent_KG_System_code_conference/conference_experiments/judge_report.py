"""Validate a frozen formal judge run and produce its statistical report."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import random
from statistics import mean, median, quantiles, stdev

from . import judge

BOOTSTRAP_SEED = 20261127
BOOTSTRAP_DRAWS = 10_000
DIMENSIONS = (*judge.LIMITS, "total")


def total_scores(row):
    return {**{key: row["scores"][key]["score"] for key in judge.LIMITS}, "total": row["total_score"]}


def audit_run(directory, answers_path, reference_path, pilot_directory):
    config_path = directory / "judge_config.json"
    prompt_path = directory / "judge_prompt.md"
    raw_path = directory / "judge_scores_raw.jsonl"
    config = judge.read_json(config_path)
    scoring_audit = judge.read_json(directory / "judge_integrity.json")
    prompt = prompt_path.read_text(encoding="utf-8").strip()
    rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines()]
    reference_sha = judge.file_sha(reference_path)
    refs = judge.load_references(reference_path)
    freeze, answers, answer_sha = judge.load_answers(answers_path, refs)
    questions, jobs = judge.make_jobs(refs, answers, config["seed"], full=True)
    expected = {job.blind_id: job for job in jobs}
    approved, pilot_provenance = judge.verified_pilot(pilot_directory, config, jobs[:20], prompt)
    pilot = {row["blind_id"]: row for row in approved}
    checks = {
        "frozen_configuration": (
            config["scope"] == "formal" and config["prompt_version"] == judge.PROMPT_VERSION
            and config["prompt_sha256"] == judge.sha(prompt.encode())
            and prompt == judge.PROMPT_PATH.read_text(encoding="utf-8").strip()
            and config["request_parameters"] == judge.PROVIDER_FIELDS
            and config["response_schema_sha256"] == judge.sha(judge.encode(judge.RESPONSE_SCHEMA).encode())
            and config["code_sha256"] == judge.file_sha(Path(judge.__file__))
            and config["rubric"] == judge.LIMITS and config["pilot_reuse"] == pilot_provenance
        ),
        "frozen_inputs": (
            config["answers_sha256"] == answer_sha == judge.file_sha(answers_path)
            and config["reference_workbook_sha256"] == reference_sha == judge.file_sha(reference_path)
            and config["source_run_id"] == freeze["run_id"]
        ),
        "expected_schedule": config["questions"] == questions and config["task_order"] == [judge.task_metadata(j) for j in jobs],
        "runner_completed": scoring_audit["valid"] and not scoring_audit["failures"],
        "row_count": len(rows) == judge.ANSWER_COUNT,
    }
    duplicates = {
        key: sorted(str(value) for value, count in Counter(row.get(key) for row in rows).items() if count > 1)
        for key in ("blind_id", "answer_id", "response_id", "task_order")
    }
    pair_counts = Counter((row.get("question_id"), row.get("mode")) for row in rows)
    checks["unique_ids"] = not any(duplicates.values()) and all(row.get("response_id") for row in rows)
    checks["question_method_matrix"] = set(pair_counts) == set(answers) and all(n == 1 for n in pair_counts.values())
    checks["raw_file_schedule"] = [row.get("blind_id") for row in rows] == list(expected)
    checks["pilot_records_unmodified"] = sum(row == pilot.get(row.get("blind_id")) for row in rows) == len(pilot)
    filenames = {f"{blind}.json" for blind in expected}
    checks["complete_record_and_attempt_files"] = all(
        {p.name for p in (directory / name).glob("*.json")} == filenames for name in ("records", "attempts")
    )
    issue_rows = {}
    finishes, models, fingerprints, errors, statuses = (Counter() for _ in range(5))
    tokens = Counter()
    rows_with_usage = 0
    for row in rows:
        blind = row["blind_id"]
        job = expected.get(blind)
        if job is None:
            issue_rows[blind] = ["unknown_blind_id"]
            continue
        issues = []
        try:
            messages = judge.prompt_for(job, prompt)
            if (
                any(row.get(k) != v for k, v in judge.task_metadata(job).items()) or row["status"] != "ok"
                or row["messages"] != messages or row["request_sha256"] != judge.request_hash(messages)
            ):
                issues.append("task_or_blinded_request_mismatch")
            try:
                if judge.validate_score(row["scores"]) != row["total_score"]:
                    issues.append("total_score_mismatch")
            except judge.JudgeError as exc:
                issues.append(exc.code)
            raw = row["provider_response"]
            choice = raw["choices"][0]
            models[raw["model"]] += 1
            finishes[choice["finish_reason"]] += 1
            fingerprints[str(raw.get("system_fingerprint"))] += 1
            if (
                raw["model"] != row["response_model"] or raw.get("id") != row["response_id"]
                or raw.get("usage") != row["usage"]
                or choice["finish_reason"] != "stop" or json.loads(choice["message"]["content"]) != row["scores"]
            ):
                issues.append("provider_response_mismatch_or_incomplete")
            attempts = judge.read_json(directory / "attempts" / f"{blind}.json")
            if (
                attempts != row["attempts"] or not attempts or attempts[-1]["status"] != "ok"
                or sum(a["status"] == "ok" for a in attempts) != 1
                or [a["number"] for a in attempts] != list(range(1, len(attempts) + 1))
                or judge.read_json(directory / "records" / f"{blind}.json") != row
            ):
                issues.append("stored_record_or_attempt_history_mismatch")
            statuses.update(a["status"] for a in attempts)
            errors.update(a["error"] for a in attempts if a["status"] == "failed")
            if row["usage"]:
                rows_with_usage += 1
                tokens.update({k: row["usage"][k] for k in ("prompt_tokens", "completion_tokens", "total_tokens") if k in row["usage"]})
        except (OSError, KeyError, IndexError, TypeError, ValueError):
            issues.append("malformed_record_or_missing_file")
        if issues:
            issue_rows[blind] = issues
    checks["validated_scores_breakdowns_and_requests"] = not issue_rows
    checks["actual_model_matches_pilot"] = dict(models) == {judge.MODEL: judge.ANSWER_COUNT}
    checks["all_outputs_complete"] = dict(finishes) == {"stop": judge.ANSWER_COUNT}
    audit = {
        "valid": all(checks.values()), "verified_at_utc": judge.now(), "checks": checks,
        "expected_questions": judge.QUESTION_COUNT, "expected_records": judge.ANSWER_COUNT,
        "questions": len({row["question_id"] for row in rows}), "records": len(rows),
        "method_counts": dict(Counter(row["mode"] for row in rows)),
        "reused_pilot_records": len(pilot), "new_records": len(rows) - len(pilot),
        "duplicates": duplicates, "row_issues": issue_rows,
        "missing_ids": sorted(set(expected) - {row["blind_id"] for row in rows}),
        "model_counts": dict(models), "system_fingerprint_counts": dict(fingerprints),
        "finish_reason_counts": dict(finishes), "accepted_truncated_outputs": finishes["length"],
        "attempt_status_counts": dict(statuses), "failed_attempts_by_reason": dict(errors),
        "truncated_attempts_retried": errors["finish_reason_length"], "unresolved_failures": scoring_audit["failures"],
        "records_with_usage": rows_with_usage, "provider_token_usage_including_reused_records": dict(tokens),
        "sha256": {p.name: judge.file_sha(p) for p in (raw_path, prompt_path, config_path, answers_path, reference_path)},
        "reference_workbook": str(reference_path.resolve()), "source_answers": str(answers_path.resolve()),
    }
    judge.save(directory / "integrity.json", audit)
    return audit, rows


def paired_bootstrap(differences, seed=BOOTSTRAP_SEED, draws=BOOTSTRAP_DRAWS):
    rng = random.Random(seed)
    size = len(differences)
    estimates = [sum(rng.choices(differences, k=size)) / size for _ in range(draws)]
    percentiles = quantiles(estimates, n=1000, method="inclusive")
    return [percentiles[24], percentiles[974]]


def review_info(row):
    return {**{key: row[key] for key in ("blind_id", "answer_id", "question_id", "mode")},
            "reference_material": row["scores"]["reference_conflict"], "manual_review": row["scores"]["manual_review"]}


def summarize(rows):
    by_question = defaultdict(dict)
    for row in rows:
        by_question[row["question_id"]][row["mode"]] = row
    identifiers = sorted(by_question, key=int)
    per_question = []
    first = {mode: {"sole_first": 0, "tied_first": 0, "below_first": 0} for mode in judge.MODES}
    citation_states = {key: 0 for key in judge.REFERENCE_CATEGORIES}
    material_per_mode = {mode: {**citation_states, "manual_review_flags": 0} for mode in judge.MODES}
    mismatches = []
    review_queue = []
    for identifier in identifiers:
        group = by_question[identifier]
        totals = {mode: group[mode]["total_score"] for mode in judge.MODES}
        best = max(totals.values())
        winners = [mode for mode, total in totals.items() if total == best]
        per_question.append({"question_id": identifier, "total_scores": totals, "highest_scoring_methods": winners})
        records = [review_info(group[mode]) for mode in judge.MODES]
        inconsistent = len({record["reference_material"]["category"] for record in records}) > 1
        if inconsistent:
            mismatches.append({"question_id": identifier, "records": records})
        for record in records:
            mode = record["mode"]
            metric = "below_first" if mode not in winners else "sole_first" if len(winners) == 1 else "tied_first"
            first[mode][metric] += 1
            category = record["reference_material"]["category"]
            marked = record["manual_review"]["required"]
            material_per_mode[mode][category] += 1
            material_per_mode[mode]["manual_review_flags"] += marked
            sources = [label for condition, label in (
                (marked, "judge_flag"), (inconsistent, "reference_category_inconsistent"),
                (category == "substantive_conflict", "substantive_conflict"),
            ) if condition]
            if sources:
                review_queue.append({**record, "sources": sources})

    descriptive = {}
    for mode in judge.MODES:
        mode_scores = [total_scores(by_question[q][mode]) for q in identifiers]
        descriptive[mode] = {}
        for key in DIMENSIONS:
            values = [scores[key] for scores in mode_scores]
            descriptive[mode][key] = {"n": len(values), "mean": mean(values), "sample_std": stdev(values), "median": median(values)}

    def paired_difference(left, right):
        return [by_question[q][left]["total_score"] - by_question[q][right]["total_score"] for q in identifiers]

    def wins(differences):
        return {"wins": sum(d > 0 for d in differences), "ties": differences.count(0), "losses": sum(d < 0 for d in differences)}

    pairwise = [{"left": left, "right": right, **wins(paired_difference(left, right))}
                for left, right in combinations(judge.MODES, 2)]
    hybrid = []
    for other in judge.MODES:
        if other == "hybrid":
            continue
        differences = paired_difference("hybrid", other)
        hybrid.append({
            "baseline": other, "n": len(differences), "mean_difference": mean(differences),
            "sample_std_difference": stdev(differences), "median_difference": median(differences),
            "bootstrap_95_percent_ci": paired_bootstrap(differences), **wins(differences),
            "question_differences": dict(zip(identifiers, differences, strict=True)),
        })
    return {
        "question_count": len(identifiers), "record_count": len(rows), "descriptive_statistics": descriptive,
        "first_place_counts": first, "pairwise_question_outcomes": pairwise, "per_question": per_question,
        "hybrid_paired_differences": hybrid,
        "bootstrap": {"unit": "question", "estimator": "mean_of_paired_total_score_differences",
                      "method": "percentile", "confidence_level": 0.95, "draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED},
        "reference_and_review": {
            "totals": {key: sum(counts[key] for counts in material_per_mode.values()) for key in (*citation_states, "manual_review_flags")},
            "by_method": material_per_mode, "inconsistent_question_count": len(mismatches),
            "inconsistent_record_count": sum(len(group["records"]) for group in mismatches),
            "inconsistent_questions": mismatches, "manual_review_queue_count": len(review_queue),
            "manual_review_queue": review_queue,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("run-dir", "answers", "references", "pilot"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    args = parser.parse_args()
    audit, rows = audit_run(args.run_dir, args.answers, args.references, args.pilot)
    if not audit["valid"]:
        print("Integrity validation failed. See integrity.json.")
        return 1
    statistics = summarize(rows)
    judge.save(args.run_dir / "evaluation_summary.json", statistics)
    print(json.dumps({"records": len(rows), "checks": audit["checks"],
                      "review": statistics["reference_and_review"]["totals"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
