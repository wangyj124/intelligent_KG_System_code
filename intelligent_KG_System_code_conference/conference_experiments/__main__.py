"""Run one or more MAINT experiment modes and write JSONL."""

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import sys

from .clients import GRAPH_LOG_DIR, SOURCE_ROOT, LiveClients, ServiceError
from .retrieval import Settings
from .runner import MODES, ExperimentRunner, error_record


def load_inputs(args):
    if args.question is not None:
        entries = [{"id": "q1", "question": args.question}]
    else:
        entries = json.loads(args.questions.read_text(encoding="utf-8-sig"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("Expected a nonempty list of questions")
    questions = []
    used_ids = set()
    for entry in entries:
        if not isinstance(entry, dict) or any(not isinstance(entry.get(k), str) or not entry[k].strip()
                                               for k in ("id", "question")):
            raise ValueError("Each question requires a nonempty string id and question")
        if entry["id"] in used_ids:
            raise ValueError("Question ids must be unique")
        used_ids.add(entry["id"])
        questions.append((entry["id"], entry["question"].strip()))
    values = json.loads(args.settings.read_text(encoding="utf-8-sig")) if args.settings else {}
    if not isinstance(values, dict) or values.keys() - {"retrieval", "generation"}:
        raise ValueError("Settings supports retrieval and generation objects")
    settings = Settings(**values.get("retrieval", {}))
    generation = values.get("generation", {})
    if not isinstance(generation, dict) or generation.keys() - {"model", "temperature", "max_tokens"}:
        raise ValueError("Unsupported generation setting")
    return questions, settings, generation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--question")
    inputs.add_argument("--questions", type=Path, help="JSON array of objects with id and question")
    parser.add_argument("--mode", choices=(*MODES, "all"), default="all")
    parser.add_argument("--settings", type=Path, help="JSON retrieval and generation overrides")
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file")
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT, help="Existing QA and MAINT configs")
    parser.add_argument("--graph-log-dir", type=Path, default=GRAPH_LOG_DIR)
    args = parser.parse_args()
    if args.output.suffix != ".jsonl":
        parser.error("--output must end in .jsonl")
    manifest_path = args.output.with_suffix(".snapshot.json")
    if args.output.exists() or manifest_path.exists():
        parser.error("Choose a new --output path")
    try:
        questions, settings, generation_overrides = load_inputs(args)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))

    os.umask(0o077)
    manifest = None
    modes = MODES if args.mode == "all" else (args.mode,)
    try:
        with LiveClients(args.source_root, args.graph_log_dir, settings.request_timeout) as clients:
            generation = replace(clients.generation_defaults(), **generation_overrides)
            if (not isinstance(generation.model, str) or not generation.model.strip()
                    or type(generation.temperature) not in (float, int) or not math.isfinite(generation.temperature)
                    or not 0 <= generation.temperature <= 2
                    or type(generation.max_tokens) is not int or generation.max_tokens < 1):
                raise ServiceError("configuration", "invalid_generation_setting")
            runner = ExperimentRunner(clients, settings, generation)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as handle:
                def save(record):
                    handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    handle.flush()
                    print(record["question_id"], record["mode"], record["status"], record["retrieval_status"], flush=True)

                manifest = runner.run_batch(questions, modes, save)
    except ServiceError as error:
        print(str(error), file=sys.stderr)
        if manifest is None:
            return 1
        manifest.update(valid=False, cleanup_error=error_record(error))
    except OSError as error:
        print(type(error).__name__, file=sys.stderr)
        return 1

    with manifest_path.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")
    print(f"records={manifest['records']} service_errors={manifest['service_errors']} "
          f"snapshot_valid={manifest['valid']}", flush=True)
    return int(not manifest["valid"] or bool(manifest["service_errors"]))


if __name__ == "__main__":
    raise SystemExit(main())

