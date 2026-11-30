"""Check the live smoke JSONL without reissuing database or model requests."""

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys

from conference_experiments.runner import GRAPH_MODES, MODES, TEXT_HEADER, TRIPLE_HEADER


def check_rrf(channels, output, constant, score_name, limit=None):
    contributions = defaultdict(dict)
    for name, hits in channels.items():
        for rank, hit in enumerate(hits, 1):
            contributions[hit["key"]].setdefault(name, rank)
    scores = {key: sum(1 / (constant + rank) for rank in ranks.values())
              for key, ranks in contributions.items()}
    expected = sorted(scores, key=lambda key: (-scores[key], min(contributions[key].values()), key))[:limit]
    assert expected == [hit["key"] for hit in output], score_name
    for rank, hit in enumerate(output, 1):
        assert hit["ranks"][score_name] == rank, score_name
        assert all(hit["ranks"][name] == rank for name, rank in contributions[hit["key"]].items()), score_name
        assert math.isclose(hit["scores"][score_name], scores[hit["key"]]), score_name
    return sum(len(contributions[key]) > 1 for key in expected)


def main(path, questions_path):
    with path.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    meta = json.loads(path.with_suffix(".snapshot.json").read_text(encoding="utf-8"))
    questions = {item["id"]: item["question"] for item in json.loads(questions_path.read_text(encoding="utf-8"))}
    assert meta["valid"] and meta["service_errors"] == 0
    assert meta["snapshot"]["es"]["status"] == "opened"
    assert meta["snapshot"]["neo4j"]["status"] == "verified_unchanged"
    assert meta["snapshot"]["neo4j"]["before"] == meta["snapshot"]["neo4j"]["after"]
    assert len(records) == meta["records"] == len(questions) * len(MODES)
    assert len(questions) in range(5, 11)
    assert {(r["question_id"], r["mode"]) for r in records} == {
        (question_id, mode) for question_id in questions for mode in MODES
    }
    cfg = meta["settings"]
    assert cfg["context_max_chars"] == 100000 and cfg["triple_max_chars"] == 5000
    assert meta["generation"]["temperature"] == 0 and meta["generation"]["max_tokens"] == 4096
    assert {r["run_id"] for r in records} == {meta["run_id"]}
    assert len({r["messages"][0]["content"] for r in records}) == 1

    feature_counts = Counter()
    unresolved_locations = set()
    modes = defaultdict(list)
    by_question = defaultdict(dict)
    for r in records:
        question, mode = r["question_id"], r["mode"]
        assert r["status"] == "ok" and r["answer"] and r["error"] is None, (question, mode)
        assert r["question"] == questions[question] and r["domain"] == "maint" and not r["history"]
        assert all(seconds is not None and seconds >= 0 for seconds in r["elapsed_s"].values())
        by_question[question][mode] = r
        context = r["context"]
        input_info = r["input"]
        assert input_info["messages_chars"] == sum(len(m["content"]) for m in r["messages"])
        assert input_info["evidence_chars"] == context["length_chars"]
        assert input_info["text_chunks"] == context["chunk_count"] == len(context["chunks"])
        assert input_info["triples"] == context["triple_count"] == len(context["triples"])
        reason = r["generation_finish_reason"]
        assert r["generation_truncated"] == (None if reason is None else reason == "length")
        costs = r["retrieval_cost"]
        stage_sum = sum(costs["path_without_embedding_s"].values()) + costs["embedding_s"] + costs["fusion_s"]
        assert math.isclose(stage_sum, r["elapsed_s"]["retrieval"], abs_tol=0.000003)
        assert math.isclose(r["elapsed_s"]["actual_total"] - r["elapsed_s"]["retrieval_wall"] + stage_sum,
                            r["elapsed_s"]["total"], abs_tol=0.000003)
        ranked = r["retrieval"]["final_ranked"]
        catalog = r["retrieval"]["chunks"]
        assert context["length_chars"] == len(context["text"]) <= cfg["context_max_chars"]
        assert context["triple_length_chars"] <= cfg["triple_max_chars"]
        assert len(context["chunks"]) <= len(ranked) <= cfg["final_top_k"]
        assert len({item["key"] for item in ranked}) == len(ranked)
        assert [item["key"] for item in context["chunks"]] == [item["key"] for item in ranked[:len(context["chunks"])]]
        assert r["messages"][1]["content"] == f"问题：{r['question']}\n\n【证据】\n{context['text']}"
        for item in context["chunks"]:
            text = catalog[item["key"]]["text"]
            assert (text.startswith(item["text"]) if item["truncated"] else text == item["text"]), (question, mode)
            assert item["text"] in context["text"], (question, mode)
        if context["chunks"]:
            assert TEXT_HEADER in context["text"]
        if any(context["truncation"].values()):
            feature_counts["records_with_truncation"] += 1
        if any(context["truncation"][key] for key in (
            "triples_omitted_by_budget", "chunks_omitted_by_budget", "shortened_chunk_key",
        )):
            feature_counts["records_truncated_by_char_budget"] += 1

        if mode == "llm-only":
            assert not context["text"] and not catalog and not ranked and r["retrieval_status"] == "not_applicable"
            assert "text" not in r["retrieval"]
        if mode not in GRAPH_MODES:
            assert "graph" not in r["retrieval"] and not context["triples"] and TRIPLE_HEADER not in context["text"]
        else:
            graph = r["retrieval"]["graph"]
            assert len(graph.get("semantic_rerank", [])) <= cfg["graph_rerank_top_k"]
            unresolved_locations.update(map(tuple, graph.get("unresolved_locations", [])))
            if graph["status"] == "empty":
                assert graph["reason"] == "no_matching_entities" and not graph["matched_entities"]
                feature_counts["no_graph_entity_records"] += 1
            if graph["status"] == "location_partial":
                assert graph["unresolved_locations"] or graph["invalid_entity_location_ids"]
                feature_counts["partial_graph_location_records"] += 1
            if graph.get("entity_filter") == "selected":
                feature_counts["llm_entity_filter_records"] += 1
            if context["triples"]:
                assert TRIPLE_HEADER in context["text"]
                assert context["triples"] == graph["triple_candidates"][:len(context["triples"])]
                triples = {(e["head"], e["relation"], e["tail"]) for e in graph["relations"]}
                keys = [(t["head"], t["relation"], t["tail"]) for t in context["triples"]]
                assert all(t in triples and t[1] != "RELATION" and " | ".join(t) in context["text"] for t in keys)
                assert len(set(keys)) == len(keys) <= cfg["triple_top_k"]
                feature_counts[f"{mode}_with_triples"] += 1

        if "text" in r["retrieval"]:
            text = r["retrieval"]["text"]
            assert len(text["bm25"]) <= cfg["bm25_top_k"] and len(text["knn"]) <= cfg["knn_top_k"]
            check_rrf({"bm25": text["bm25"], "knn": text["knn"]}, text["ranked"],
                      cfg["rrf_constant"], "text_rag", cfg["branch_top_k"])
        if mode == "hybrid":
            text = r["retrieval"]["text"]["ranked"]
            graph_ranked = r["retrieval"]["graph"].get("ranked", [])
            assert len(text) <= cfg["branch_top_k"] and len(graph_ranked) <= cfg["branch_top_k"]
            merged = r["retrieval"]["hybrid"]
            combined_hits = check_rrf({"text_rag": text, "kg_rag": graph_ranked}, merged, cfg["rrf_constant"], "hybrid")
            feature_counts["hybrid_candidates_from_both_paths"] += combined_hits
            assert ranked == merged[:cfg["final_top_k"]]
        modes[mode].append(r)

    for rows in by_question.values():
        graph = rows["kg-rag"]
        hybrid = rows["hybrid"]
        left = graph["retrieval"]["graph"].get("triple_candidates", [])
        right = hybrid["retrieval"]["graph"].get("triple_candidates", [])
        assert graph["retrieval"]["graph"] == hybrid["retrieval"]["graph"]
        assert rows["text-rag"]["retrieval"]["text"] == hybrid["retrieval"]["text"]
        assert hybrid["retrieval_cost"]["reused_paths"] == ["text", "graph"]
        assert left == right and graph["context"]["triples"] == hybrid["context"]["triples"]
        feature_counts["questions_with_shared_retrieval"] += 1

    assert feature_counts["no_graph_entity_records"] >= 2
    assert feature_counts["kg-rag_with_triples"] > 0 and feature_counts["hybrid_with_triples"] > 0
    assert feature_counts["hybrid_candidates_from_both_paths"] > 0
    feature_counts["distinct_unresolved_locations"] = len(unresolved_locations)
    print(json.dumps({"questions": len(questions), "records": len(records),
                      "counts": feature_counts, "mode_stats": {
                          mode: {
                              "answers": len(rows),
                              "chunks_in": [len(row["context"]["chunks"]) for row in rows],
                              "triples_in": [len(row["context"]["triples"]) for row in rows],
                              "retrieval_statuses": Counter(row["retrieval_status"] for row in rows),
                              "finish_reasons": Counter(row["generation_finish_reason"] or "not_reported" for row in rows),
                              "input_chars": [row["input"]["messages_chars"] for row in rows],
                              "attributed_retrieval_s": [round(row["elapsed_s"]["retrieval"], 3) for row in rows],
                              "measured_retrieval_wall_s": [round(row["elapsed_s"]["retrieval_wall"], 3) for row in rows],
                              "total_s": [round(row["elapsed_s"]["total"], 2) for row in rows],
                          }
                          for mode, rows in modes.items()
                      }}, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

