import json
from dataclasses import replace
from unittest import TestCase

from conference_experiments.clients import ChatResult, Generation, ServiceError
from conference_experiments.retrieval import (
    Chunk, Ranked, Settings, fuse, matches_entity, parse_locations, relation_record, unique_triples,
)
from conference_experiments.runner import MODES, ExperimentRunner, pack_context


def hit(identifier, text="检修原文", *, source="手册 A", chunk_id=None, embedding=(1.0, 0.0)):
    return {"_id": identifier, "_score": 1.0, "_source": {
        "global_id": identifier, "chunk_id": identifier if chunk_id is None else chunk_id, "source_files": source,
        "section_path": "第1章", "text": text, "embedding": embedding,
    }}


def edge(identifier="r1", head="启动盘", tail="定位销", full_type="包含(装有)"):
    return {"id": identifier, "head": head, "tail": tail, "edge_type": "RELATION",
            "full_type": full_type, "main_type": "包含", "sub_type": "装有",
            "locations": '{"手册 A":["001"]}'}


class FakeClients:
    def __init__(self):
        self.calls = []
        self.failed_stages = set()
        self.locations = '{"手册 A":["001","002"]}'
        self.location_hits = [hit("both", chunk_id="001"), hit("kg", chunk_id="002", embedding=(0.0, 1.0))]
        self.names = ["启动盘"]
        self.selector_response = '["启动盘","定位销","联轴器"]'
        self.generation_finish_reason = "stop"
        self.versions = ["version-a", "version-a"]

    def called(self, stage, payload=None):
        self.calls.append((stage, payload))
        if stage in self.failed_stages:
            raise ServiceError(stage, "test_error")

    def embedding(self, question):
        self.called("embedding", question)
        return [1.0, 0.0]

    def search(self, stage, **params):
        self.called(stage, params)
        if stage == "es_locations":
            return self.location_hits
        if stage == "bm25":
            return [hit("bm25"), hit("both")]
        if stage == "knn":
            return [hit("both"), hit("knn")]
        raise AssertionError(stage)

    def graph_query(self, stage, query, **params):
        self.called(stage, params)
        if stage == "entity_match":
            return [{"id": str(i), "name": name, "entity_type": "部件", "locations": self.locations}
                    for i, name in enumerate(self.names)]
        if stage == "relations":
            return [edge(), edge(identifier="r2", full_type=None)]
        if stage == "neighbors":
            return []
        raise AssertionError(stage)

    def chat(self, messages, generation, stage):
        self.called(stage, (messages, generation))
        if stage == "entity_filter":
            return ChatResult(self.selector_response, "stop")
        return ChatResult("回答", self.generation_finish_reason, {"prompt_tokens": 3})

    def graph_version(self):
        self.called("graph_version")
        return self.versions.pop(0)

    def open_text_snapshot(self):
        self.called("open_text_snapshot")
        return "pit-hash"


class ExperimentTests(TestCase):
    def setUp(self):
        self.clients = FakeClients()
        self.cfg = Settings()
        self.runner = ExperimentRunner(self.clients, self.cfg, Generation("test-model", 0.2, 4096))
        self.question = "启动盘怎样使用？"

    def test_default_depths_and_validation(self):
        text = self.runner.run_question(self.question, "text-rag")
        self.assertEqual(text["status"], "ok")
        bm25, knn = (dict(self.clients.calls)[key] for key in ("bm25", "knn"))
        self.assertEqual(bm25["size"], 50)
        self.assertEqual(knn["knn"]["k"], 50)
        self.assertEqual(self.cfg.graph_rerank_top_k, 50)
        self.assertEqual(self.cfg.branch_top_k, 20)
        self.assertEqual(self.cfg.final_top_k, 10)
        self.assertEqual(self.cfg.rrf_constant, 60)
        self.assertEqual(self.cfg.context_max_chars, 100_000)
        self.assertEqual(self.cfg.triple_max_chars, 5_000)
        with self.assertRaises(ValueError):
            Settings(branch_top_k=3, final_top_k=10)

    def test_rrf_deduplicates_and_retains_cross_path_ranks(self):
        chunks = {i: Ranked(Chunk.from_hit(hit(i))) for i in ("a", "b", "c")}
        merged = fuse({"text_rag": [chunks["a"], chunks["b"], chunks["b"]],
                      "kg_rag": [chunks["c"], chunks["b"]]}, 60, "hybrid")
        self.assertEqual([r.chunk.key for r in merged], ["b", "a", "c"])
        self.assertEqual(merged[0].ranks, {"text_rag": 2, "kg_rag": 2, "hybrid": 1})
        self.assertAlmostEqual(merged[0].scores["hybrid"], 2 / 62)

    def test_relation_semantics_fallback_and_direction(self):
        rows = [edge(), edge("r2", full_type=" "), edge("r3", head="定位销", tail="启动盘")]
        rows.append(dict(edge("r4", full_type=None), main_type=None, sub_type=None))
        relations = [relation_record(row) for row in rows]
        triples = unique_triples(relations)
        self.assertEqual(len(triples), 2)
        self.assertEqual(triples[0]["relation"], "包含(装有)")
        self.assertEqual(triples[0]["edge_ids"], ["r1", "r2"])
        self.assertEqual(triples[1]["head"], "定位销")
        self.assertIsNone(relations[-1]["relation"])
        self.assertEqual(relations[0]["locations"], [("手册 A", "001")])

    def test_modes_share_backend_prompt_and_hybrid_uses_both_baselines(self):
        results = {mode: self.runner.run_question(self.question, mode) for mode in MODES}
        only, text, graph, hybrid = results.values()
        self.assertEqual(len({r["messages"][0]["content"] for r in results.values()}), 1)
        self.assertFalse(only["context"]["text"])
        self.assertFalse(text["context"]["triples"])
        self.assertEqual(graph["context"]["triples"], hybrid["context"]["triples"])
        self.assertTrue(graph["context"]["triples"])
        self.assertEqual(text["retrieval"]["text"]["ranked"], hybrid["retrieval"]["text"]["ranked"])
        self.assertEqual(graph["retrieval"]["graph"]["ranked"], hybrid["retrieval"]["graph"]["ranked"])
        self.assertIn("bm25", [r["key"] for r in text["retrieval"]["final_ranked"]])
        self.assertIn("kg", [r["key"] for r in hybrid["retrieval"]["final_ranked"]])
        self.assertEqual(sum(stage == "embedding" for stage, _ in self.clients.calls), 3)
        generations = [payload[1] for stage, payload in self.clients.calls if stage == "generation"]
        self.assertEqual(len(generations), 4)
        self.assertEqual(len(set(generations)), 1)

    def test_llm_only_does_not_open_or_query_database_or_embed(self):
        records = []
        manifest = self.runner.run_batch([("x", self.question)], ["llm-only"], records.append)
        self.assertEqual([stage for stage, _ in self.clients.calls], ["generation"])
        self.assertTrue(manifest["valid"])
        self.assertEqual(manifest["snapshot"], {"es": None, "neo4j": None})
        self.assertEqual(records[0]["retrieval_status"], "not_applicable")
        self.assertFalse(records[0]["history"])
        self.assertIn("可以依据自身知识回答", records[0]["messages"][0]["content"])

    def test_empty_graph_allows_hybrid_text_results(self):
        self.clients.names = []
        graph = self.runner.run_question(self.question, "kg-rag")
        self.assertEqual(graph["retrieval_status"], "empty")
        self.assertEqual(graph["retrieval_reason"], "no_matching_entities")
        self.assertEqual([stage for stage, _ in self.clients.calls], ["entity_match", "generation"])
        hybrid = self.runner.run_question(self.question, "hybrid")
        self.assertEqual(hybrid["retrieval_status"], "ok")
        self.assertEqual(hybrid["retrieval"]["graph"]["status"], "empty")
        self.assertTrue(hybrid["context"]["chunks"])

    def test_location_partial_failure_and_keyword_ids(self):
        self.clients.location_hits = [hit("both", chunk_id="001"), hit("wrong", chunk_id="002", source="另一本"),
                                      hit("blank", text="", chunk_id="002")]
        result = self.runner.run_question(self.question, "kg-rag")
        self.assertEqual(result["retrieval_status"], "location_partial")
        graph = result["retrieval"]["graph"]
        self.assertEqual(graph["unresolved_locations"], [("手册 A", "002")])
        self.assertEqual(graph["blank_text_locations"], [("手册 A", "002")])
        self.assertEqual(parse_locations('{"A.txt":[1,"001"]}')[0], {("A.txt", "1"), ("A.txt", "001")})
        query = dict(self.clients.calls)["es_locations"]["query"]
        self.assertEqual(query["bool"]["should"][0]["bool"]["filter"][1], {"terms": {"chunk_id": ["001", "002"]}})
        self.clients.location_hits = []
        result = self.runner.run_question(self.question, "kg-rag")
        self.assertEqual(result["retrieval_status"], "location_failure")
        self.assertFalse(result["context"]["chunks"])
        self.assertTrue(result["context"]["triples"])

    def test_service_failure_distinct_from_empty_and_partial_trace_saved(self):
        self.clients.failed_stages.add("es_locations")
        result = self.runner.run_question(self.question, "hybrid")
        self.assertEqual(result["status"], "service_error")
        self.assertEqual(result["retrieval_status"], "service_error")
        self.assertEqual(result["error"]["stage"], "es_locations")
        self.assertIsNone(result["answer"])
        self.assertIsNone(result["messages"])
        self.assertTrue(result["retrieval"]["text"]["ranked"])
        self.assertTrue(result["retrieval"]["graph"]["relations"])
        self.assertNotIn("generation", dict(self.clients.calls))

    def test_generation_failure_keeps_exact_input(self):
        self.clients.failed_stages.add("generation")
        result = self.runner.run_question(self.question, "kg-rag")
        self.assertEqual(result["error"], {"stage": "generation", "code": "test_error"})
        self.assertEqual(result["retrieval_status"], "ok")
        self.assertTrue(result["context"]["chunks"])
        self.assertTrue(result["messages"][1]["content"].endswith(result["context"]["text"]))
        self.assertIsNotNone(result["elapsed_s"]["generation"])

    def test_entity_selection_is_restricted_to_existing_candidates(self):
        self.clients.names = ["启动盘", "定位销", "联轴器", "转轴"]
        self.clients.selector_response = '额外说明 ["定位销","不存在","定位销","启动盘"]'
        result = self.runner.run_question("启动盘、定位销、联轴器和转轴如何使用？", "kg-rag")
        graph = result["retrieval"]["graph"]
        self.assertEqual(graph["selected_entity_names"], ["定位销", "启动盘"])
        self.assertEqual(graph["entity_filter"], "selected")
        self.assertEqual(len(graph["matched_entities"]), 4)
        self.assertEqual(dict(self.clients.calls)["relations"]["ids"], ["0", "1"])

    def test_short_entities_and_english_substrings_are_rejected(self):
        for question, name in (("ABCX-94", "X"), ("动叶", "叶"), ("xIGV123", "IGV"), ("ABC_IGV", "IGV")):
            self.assertFalse(matches_entity(question, name))
        for question, name in (("检查igv，是否正常？", "IGV"), ("AE94.3A燃机", "AE94.3A"), ("启动盘", "启动盘")):
            self.assertTrue(matches_entity(question, name))
        self.clients.names = ["X", "IGV", "启动盘"]
        result = self.runner.run_question("XIGVX-94 与启动盘", "kg-rag")
        self.assertEqual(result["retrieval"]["graph"]["selected_entity_names"], ["启动盘"])
        self.assertEqual(len(result["retrieval"]["graph"]["boundary_rejected_entities"]), 2)

    def test_all_computes_each_path_once_and_charges_shared_embedding(self):
        self.clients.names = ["启动盘", "定位销", "联轴器", "转轴"]
        records = []
        manifest = self.runner.run_batch([("q", "启动盘、定位销、联轴器和转轴如何使用？")], MODES, records.append)
        self.assertTrue(manifest["valid"])
        for stage in ("embedding", "entity_filter", "entity_match", "bm25", "knn", "neighbors", "es_locations"):
            self.assertEqual(sum(call == stage for call, _ in self.clients.calls), 1, stage)
        _, text, graph, hybrid = records
        self.assertEqual(graph["retrieval"]["graph"], hybrid["retrieval"]["graph"])
        self.assertEqual(text["retrieval"]["text"], hybrid["retrieval"]["text"])
        self.assertEqual(graph["context"]["triples"], hybrid["context"]["triples"])
        self.assertEqual(hybrid["retrieval_cost"]["reused_paths"], ["text", "graph"])
        for row in (text, graph, hybrid):
            cost = row["retrieval_cost"]
            self.assertGreater(cost["embedding_s"], 0)
            self.assertAlmostEqual(cost["attributed_s"],
                                   sum(cost["path_without_embedding_s"].values()) + cost["embedding_s"] + cost["fusion_s"],
                                   delta=0.000003)
            self.assertEqual(row["elapsed_s"]["retrieval"], cost["attributed_s"])

    def test_input_counts_and_generation_finish_reason(self):
        record = self.runner.run_question(self.question, "kg-rag")
        self.assertEqual(record["generation_finish_reason"], "stop")
        self.assertFalse(record["generation_truncated"])
        self.assertEqual(record["generation_usage"], {"prompt_tokens": 3})
        self.assertEqual(record["input"]["text_chunks"], len(record["context"]["chunks"]))
        self.assertEqual(record["input"]["triples"], len(record["context"]["triples"]))
        self.assertEqual(record["input"]["messages_chars"], sum(len(m["content"]) for m in record["messages"]))
        self.clients.generation_finish_reason = "length"
        record = self.runner.run_question(self.question, "llm-only")
        self.assertEqual(record["generation_finish_reason"], "length")
        self.assertTrue(record["generation_truncated"])

    def test_shared_context_budget_counts_triples_and_records_actual_excerpt(self):
        cfg = replace(self.cfg, context_max_chars=105, triple_max_chars=45)
        chunk = Chunk.from_hit(hit("a", text="内容" * 100))
        triples = unique_triples([relation_record(edge()), relation_record(edge("2", head="特别长的实体" * 5))])
        result = pack_context([Ranked(chunk)], triples, cfg)
        self.assertEqual(result["length_chars"], len(result["text"]))
        self.assertLessEqual(result["length_chars"], cfg.context_max_chars)
        self.assertEqual(len(result["triples"]), 1)
        self.assertEqual(result["truncation"]["triples_omitted_by_budget"], 1)
        self.assertTrue(result["chunks"][0]["truncated"])
        self.assertIn(result["chunks"][0]["text"], result["text"])
        self.assertEqual(result["truncation"]["shortened_chunk_key"], "a")

    def test_one_batch_pin_and_detect_graph_drift(self):
        self.clients.versions = ["version-a", "version-b"]
        records = []
        manifest = self.runner.run_batch([("x", self.question), ("y", self.question)], MODES, records.append)
        self.assertFalse(manifest["valid"])
        self.assertEqual(manifest["snapshot"]["neo4j"]["status"], "changed")
        self.assertEqual(sum(stage == "open_text_snapshot" for stage, _ in self.clients.calls), 1)
        self.assertEqual(len(records), 8)
        self.assertEqual({record["run_id"] for record in records}, {manifest["run_id"]})

    def test_snapshot_failure_does_not_block_llm_only(self):
        self.clients.failed_stages.add("open_text_snapshot")
        records = []
        manifest = self.runner.run_batch([("x", self.question)], MODES, records.append)
        self.assertFalse(manifest["valid"])
        self.assertEqual(manifest["service_errors"], 3)
        self.assertEqual(records[0]["status"], "ok")
        self.assertEqual(records[-1]["error"]["stage"], "open_text_snapshot")
        json.dumps(records, allow_nan=False)

