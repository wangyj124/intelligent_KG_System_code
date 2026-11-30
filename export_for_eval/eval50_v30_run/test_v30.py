from unittest import TestCase

import run_judge as scoring
import run_retrieval as run
from conference_experiments.clients import Generation
from conference_experiments.retrieval import Chunk, Ranked, RetrievalResult
from conference_experiments.retrieval_v2 import (
    ProvenanceCatalog, QuestionRetrievalV2, SettingsV2, build_context_v2, document_only_pr_locations,
)
from conference_experiments.runner import TRIPLE_HEADER


TXT = "SGC.SD.SE-2020-PR-034_0-合并 PR.txt"
MD = "ed10b16f-9a00-4186-83b3-784d16fdbe02_sgc.sd.se-2020-pr-034_0-旧标题_er_12_3.md"
TRIPLES = [{"head": "头", "relation": "关系", "tail": "尾"}]
GEN = Generation("test", 0, 512)


class V30Tests(TestCase):
    def test_alias_resolution_requires_unique_single_chunk_target(self):
        ok = ProvenanceCatalog({TXT: {"0"}}, {TXT: 1})
        self.assertEqual(ok.resolve((MD, "17")), ((TXT, "0"), "pr_number_merged_txt"))
        self.assertEqual(ok.resolve((TXT, None)), ((TXT, "0"), "document_only_single_chunk_txt"))
        self.assertEqual(document_only_pr_locations('{"SGC.SD.SE-2020-PR-034_x.txt": [], "other": []}'),
                         ("SGC.SD.SE-2020-PR-034_x.txt",))
        duplicate_hits = ProvenanceCatalog({TXT: {"0"}}, {TXT: 2})
        self.assertIsNone(duplicate_hits.resolve((MD, "17")))
        alternative = TXT.replace("合并 PR", "另一个")
        ambiguous = ProvenanceCatalog({TXT: {"0"}, alternative: {"0"}}, {TXT: 1, alternative: 1})
        self.assertIsNone(ambiguous.resolve((MD, "17")))

    def test_aliases_add_exact_edge_seed_and_neighbor_weights(self):
        class Client:
            def provenance_catalog(self):
                return ProvenanceCatalog({TXT: {"0"}}, {TXT: 1})

        cfg = SettingsV2(resolve_provenance_aliases=True)
        subject = QuestionRetrievalV2(Client(), cfg, GEN, "测试", object())
        physical = Chunk("a", "a", None, "0", (TXT,), "", "证据", [1, 0])
        subject._retrieve_locations = lambda pairs: [physical] if (TXT, "0") in pairs else []
        subject.query_vector = lambda _: [1, 0]
        edge = {"id": "edge", "locations": [(MD, "17"), (TXT, "0")],
                "document_only_pr_locations": (), "invalid_locations": False, "hop": 1, "head_id": "s", "tail_id": "n"}
        seed = {"id": "s", "locations": '{"' + TXT + '":[]}'}
        neighbor = {"id": "n", "locations": '{"' + MD + '":[17]}'}
        trace = {}
        ranked, status, _ = subject._rank_locations([seed], [neighbor], [edge], trace)
        self.assertEqual(status, "ok")
        self.assertAlmostEqual(ranked[0].scores["location_weight"], 7.35)
        self.assertEqual(trace["alias_resolved_locations"], 2)
        self.assertEqual(trace["alias_resolved_document_only_locations"], 1)
        self.assertEqual(trace["alias_resolved_edge_ids"], ["edge"])

    def test_adaptive_gate_at_boundary_and_blind_es_evidence(self):
        chunk = Ranked(Chunk("a", "a", None, "0", (TXT,), "", "原文保持完整", None))
        graph = RetrievalResult([chunk], TRIPLES, "ok")
        settings = SettingsV2(adaptive_triple_gating=True, hybrid_include_triples=False)
        for size, inject in ((40, True), (41, False)):
            question = "问" * size
            search = QuestionRetrievalV2(None, settings, GEN, question, object())
            search._results = {"graph": graph, "text": RetrievalResult([chunk], [], "ok")}
            hybrid = search.run("hybrid")
            self.assertEqual(hybrid.triples, TRIPLES if inject else [])
            self.assertIs(search.run("kg-rag"), graph)
            context, messages = build_context_v2(hybrid, settings, question)
            original, passages = run.evidence(messages, question)
            self.assertEqual(original, context["text"])
            self.assertNotIn(TRIPLE_HEADER, passages)
            self.assertIn("原文保持完整", passages)
            task = scoring.FaithfulnessJob("blind", "Q01", "answer", "hybrid", scoring.judge.Reference(question, "参", "答案"),
                                           "KG-RAG 结果和三元组", 1, passages)
            blind_packet = scoring.messages_for(task, "评审")[1]["content"]
            self.assertNotIn("KG-RAG", blind_packet)
            self.assertNotIn("三元组", blind_packet)
            self.assertIn("原文保持完整", blind_packet)
