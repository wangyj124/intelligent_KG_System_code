import math
import unittest

from conference_experiments.clients import ChatResult, Generation
from conference_experiments.export_v2 import (
    extract_pr_sections, manual_selection, pr_noise, pr_selection, rank_direction, record_ranks,
)
from conference_experiments.retrieval import Chunk, Ranked, RetrievalResult
from conference_experiments.retrieval_v2 import (
    EntityCatalog, QuestionRetrievalV2, SettingsV2, build_context_v2, normalize_entity, weighted_hybrid,
)


def chunk(key, name="AE94.3A大修手册-section08.docx", text="证据", embedding=None):
    return Chunk(key, key, key, key, (name,), "", text, embedding)


def node(key, name, degree=1, entity_type="部件", locations=None):
    return {"id": key, "name": name, "degree": degree, "entity_type": entity_type, "locations": locations}


def edge(key, head, tail, relation, subtype=None, positions=None):
    return {"id": key, "head_id": head, "tail_id": tail, "head": head, "tail": tail,
            "main_type": relation, "sub_type": subtype, "full_type": None, "edge_type": "RELATION",
            "locations": positions, "source_files": []}


class FakeClients:
    def __init__(self, nodes):
        self.nodes = nodes
        self.frontiers = []
        self.filtered = False
        self.rows = {}

    def graph_query(self, stage, query, **params):
        if stage == "entity_catalog":
            return self.nodes
        self.frontiers.append((stage, params["ids"]))
        return self.rows[stage]

    def embedding(self, text):
        return [1, 0]

    def chat(self, messages, generation, stage):
        self.filtered = stage == "entity_filter"
        return ChatResult('["进气导叶","第1级透平静叶","第4级透平动叶"]', None, None)


GEN = Generation("test", 0, 512)
PR = "SGC.SD.SE-2020-PR-001_0-检修.txt"


class RetrievalV2Tests(unittest.TestCase):
    def test_normalized_number_and_blade_aliases(self):
        for left, right in [
            ("压气机 ＃2 持环", "压气机二号持环"),
            ("2# 持环", "二号持环"),
            ("TV 1", "透平第一级静叶"),
            ("TB4", "第 4 级透平动叶"),
            ("CB", "压气机动叶"), ("CV", "压气机静叶"),
            ("IGV", "进口导叶"),
            ("压气机第14级动叶", "第14级压气机动叶"),
            ("压气机#2号持环", "压气机二号持环"),
            ("磁力座 靠表", "磁力座百分表"),
        ]:
            self.assertEqual(normalize_entity(left), normalize_entity(right), (left, right))
        self.assertEqual(normalize_entity("ABCDE"), "abcde")
        self.assertEqual(normalize_entity("TB4", domain_aliases=False), "tb4")

    def test_sparse_links_add_vector_candidates_before_filter(self):
        clients = FakeClients([node("0", "进气导叶"), node("1", "第1级透平静叶"), node("2", "第4级透平动叶"),
                               node("3", "其他节点"), node("4", "运行时间", entity_type="运行数据")])
        cfg = SettingsV2()
        catalog = EntityCatalog(clients, cfg)
        calls = []

        def fake_vectors(vector, excluded):
            calls.append((vector, excluded))
            return [("第1级透平静叶", 0.9), ("第4级透平动叶", 0.8), ("其他节点", 0.7)]

        catalog.vector_candidates = fake_vectors
        search = QuestionRetrievalV2(clients, cfg, GEN, "如何检查 IGV？", catalog)
        branch = search.trace.setdefault("graph", {})
        selected = search._select_seeds(branch)
        self.assertEqual([row["id"] for row in selected], ["0", "1", "2"])
        self.assertEqual(branch["matched_entities"][0]["match_kind"], "normalized")
        self.assertTrue(clients.filtered)
        self.assertEqual(calls, [([1, 0], {"进气导叶"})])

    def test_measurements_stay_and_normalized_noise_is_filtered_across_types(self):
        clients = FakeClients([node("s", "轴承座"), node("m", "径向位移", entity_type="运行数据"),
                               node("o", "DYN　OH", entity_type="故障症状"),
                               node("p", "人名", entity_type="检修人员"),
                               node("t", "运行小时数传感器", entity_type="部件")])
        clients.rows["v2_hop1"] = [edge("m", "s", "m", "采取"), edge("o", "s", "o", "采取"),
                                   edge("p", "s", "p", "采取"), edge("t", "s", "t", "采取")]
        cfg = SettingsV2(graph_expansion_hops=1, entity_vector_enabled=False)
        search = QuestionRetrievalV2(clients, cfg, GEN, "径向位移与 DYN OH")
        self.assertEqual([n["id"] for n, _ in search.catalog.exact(search.question)], ["m"])
        rows, _ = search._expand([search.catalog.nodes["s"]], {})
        self.assertEqual({row["id"] for row in rows}, {"m", "t"})

    def test_literal_llm_choice_retains_matching_alias_nodes(self):
        clients = FakeClients([node("n", "3号缸"), node("h", "#3缸"), node("t", "3#缸"),
                               node("g", "百分表"), node("a", "靠表")])
        search = QuestionRetrievalV2(clients, SettingsV2(), GEN, "3号缸上如何使用百分表？")
        search._select_entities = lambda names, trace: ["3号缸", "百分表"]
        self.assertEqual({n["id"] for n in search._select_seeds({})}, {"n", "h", "t", "g", "a"})

    def test_second_hop_filters_hubs_and_prefers_business_edge(self):
        clients = FakeClients([node("seed", "种子"), node("hub", "螺栓", degree=81), node("small", "小节点"),
                               node("p", "检修人员甲", entity_type="检修人员"),
                               node("n", "采纳"), node("m", "包含")])
        clients.rows = {
            "v2_hop1": [edge("h", "seed", "hub", "包括"), edge("s", "seed", "small", "发生"),
                        edge("p", "seed", "p", "发生"), edge("d", "seed", "n", "执行", "审核")],
            "v2_hop2": [edge("x", "small", "m", "包含"), edge("y", "small", "n", "采取")],
        }
        cfg = SettingsV2(second_hop_neighbors_per_frontier=1)
        search = QuestionRetrievalV2(clients, cfg, GEN, "问题")
        trace = {}
        result, _ = search._expand([search.catalog.nodes["seed"]], trace)
        self.assertEqual([row["id"] for row in result], ["s", "h", "y"])
        self.assertEqual(clients.frontiers[-1], ("v2_hop2", ["small"]))
        self.assertEqual(trace["blocked_second_hop_frontier"], [{"name": "螺栓", "degree": 81}])

    def test_location_budget_prioritizes_edge_anchors(self):
        cfg = SettingsV2(graph_rerank_top_k=1)
        search = QuestionRetrievalV2(FakeClients([]), cfg, GEN, "问题")
        name = "手册"
        search.trace["graph"] = {}
        search._retrieve_locations = lambda _: [chunk("a", name, embedding=[1, 0]), chunk("z", name, embedding=[1, 0])]
        seeds = [node("seed", "种子", locations='{"手册":["a"]}')]
        edges = [{"id": "edge", "locations": [(name, "z")], "invalid_locations": False}]
        result, status, _ = search._rank_locations(seeds, [], edges, search.trace["graph"])
        self.assertEqual(status, "ok")
        self.assertEqual([x.chunk.key for x in result], ["z"])
        self.assertEqual(result[0].scores["edge_occurrence"], 1)
        self.assertEqual(search.trace["graph"]["rerank_excluded_chunks"], 1)

    def test_neighbors_supply_locations_only_for_sparse_edges_and_first_hop(self):
        search = QuestionRetrievalV2(FakeClients([]), SettingsV2(), GEN, "问题")
        name = "手册"
        seeds = [node("seed", "种子", locations='{"手册":["s"]}')]
        neighbors = [node("first", "一跳", locations='{"手册":["n1"]}'),
                     node("second", "二跳", locations='{"手册":["n2"]}')]
        hop1 = {"id": "first", "hop": 1, "head_id": "seed", "tail_id": "first",
                "locations": [], "invalid_locations": False}
        hop2 = {"id": "second", "hop": 2, "head_id": "first", "tail_id": "second",
                "locations": [], "invalid_locations": False}
        for count in (29, 30):
            hop2["locations"] = [(name, str(i)) for i in range(count)]
            search.trace["graph"] = {}
            requested = []
            search._retrieve_locations = lambda locations: requested.extend(locations) or [
                chunk("s", name, embedding=[1, 0])]
            search._rank_locations(seeds, neighbors, [hop1, hop2], search.trace["graph"])
            self.assertNotIn((name, "n2"), requested)
            self.assertEqual((name, "n1") in requested, count < 30)
            self.assertIn((name, "0"), requested)

    def test_location_bonus_breaks_close_cosine_ranks(self):
        search = QuestionRetrievalV2(FakeClients([]), SettingsV2(), GEN, "问题")
        search.trace["graph"] = {}
        search._retrieve_locations = lambda _: [chunk("s", "手册", embedding=[1, 0]),
                                               chunk("e", "手册", embedding=[0.98, math.sqrt(1 - 0.98**2)])]
        ranked, _, _ = search._rank_locations(
            [node("seed", "种子", locations='{"手册":["s"]}')], [],
            [{"id": "edge", "locations": [("手册", "e")], "invalid_locations": False}],
            search.trace["graph"])
        self.assertEqual([hit.chunk.key for hit in ranked], ["e", "s"])
        self.assertAlmostEqual(ranked[0].scores["rerank_score"], 0.98 + 0.05 * math.log1p(3))

    def test_hybrid_text_only_heads_remain_in_top_six(self):
        text = [Ranked(chunk(f"text{i}")) for i in range(3)]
        shared = [Ranked(chunk(f"shared{i}")) for i in range(14)]
        cfg = SettingsV2()
        ranked, final, protected = weighted_hybrid(text + shared, shared, cfg)
        self.assertTrue({hit.chunk.key for hit in text} <= {hit.chunk.key for hit in final[:6]})
        self.assertEqual(len(protected), 6)
        head = next(hit for hit in ranked if hit.chunk.key == "text0")
        self.assertAlmostEqual(head.scores["hybrid"], 0.65 / 21)

    def test_hybrid_retains_text_floor_after_pr_dedup(self):
        text = [Ranked(chunk(f"pr{i}", PR)) for i in range(4)] + [Ranked(chunk("m1")), Ranked(chunk("m2"))]
        graph = [Ranked(chunk("g1")), Ranked(chunk("m2")), Ranked(chunk("g2"))]
        cfg = SettingsV2(final_top_k=5, hybrid_text_floor=4)
        full, final, protected = weighted_hybrid(text, graph, cfg)
        self.assertEqual(protected, ["pr0", "pr1", "m1", "m2"])
        self.assertEqual(len(final), 5)
        self.assertEqual(sum(PR in hit.chunk.source_files for hit in final), 2)
        self.assertGreater(full[0].scores["hybrid"], full[-1].scores["hybrid"])
        self.assertNotIn("pr2", [hit.chunk.key for hit in final])

    def test_source_labels_are_added_only_at_packing(self):
        items = [Ranked(chunk("m")), Ranked(chunk("p", PR))]
        result = RetrievalResult(items, [], "ok")
        ctx, messages = build_context_v2(result, SettingsV2(), "如何检修？")
        self.assertIn("[大修手册]", ctx["text"])
        self.assertIn("[现场PR案例]", ctx["text"])
        self.assertIn("标准规程", messages[0]["content"])
        self.assertFalse(items[0].chunk.source_files[0].startswith("["))
        _, disabled = build_context_v2(result, SettingsV2(source_labels=False), "如何检修？")
        self.assertNotIn("[现场PR案例]", disabled[1]["content"])

    def test_complete_pr_sections_across_chunks(self):
        pieces = [
            chunk("first", PR, "## 问题描述\n首段。\n\n次段。"),
            chunk("next", PR, "延续。\n## 答复/处理建议\n建议检查\n## 实施反馈：已复测\n结果正常。\n## 附件\n附件路径"),
        ]
        sections = extract_pr_sections(pieces)
        problem = sections["problem_description"]["passages"][0]
        self.assertEqual(problem["chunk_keys"], ["first", "next"])
        self.assertEqual(problem["text"], "首段。\n\n次段。\n延续。")
        self.assertEqual(sections["reply_and_treatment"]["passages"][0]["text"], "建议检查")
        self.assertEqual(sections["implementation_feedback"]["passages"][0]["text"], "已复测\n结果正常。")

    def test_html_pr_core_sections_and_noise_filtering(self):
        pieces = [
            chunk("0", PR, "<img src='internal-image.png'><figure></figure>"),
            chunk("1", PR, "<table><tr><td>运行小时数</td><td>OH</td><td>1200</td></tr></table>"),
            chunk("2", PR, "<td><p>问题描述：</p><p>发现已有裂纹。</p></td>"),
            chunk("3", PR, "<td>答复：评估后更换。</td><td><p>处理建议：</p><p>安排复查。</p></td>"),
            chunk("4", PR, "<td>实施反馈：</td><td>已更换并完成复查。</td>"),
        ]
        self.assertIsNotNone(pr_noise(pieces[0]))
        self.assertEqual(pr_noise(pieces[1]), "runtime_table_only")
        picked, sections, excluded, _, _, _ = pr_selection(pieces, ["裂纹"])
        self.assertEqual([p.key for p in picked], ["2", "3", "4"])
        self.assertEqual(set(excluded), {"0", "1"})
        self.assertEqual(sections["problem_description"]["passages"][0]["text"], "发现已有裂纹。")
        self.assertEqual(sections["reply_and_treatment"]["passages"][1]["text"], "安排复查。")
        self.assertEqual(sections["implementation_feedback"]["passages"][0]["text"], "已更换并完成复查。")

    def test_manual_per_document_cap_and_keyword_priority(self):
        pieces = [chunk(str(i), text=("第4级透平动叶" if i == 4 else f"普通块{i}")) for i in range(5)]
        self.assertEqual([c.key for c, _ in manual_selection(pieces, ["第4级透平动叶"])], ["4"])
        self.assertEqual(len(manual_selection(pieces[:4], ["第4级透平动叶"])), 4)

    def test_rank_for_unseen_chunk_is_missing(self):
        self.assertEqual(record_ranks([{"key": "a"}], {"a", "b"}), {"a": 1, "b": None})
        self.assertEqual(rank_direction(None, 2), "new_hit")
        self.assertEqual(rank_direction(2, None), "dropped")


if __name__ == "__main__":
    unittest.main()

