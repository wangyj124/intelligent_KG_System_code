from unittest import TestCase

from conference_experiments.coverage import audit_rows, normalize
from conference_experiments.retrieval import Chunk


MANUAL = "AE94.3A大修手册-section02-测试.docx"


def row(reference, chapter="第2章"):
    return {"row": 2, "id": "1", "chapter": chapter, "question": "测试问题", "reference_text": reference}


def chunk(key, identifier, text, file=MANUAL):
    return Chunk.from_hit({"_id": key, "_source": {"global_id": key, "chunk_id": identifier,
                                                   "text": text, "source_files": file}})


class CoverageTests(TestCase):
    def test_reference_normalization_preserves_decimals_and_signs(self):
        self.assertEqual(normalize("约 ３６．５ ℃（± 1.0 °）"), "约36.5°c±1.0°")
        self.assertNotEqual(normalize("0.20mm"), normalize("020mm"))
        self.assertNotEqual(normalize("－5mm"), normalize("5mm"))

    def test_verbatim_reference_and_file_presence(self):
        out, _ = audit_rows([row("检查定位销")], [chunk("a", "1", "先检查定位销，再测量。")],
                            {MANUAL: {"entities": 12, "relations": 4}})
        self.assertEqual(out[0]["reference_status"], "verbatim_single")
        self.assertEqual(out[0]["gold_global_id_groups"], [("a",)])
        doc = out[0]["chapter_documents"][0]
        self.assertEqual((doc["es_chunks"], doc["neo4j_entities"], doc["neo4j_relations"]), (1, 12, 4))

    def test_adjacent_chunk_group_and_gap(self):
        left = chunk("a", "3", "密封环安装后，检查相邻连接；")
        right = chunk("b", "4", "依次记录每处间隙。")
        ref = row("检查相邻连接，依次记录每处间隙")
        actual, _ = audit_rows([ref], [left, right], {})
        self.assertEqual(actual[0]["reference_status"], "normalized_adjacent")
        self.assertEqual(actual[0]["gold_global_id_groups"], [("a", "b")])
        absent, _ = audit_rows([ref], [left, chunk("c", "5", right.text)], {})
        self.assertFalse(absent[0]["gold_global_id_groups"])

    def test_close_text_with_changed_number_stays_for_review(self):
        ref = row("如果间隙偏差超过 5.0 毫米，必须重测并记录全部测量点。")
        candidate = chunk("a", "1", "如果间隙偏差超过 6.0 毫米，必须重测并记录全部测量点。")
        hits, _ = audit_rows([ref], [candidate], {})
        self.assertEqual(hits[0]["reference_status"], "approximate_review")
        self.assertFalse(hits[0]["review_candidates"][0]["numeric_tokens_agree"])
        self.assertFalse(hits[0]["gold_global_id_groups"])

    def test_text_elsewhere_does_not_confirm_expected_file(self):
        out, _ = audit_rows([row("检查定位销")], [chunk("a", None, "检查定位销", "其它手册.docx")],
                            {MANUAL: {"entities": 1}})
        self.assertEqual(out[0]["reference_status"], "exact_other_source")
        self.assertEqual(out[0]["chapter_documents"][0]["es_chunks"], 0)
        self.assertTrue(out[0]["chapter_documents"][0]["neo4j_file_observed"])
        self.assertFalse(out[0]["gold_global_id_groups"])

