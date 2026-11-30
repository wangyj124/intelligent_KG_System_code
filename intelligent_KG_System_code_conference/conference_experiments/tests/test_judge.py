import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from conference_experiments import judge


def score_fixture():
    return {
        "correctness": {"score": 50, "deductions": [{"points": 10, "reason": "压力单位写错"}]},
        "completeness": {"score": 18, "deductions": [{"points": 2, "reason": "缺少液位检查"}]},
        "logic": {"score": 20, "deductions": []},
        "reference_conflict": {"category": "none", "exists": False, "reason": ""},
        "manual_review": {"required": False, "reason": ""},
    }


class JudgeTests(TestCase):
    def test_score_ranges_types_and_python_total(self):
        valid = score_fixture()
        self.assertEqual(judge.validate_score(valid), 88)
        for bad_score in (True, -1, 61, 50.0, "50"):
            invalid = score_fixture()
            invalid["correctness"]["score"] = bad_score
            with self.subTest(score=bad_score), self.assertRaises(judge.JudgeError):
                judge.validate_score(invalid)

    def test_conflict_reason_and_balanced_deductions(self):
        item = score_fixture()
        item["reference_conflict"] = {"category": "substantive_conflict", "exists": True, "reason": ""}
        with self.assertRaises(judge.JudgeError):
            judge.validate_score(item)
        item["reference_conflict"]["reason"] = "原文为 10 mm，参答为 12 mm"
        self.assertEqual(judge.validate_score(item), 88)
        item["correctness"]["deductions"][0]["points"] = 7
        with self.assertRaises(judge.JudgeError):
            judge.validate_score(item)

    def test_reference_gap_and_manual_review_require_consistent_fields(self):
        item = score_fixture()
        conflict = item["reference_conflict"]
        conflict.update(category="insufficient_evidence", reason="原文没有给出扭矩")
        review = item["manual_review"]
        review.update(required=True, reason="请核对答案给出的扭矩")
        self.assertEqual(judge.validate_score(item), 88)
        conflict["exists"] = True
        with self.assertRaises(judge.JudgeError):
            judge.validate_score(item)
        conflict["exists"] = False
        review["reason"] = ""
        with self.assertRaises(judge.JudgeError):
            judge.validate_score(item)

    def test_sampling_keeps_four_methods_per_question_and_shuffles(self):
        refs = {str(i): judge.Reference("问题", "参考原文", "参考答案") for i in range(1, 123)}
        answers = {(q, m): (f"{q}-{m}", f"答案 {q}") for q in refs for m in judge.MODES}
        ids, jobs = judge.make_jobs(refs, answers, 20261127)
        self.assertEqual(ids, ["5", "76", "34", "105", "39"])
        self.assertEqual((ids, jobs), judge.make_jobs(refs, answers, 20261127))
        self.assertEqual(len({job.blind_id for job in jobs}), 20)
        for identifier in ids:
            self.assertEqual({job.mode for job in jobs if job.question_id == identifier}, set(judge.MODES))
        self.assertNotEqual([(q, m) for q in ids for m in judge.MODES],
                            [(job.question_id, job.mode) for job in jobs])

    def test_blind_request_contains_one_answer_no_method_or_identity_fields(self):
        job = judge.Job("blind", "99", "marked-id", "hybrid",
                        judge.Reference("题干", "段落", "参考回答"), "这条 Hybrid KG-RAG 答案只包含测试文本", 2)
        messages = judge.prompt_for(job, "评分只输出 JSON")
        fields = json.loads(messages[1]["content"])
        self.assertEqual(set(fields), {"问题", "参考原文", "参考答案", "待评价答案"})
        self.assertNotIn("KG-RAG", fields["待评价答案"])
        self.assertNotIn("marked-id", messages[1]["content"])

    def test_full_schedule_keeps_pilot_records_and_shuffles_remaining_pairs(self):
        refs = {str(i): judge.Reference("问题", "原文", "参答") for i in range(1, 123)}
        answers = {(q, mode): (f"{q}-{mode}", "答案") for q in refs for mode in judge.MODES}
        _, pilot = judge.make_jobs(refs, answers, 20261127)
        selected, full = judge.make_jobs(refs, answers, 20261127, full=True)
        self.assertEqual(pilot, full[:20])
        self.assertEqual(len(selected), 122)
        self.assertEqual({(job.question_id, job.mode) for job in full}, set(answers))
        self.assertEqual(len({job.blind_id for job in full}), 488)
        self.assertEqual([job.order for job in full], list(range(1, 489)))
        remaining = [job.question_id for job in full[20:]]
        self.assertNotEqual(remaining, sorted(remaining, key=int))

    def test_retry_and_resume_skip_the_previously_saved_success(self):
        job = judge.Job("blind", "99", "marked-id", "hybrid",
                        judge.Reference("题干", "段落", "参考回答"), "答案", 2)
        rubric = score_fixture()
        raw = {"id": "mock-response", "model": "qwen4-max", "usage": {"total_tokens": 10}}
        with TemporaryDirectory() as name:
            path = Path(name)
            (path / "records").mkdir()
            (path / "attempts").mkdir()
            with patch.object(judge, "provider_request",
                              side_effect=(judge.JudgeError("http_503", True), (raw, rubric, 88))) as api, \
                    patch.object(judge.time, "sleep"):
                row, skipped = judge.run_job(job, "prompt", None, "mock-key", path, 10, 3)
                self.assertFalse(skipped)
                self.assertEqual([a["status"] for a in row["attempts"]], ["failed", "ok"])
                stored = (path / "records/blind.json").stat().st_mtime_ns
                row2, skipped2 = judge.run_job(job, "prompt", None, "mock-key", path, 10, 3)
                self.assertEqual(row, row2)
                self.assertTrue(skipped2)
                self.assertEqual(api.call_count, 2)
                self.assertEqual((path / "records/blind.json").stat().st_mtime_ns, stored)

