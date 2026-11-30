from unittest import TestCase

from conference_experiments import judge, judge_report


class JudgeReportTests(TestCase):
    def test_bootstrap_of_constant_paired_difference_has_exact_endpoints(self):
        self.assertEqual(judge_report.paired_bootstrap([4, 4, 4], draws=100), [4.0, 4.0])

    def test_summary_preserves_ties_and_all_records_of_inconsistent_question(self):
        rows = []
        for question_id, totals in (("1", (50, 60, 70, 70)), ("2", (80, 70, 60, 75))):
            for mode, total in zip(judge.MODES, totals, strict=True):
                marked = question_id == "2" and mode == "llm-only"
                conflict = question_id == "1" and mode == "text-rag"
                row_id = f"{question_id}-{mode}"
                rows.append({
                    "question_id": question_id, "mode": mode, "blind_id": row_id, "answer_id": row_id,
                    "total_score": total,
                    "scores": {
                        "correctness": {"score": total - 40}, "completeness": {"score": 20}, "logic": {"score": 20},
                        "reference_conflict": {"category": "substantive_conflict" if conflict else "none",
                                               "exists": conflict, "reason": "冲突" if conflict else ""},
                        "manual_review": {"required": marked, "reason": "核查限制" if marked else ""},
                    },
                })
        result = judge_report.summarize(rows)
        reference = result["reference_and_review"]
        self.assertEqual(reference["inconsistent_question_count"], 1)
        self.assertEqual(reference["inconsistent_record_count"], 4)
        self.assertEqual(reference["manual_review_queue_count"], 5)
        self.assertEqual(reference["totals"]["manual_review_flags"], 1)
        self.assertEqual(result["first_place_counts"]["hybrid"], {"sole_first": 0, "tied_first": 1, "below_first": 1})
        paired = result["hybrid_paired_differences"][0]
        self.assertEqual((paired["wins"], paired["ties"], paired["losses"]), (1, 0, 1))
        self.assertEqual(paired["mean_difference"], 7.5)
        self.assertEqual(paired["question_differences"], {"1": 20, "2": -5})
