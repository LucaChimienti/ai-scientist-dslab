"""Re-grading a batch with new judges: only judge-side fingerprint differences are accepted."""
import copy
import unittest

from baseline_multimodal_harness.regrade_batch import regrade_differences

DS, GLM, OSS, KIMI = "ds", "glm", "oss", "kimi"


def fingerprint(third: str, **changes) -> dict:
    rubric = lambda j: {"rubric_path": f"rubrics/{j}/answers.json", "rubric_sha256": f"sha-{j}"}
    base = {"mode": "scored_multimodal_batch_v6_three_judges", "model": "m", "input": "text",
            "settings": {"reasoning_effort": "default"}, "prompt_sha256": "p",
            "recovery_policy": {"version": 2, "max_attempts": 3},
            "judges": {DS: {"effort": "max"}, GLM: {"effort": "low"}, third: {"effort": "x"}},
            "exams": [{"exam_id": "PhysikI/aaa", "solution_sha256": "s", "rubrics": {j: rubric(j) for j in (DS, GLM, third)}}]}
    base.update(changes)
    return base


class RegradeDifferenceTests(unittest.TestCase):
    def test_judge_swap_accepted(self):
        new = fingerprint(KIMI, recovery_policy={"version": 3, "max_attempts": 3, "pages_input": "front matter"})
        self.assertEqual(regrade_differences(fingerprint(OSS), new), ["exams", "judges", "recovery_policy"])

    def test_answering_changes_refused(self):
        for key, value in [("settings", {"reasoning_effort": "high"}), ("prompt_sha256", "q"), ("model", "n"),
                           ("recovery_policy", {"version": 2, "max_attempts": 4})]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                regrade_differences(fingerprint(OSS), fingerprint(KIMI, **{key: value}))

    def test_pages_policy_change_refused_for_page_batches(self):
        old, new = fingerprint(OSS, input="pages"), fingerprint(KIMI, input="pages")
        new["recovery_policy"] = {"version": 3, "max_attempts": 3}
        with self.assertRaises(ValueError):
            regrade_differences(old, new)

    def test_kept_judge_changes_refused(self):
        new = fingerprint(KIMI)
        new["judges"][GLM] = {"effort": "high"}
        with self.assertRaises(ValueError):
            regrade_differences(fingerprint(OSS), new)
        new = fingerprint(KIMI)
        new["exams"][0]["rubrics"][DS]["rubric_sha256"] = "other"
        with self.assertRaises(ValueError):
            regrade_differences(fingerprint(OSS), new)

    def test_exam_input_change_refused(self):
        new = copy.deepcopy(fingerprint(KIMI))
        new["exams"][0]["solution_sha256"] = "t"
        with self.assertRaises(ValueError):
            regrade_differences(fingerprint(OSS), new)


if __name__ == "__main__":
    unittest.main()
