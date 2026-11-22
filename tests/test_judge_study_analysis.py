"""Judge-study analysis on a tiny hand-checkable study: bias, spread, floor handling, family, rubric shift."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from baseline_multimodal_harness import judge_study_analysis as ana

J = ["X/deepseek-judge", "X/glm-judge", "X/strict-judge"]
A = ["Y/deepseek-answer", "Y/weak-answer"]
EXAMS = ["P/e1", "P/e2"]
# percentage per (judge, answer model): the same on both exams
PCT = {(J[0], A[0]): 92, (J[1], A[0]): 90, (J[2], A[0]): 80,
       (J[0], A[1]): 2, (J[1], A[1]): 2, (J[2], A[1]): 8}


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def study(folder: Path, shift: float = 0.0):
    folder.mkdir(parents=True)
    write_csv(folder / "exam_scores.csv", ["answer_model", "exam_id", "judge", "rubric_judge", "awarded", "max",
                                           "percentage", "human_review"],
              [[a, e, j, J[0], 0, 100, PCT[(j, a)] + shift, 0] for (j, a) in PCT for e in EXAMS])
    write_csv(folder / "grades_long.csv", ["answer_model", "exam_id", "question_id", "type", "judge", "rubric_judge",
                                           "awarded", "max", "human_review"],
              [[a, e, q, t, j, J[0], aw, 1, 0] for (j, a) in PCT for e in EXAMS
               for q, t, aw in (("1", "multiple_choice", 1), ("2", "free_response", 0.5 if j == J[2] else 1))])
    cells = [{"judge": j, "answer_model": a, "exam_id": e, "status": "done"} for (j, a) in PCT for e in EXAMS]
    (folder / "status.json").write_text(json.dumps({"cells": cells}), encoding="utf-8")


class AnalysisTests(unittest.TestCase):
    def test_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            main, own = Path(tmp) / "shared", Path(tmp) / "own"
            study(main)
            study(own, shift=1.5)
            result = ana.analyse(main, compare=own, floor=20)
            ana.write(result, main, study="shared", compare_name="own", floor=20)
            s = {r["judge"]: r for r in result["summary"]}
            self.assertEqual(result["floored"], [A[1]])  # reference 2 % < floor
            # reference: answer 0 -> median(92, 90, 80) = 90; answer 1 -> median(2, 2, 8) = 2
            self.assertAlmostEqual(s[J[0]]["bias"], 1.0)    # (+2 and 0) / 2
            self.assertAlmostEqual(s[J[2]]["bias"], -2.0)   # (-10 and +6) / 2
            self.assertAlmostEqual(s[J[2]]["spread"], 8.0)
            self.assertAlmostEqual(s[J[2]]["fr_percent"], 50.0)  # floor answers left out
            self.assertIsNone(s[J[0]]["family_preference"])  # no other non-floor answers to compare with
            self.assertAlmostEqual(s[J[1]]["rubric_shift"], 1.5)
            self.assertTrue((main / "analysis.md").exists())
            with open(main / "judge_summary.csv", encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 3)


if __name__ == "__main__":
    unittest.main()
