"""Several exams of a batch at once (--exam-workers): every exam lands in the summary, scores are unchanged."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from baseline_multimodal_harness import run_benchmark
from baseline_multimodal_harness.eval_helpers.evaluate_exam import JUDGES

MODEL = "RCP-AIaaS/openai/gpt-oss-120b"
EXAMS = ["PhysikI/aaa", "PhysikI/bbb", "PhysikII/ccc"]


class ExamWorkersTests(unittest.TestCase):
    def run_batch(self, workers: int):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        manifest = root / "exams.txt"
        manifest.write_text("\n".join(EXAMS) + "\n", encoding="utf-8")
        solution = root / "solution.json"
        solution.write_text(json.dumps({"answers": []}), encoding="utf-8")
        scores = {exam: 10.0 * (i + 1) for i, exam in enumerate(EXAMS)}
        running, peak, guard = [0], [0], threading.Lock()

        def preflight(root_, ids, answering="per_problem", input_mode="pages"):
            return [{"exam_id": i, "solution_path": str(solution), "max_points": 100.0,
                     "exam_render": {"page_count": 1}} for i in ids]

        def answer_exam(folder, references, run_dir, **kw):
            with guard:
                running[0] += 1
                peak[0] = max(peak[0], running[0])
            time.sleep(0.2)  # long enough for the other exams to start when they run in parallel
            with guard:
                running[0] -= 1
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "answers.json").write_text(json.dumps({"answers": []}), encoding="utf-8")
            (run_dir / "provenance.json").write_text(json.dumps({
                "status": "completed", "failed_problems": [], "unanswered_question_ids": [], "fallback_problems": [],
                "fallback_question_ids": [], "timing": {}, "wall_seconds": 0.2,
                "problems": [{"problem_id": "1", "status": "completed", "answer_seconds": 1.0}]}), encoding="utf-8")
            return run_dir / "answers.json"

        def grade_exam(result, solution_path, grading_dir, **kw):
            exam = "/".join(result.parent.parts[-3:-1])
            grading_dir.mkdir(parents=True, exist_ok=True)
            (grading_dir / "evaluation.json").write_text("{}", encoding="utf-8")
            return {"scope": "full_exam", "total_awarded_points": scores[exam], "total_max_points": 100.0,
                    "percentage": scores[exam], "provisional": False, "judge_disagreement_flag": False,
                    "per_judge": {m: {"percentage": scores[exam]} for m in JUDGES}, "mc_exact_match": None,
                    "percentage_mc_exact": scores[exam], "agreement": {"exam_percentage_difference": 0.0}}

        with patch.object(run_benchmark, "preflight", side_effect=preflight), \
                patch.object(run_benchmark, "available_models", return_value=[MODEL]), \
                patch.object(run_benchmark.per_problem, "answer_exam", side_effect=answer_exam), \
                patch.object(run_benchmark, "grade_exam", side_effect=grade_exam), \
                contextlib.redirect_stdout(io.StringIO()):
            summary = run_benchmark.benchmark(manifest, model=MODEL, root=root, input_mode="text",
                                              exam_workers=workers)
        return summary, peak[0]

    def test_parallel_exams_give_the_same_summary_as_sequential(self):
        sequential, peak_one = self.run_batch(1)
        parallel, peak_three = self.run_batch(3)
        self.assertEqual((peak_one, peak_three), (1, 3))
        for summary in (sequential, parallel):
            self.assertEqual(summary["status"], "completed")
            self.assertEqual([e["exam_id"] for e in summary["exams"]], EXAMS)  # order kept
            self.assertEqual([e["percentage"] for e in summary["exams"]], [10.0, 20.0, 30.0])
            self.assertEqual(summary["benchmark_score_percent"], 20.0)
        saved = json.loads(Path(parallel["exams"][0]["answers_path"]).parents[3].joinpath(
            "batches").glob("*/summary.json").__next__().read_text(encoding="utf-8"))
        self.assertEqual([e["status"] for e in saved["exams"]], ["completed"] * 3)


if __name__ == "__main__":
    unittest.main()
