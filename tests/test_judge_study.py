"""Judge study: new judges get valid settings, the benchmark judges are untouched, cells and tables are complete."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from baseline_multimodal_harness import judge_study
from baseline_multimodal_harness.derive_rubrics import rubric_settings
from baseline_multimodal_harness.eval_helpers.evaluate_exam import JUDGES, judge_settings
from baseline_multimodal_harness.models import JUDGE_STUDY_MODELS, RUBRIC_MODELS, STUDY_JUDGE_SETTINGS
from baseline_multimodal_harness.output_paths import benchmark_root, exam_runs, model_root, model_slug

ANSWER_MODEL = "SwissAI-Research/Qwen/Qwen3.8-27B"
EXAMS = ["PhysikI/aaa", "PhysikII/bbb"]


class SettingsTests(unittest.TestCase):
    def test_benchmark_judges(self):
        self.assertEqual(JUDGES, RUBRIC_MODELS)
        self.assertEqual(RUBRIC_MODELS, ("RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017", "CSCS-Inference/zai-org/GLM-5.3",
                                         "RCP-AIaaS/moonshotai/Kimi-K3.1-Pro"))
        self.assertTrue(set(RUBRIC_MODELS) <= set(JUDGE_STUDY_MODELS))
        self.assertEqual(len(set(JUDGE_STUDY_MODELS)), 9)
        expected = {"RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017": ("max", 1.0),
                    "CSCS-Inference/zai-org/GLM-5.3": ("low", 0.0), "RCP-AIaaS/openai/gpt-oss-120b": ("high", 0.0)}
        for model, (effort, temperature) in expected.items():
            s = judge_settings(model)
            self.assertEqual((s.reasoning_effort, s.temperature), (effort, temperature))

    def test_new_judges_valid_and_same_for_rubrics(self):
        for model in STUDY_JUDGE_SETTINGS:
            judge, (derive, fallback) = judge_settings(model), rubric_settings(model)
            self.assertEqual(judge.temperature, 0.0 if "Qwen" in model or "Kimi" in model else 1.0)
            self.assertEqual(judge.request_options(model), derive.request_options(model))
            self.assertIsNone(fallback)
        self.assertEqual(judge_settings("CSCS-Inference/google/gemma-4-31B-it").request_options(
            "CSCS-Inference/google/gemma-4-31B-it")["extra_body"], {"chat_template_kwargs": {"enable_thinking": True}})


class RateLimitTests(unittest.TestCase):
    def test_derivation_waits_and_resends_after_429(self):
        import contextlib, io
        from baseline_multimodal_harness import derive_rubrics
        from test_rubrics import free

        class RateLimitError(Exception):
            pass
        model = "CSCS-Inference/google/gemma-4-31B-it"
        transcription = {"answers": [free("2b", 3, notes="none")]}
        good = {"items": [{"question_id": "2b", "partial_credit": [dict(description="A", points=1.5),
                                                                   dict(description="B", points=1.5)],
                           "derivation_note": "From the official solution."}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data/prepared_solutions/PhysikI/abc/answers.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(transcription), encoding="utf-8")
            calls = []

            def flaky(request, out, validate, **kw):
                calls.append(1)
                if len(calls) == 1:
                    raise RateLimitError("429")
                return validate(json.loads(json.dumps(good)))
            settings, fallback = rubric_settings(model)
            with patch.object(derive_rubrics, "stream_json", side_effect=flaky), \
                    patch.object(derive_rubrics.time, "sleep") as sleep, contextlib.redirect_stdout(io.StringIO()):
                result = derive_rubrics.derive("PhysikI/abc", model, settings, root=Path(tmp), fallback_effort=fallback)
            self.assertEqual((result["status"], len(calls), sleep.call_count), ("derived", 2, 1))
            self.assertFalse((path.parent / "rubrics" / model_slug(model) / "human_review.json").exists())

            def cut(n_failures):  # dropped streams: one same-settings retry when there is no effort fallback
                def stream(request, out, validate, **kw):
                    calls.append(1)
                    if len(calls) <= n_failures:
                        raise ValueError("Incomplete response: finish_reason=None")
                    return validate(json.loads(json.dumps(good)))
                return stream
            for failures, status in ((1, "derived"), (2, "failed")):
                calls.clear()
                with patch.object(derive_rubrics, "stream_json", side_effect=cut(failures)), \
                        contextlib.redirect_stdout(io.StringIO()):
                    result = derive_rubrics.derive("PhysikI/abc", model, settings, root=Path(tmp),
                                                   fallback_effort=fallback, force=True)
                self.assertEqual((result["status"], len(calls)), (status, 2))


class StudyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        rows = []
        for exam in EXAMS:
            run = exam_runs(self.root, ANSWER_MODEL, exam, run_set="vs") / "run1"
            run.mkdir(parents=True)
            (run / "answers.json").write_text("{}", encoding="utf-8")
            rows.append({"exam_id": exam, "status": "completed", "answer_dir": str(run),
                         "answers_path": str(run / "answers.json")})
            prepared = self.root / "data/prepared_solutions" / exam
            prepared.mkdir(parents=True)
            (prepared / "answers.json").write_text(json.dumps({"answers": [
                {"question_id": "1a", "type": "multiple_choice"}, {"question_id": "1b", "type": "free_response"}]}))
            for judge in JUDGE_STUDY_MODELS[:2]:
                rubric = prepared / "rubrics" / model_slug(judge) / "answers.json"
                rubric.parent.mkdir(parents=True)
                rubric.write_text("{}", encoding="utf-8")
        summary = model_root(self.root, ANSWER_MODEL, run_set="vs") / "batches/imported_x/summary.json"
        summary.parent.mkdir(parents=True)
        summary.write_text(json.dumps({"model": ANSWER_MODEL, "exams": rows}), encoding="utf-8")

    def fake_grade(self, answers, rubric, solution, out, judge, settings, **kw):
        if judge == JUDGE_STUDY_MODELS[1] and "PhysikII" in str(solution):
            raise ValueError("time limit")
        out.mkdir(parents=True)
        report = {"total_awarded_points": 1.5, "total_max_points": 2, "percentage": 75.0,
                  "human_review_recommended": False, "grades": [
                      {"rubric_item": "1a", "awarded_points": 1, "max_points": 1},
                      {"rubric_item": "1b", "awarded_points": 0.5, "max_points": 1}]}
        (out / "evaluation.json").write_text(json.dumps(report), encoding="utf-8")
        return report

    def test_cells_and_tables(self):
        judges = list(JUDGE_STUDY_MODELS[:3])  # the third has no rubric here
        with patch("baseline_multimodal_harness.eval.grade_with_judge", side_effect=self.fake_grade), \
                patch.object(judge_study, "ROOT", self.root):
            cells = judge_study.study("vs", EXAMS, judges, name="js", root=self.root)
        status = {(c["judge"], c["exam_id"]): c["status"] for c in cells}
        self.assertEqual(len(cells), 6)
        self.assertEqual(status[(judges[0], "PhysikII/bbb")], "done")
        self.assertEqual(status[(judges[1], "PhysikII/bbb")], "failed")
        self.assertEqual(status[(judges[2], "PhysikI/aaa")], "missing_rubric")
        folder = benchmark_root(self.root, "vs") / "js"
        with open(folder / "exam_scores.csv", encoding="utf-8") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 3)
        with open(folder / "grades_long.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 6)
        self.assertEqual({r["type"] for r in rows}, {"multiple_choice", "free_response"})
        evaluation = exam_runs(self.root, ANSWER_MODEL, "PhysikI/aaa", run_set="vs") / "run1/grades/js" / model_slug(judges[0])
        self.assertTrue((evaluation / "evaluation.json").exists())

    def test_rubric_from_one_judge(self):
        judges, rubric_judge = list(JUDGE_STUDY_MODELS[:3]), JUDGE_STUDY_MODELS[0]
        used = []

        def grade(answers, rubric, solution, out, judge, settings, **kw):
            used.append((judge, rubric.parent.name))
            return self.fake_grade(answers, rubric, solution, out, JUDGE_STUDY_MODELS[0], settings)
        with patch("baseline_multimodal_harness.eval.grade_with_judge", side_effect=grade), \
                patch.object(judge_study, "ROOT", self.root):
            cells = judge_study.study("vs", EXAMS, judges, name="js_shared", root=self.root, rubric_from=rubric_judge)
        self.assertEqual(len(cells), 6)
        self.assertTrue(all(c["status"] == "done" and c["rubric_judge"] == rubric_judge for c in cells))
        self.assertEqual({r for _, r in used}, {model_slug(rubric_judge)})  # the third judge has no rubric of its own
        self.assertEqual({j for j, _ in used}, set(judges))
        with open(benchmark_root(self.root, "vs") / "js_shared/exam_scores.csv", encoding="utf-8") as f:
            self.assertEqual({r["rubric_judge"] for r in csv.DictReader(f)}, {rubric_judge})


if __name__ == "__main__":
    unittest.main()
