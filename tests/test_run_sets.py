"""Named run sets (--output-set) and importing finished runs into one: old paths unchanged, copies byte-identical."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from baseline_multimodal_harness import import_runs_to_set as importer
from baseline_multimodal_harness.output_paths import benchmark_root, exam_runs, model_root
from baseline_multimodal_harness.run_benchmark import update_score

MODEL = "RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017"
JUDGES2 = ["RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017", "CSCS-Inference/zai-org/GLM-5.3"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class OutputPathTests(unittest.TestCase):
    def test_default_root_unchanged(self):
        root = Path("/tmp/x")
        self.assertEqual(benchmark_root(root), root.resolve() / "data/mulidmodal_hanress_benchmark")
        self.assertEqual(exam_runs(root, MODEL, "PhysikI/abc"),
                         root.resolve() / "data/mulidmodal_hanress_benchmark" / MODEL.replace("/", "__") / "PhysikI/abc")

    def test_run_set_root(self):
        root = Path("/tmp/x")
        self.assertEqual(model_root(root, MODEL, "text", "validation_set_v1"),
                         root.resolve() / "data/benchmark_sets/validation_set_v1" / (MODEL.replace("/", "__") + "__text"))

    def test_bad_run_set_rejected(self):
        for name in ["", "..", "../x", "a/b", ".hidden"]:
            with self.assertRaises(ValueError):
                benchmark_root(Path("/tmp/x"), name)


def entry(exam: str, run_dir: Path, percentage: float) -> dict:
    answers, evaluation = run_dir / "answers.json", run_dir / "grades/evaluation.json"
    return {"exam_id": exam, "status": "completed", "answer_dir": str(run_dir.resolve()),
            "answers_path": str(answers.resolve()), "answers_sha256": sha(answers),
            "evaluation_path": str(evaluation.resolve()), "evaluation_sha256": sha(evaluation),
            "percentage": percentage, "per_judge_percentage": {JUDGES2[0]: percentage - 1, JUDGES2[1]: percentage + 1}}


class ImportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        exams = {"PhysikI/aaa": 80.0, "PhysikI/bbb": 60.0, "PhysikII/ccc": 10.0}
        rows = []
        for exam, pct in exams.items():
            run = exam_runs(self.root, MODEL, exam) / "20261108T000000_000000Z"
            (run / "grades").mkdir(parents=True)
            (run / "answers.json").write_text(json.dumps({"answers": [exam]}), encoding="utf-8")
            (run / "grades/evaluation.json").write_text(json.dumps({"percentage": pct}), encoding="utf-8")
            row = entry(exam, run, pct)
            (run / "exam_result.json").write_text(json.dumps({**row, "model": MODEL}), encoding="utf-8")
            rows.append(row)
        self.source = model_root(self.root, MODEL) / "batches/20261108T142511_834786Z/summary.json"
        self.source.parent.mkdir(parents=True)
        fingerprint = {"mode": "scored_multimodal_batch_v5_two_judges", "manifest_ids": list(exams),
                       "judges": {j: {} for j in JUDGES2}, "exams": [{"exam_id": e} for e in exams]}
        self.source.write_text(json.dumps({"batch_id": "20261108T142511_834786Z", "status": "completed",
                                           "model": MODEL, "fingerprint": fingerprint, "exams": rows}), encoding="utf-8")
        self.old_files = {p: sha(p) for p in benchmark_root(self.root).rglob("*") if p.is_file()}

    def test_two_judge_summary_scores(self):
        summary = json.loads(self.source.read_text(encoding="utf-8"))
        update_score(summary)
        self.assertAlmostEqual(summary["benchmark_score_percent"], 50.0)
        self.assertEqual(set(summary["per_judge_benchmark_score_percent"]), set(JUDGES2))

    def test_import_subset(self):
        ids = ["PhysikII/ccc", "PhysikI/aaa"]
        result = importer.import_batch(self.source, ids, "validation_set_v1", root=self.root)
        self.assertEqual([e["exam_id"] for e in result["exams"]], ids)
        self.assertEqual(result["fingerprint"]["manifest_ids"], ids)
        self.assertAlmostEqual(result["benchmark_score_percent"], 45.0)
        self.assertEqual(result["imported_from"]["batch_id"], "20261108T142511_834786Z")
        target = benchmark_root(self.root, "validation_set_v1")
        for e in result["exams"]:
            self.assertTrue(Path(e["answer_dir"]).is_relative_to(target))
            self.assertEqual(sha(Path(e["answers_path"])), e["answers_sha256"])
            record = json.loads((Path(e["answer_dir"]) / "exam_result.json").read_text(encoding="utf-8"))
            self.assertEqual(record["answer_dir"], e["answer_dir"])
        summary = model_root(self.root, MODEL, run_set="validation_set_v1") / "batches/imported_20261108T142511_834786Z/summary.json"
        self.assertTrue(summary.exists())
        self.assertFalse((target / MODEL.replace("/", "__") / "PhysikI/bbb").exists())
        self.assertEqual({p: sha(p) for p in benchmark_root(self.root).rglob("*") if p.is_file()}, self.old_files)
        with self.assertRaises(ValueError):  # a second import does not overwrite
            importer.import_batch(self.source, ids, "validation_set_v1", root=self.root)

    def test_incomplete_exam_refused(self):
        with self.assertRaises(ValueError):
            importer.import_batch(self.source, ["PhysikI/aaa", "PhysikI/zzz"], "validation_set_v1", root=self.root)
        self.assertFalse(benchmark_root(self.root, "validation_set_v1").exists())

    def test_dry_run_writes_nothing(self):
        importer.import_batch(self.source, ["PhysikI/aaa"], "validation_set_v1", root=self.root, dry_run=True)
        self.assertFalse(benchmark_root(self.root, "validation_set_v1").exists())


if __name__ == "__main__":
    unittest.main()
