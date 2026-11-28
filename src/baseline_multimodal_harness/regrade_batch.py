"""Re-grade a finished batch with the current judges: a new batch that reuses the old batch's answers.

2026-11-27 (Luca): the third judge changed from gpt-oss-120b to Kimi K3.1 Pro (decisions 2026-11-22), so
the v2 batches graded with gpt-oss cannot be resumed (judge fingerprint changed). This writes a new batch
summary with the current fingerprint whose exams carry the old batch's validated answers (no answering),
then run_benchmark.py --resume <new batch> grades every exam with the current judges. A judge whose
per-problem request is unchanged (DeepSeek, GLM 5.3) reuses its saved grades (eval.grade_request), so only
the new judge is called. Each run's previous combined grade (grades/evaluation.json, exam_result.json) is
kept as *_<old batch id>.json; the old batch summary is not changed.

The old fingerprint may differ from the current one only in the judges, the exams' rubric snapshots (the
remaining judges' rubrics must be unchanged) and, for text batches, the page-image parts of the answering
policy; anything else (model, settings, prompts, inputs) refuses.

  python src/baseline_multimodal_harness/regrade_batch.py --benchmark-file data/prepared_solutions/benchmark_v2.txt \
    --batch data/mulidmodal_hanress_benchmark/<model>__text/batches/<batch_id> [generation flags of that batch]
  python -u src/baseline_multimodal_harness/run_benchmark.py --benchmark-file ... --model <model> --input text \
    --resume <printed new batch folder>
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
import shutil
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swissai import ROOT
from baseline_multimodal_harness import batch_common as common
from baseline_multimodal_harness.models import Settings, add_generation_args, settings_from_args
from baseline_multimodal_harness.output_paths import model_root
from baseline_multimodal_harness.run_benchmark import benchmark, update_score

# Summary fields written by answering; copied from the old exam entry so answers are reused, not redone.
ANSWER_FIELDS = ("answer_dir", "answers_path", "answers_sha256", "attempts", "failed_problems",
                 "unanswered_question_ids", "fallback_problems", "fallback_question_ids", "answering",
                 "answer_wall_seconds", "problem_records")
# Answering-policy fields that only concern page-image requests (per_problem.POLICY v3, 2026-11-25).
PAGES_ONLY_POLICY = {"version", "pages_input", "excluded_pages"}


def regrade_differences(old: dict, new: dict) -> list[str]:
    """The fingerprint fields that differ; raises if any difference could change the answers."""
    changed = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
    for key in changed:
        if key == "judges":
            for judge in set(old[key]) & set(new[key]):
                if old[key][judge] != new[key][judge]:
                    raise ValueError(f"Settings of a kept judge changed: {judge}")
        elif key == "exams":
            if [e["exam_id"] for e in old[key]] != [e["exam_id"] for e in new[key]]:
                raise ValueError("The exams differ from the old batch")
            for o, n in zip(old[key], new[key]):
                if {k: v for k, v in o.items() if k != "rubrics"} != {k: v for k, v in n.items() if k != "rubrics"}:
                    raise ValueError(f"Exam inputs changed: {o['exam_id']}")
                if any(o["rubrics"][j] != n["rubrics"][j] for j in set(o["rubrics"]) & set(n["rubrics"])):
                    raise ValueError(f"A kept judge's rubric changed: {o['exam_id']}")
        elif key == "recovery_policy" and new.get("input", "pages") != "pages":
            policy = {k for k in set(old[key]) | set(new[key]) if old[key].get(k) != new[key].get(k)}
            if policy - PAGES_ONLY_POLICY:
                raise ValueError(f"Answering policy changed: {sorted(policy)}")
        else:
            raise ValueError(f"Cannot re-grade: {key} changed")
    return changed


def regrade(batch: Path, manifest: Path, settings: Settings, root: Path = ROOT) -> Path:
    old = json.loads((batch / "summary.json").read_text(encoding="utf-8"))
    model, input_mode = old["model"], old["fingerprint"].get("input", "pages")
    with contextlib.redirect_stdout(io.StringIO()):  # the dry run prints the whole fingerprint
        summary = benchmark(manifest, model=model, settings=settings, root=root, dry_run=True, input_mode=input_mode,
                            answering=old["fingerprint"]["answering"])
    changed = regrade_differences(old["fingerprint"], summary["fingerprint"])
    for position, entry in enumerate(old["exams"]):
        if not entry.get("answers_path"):
            raise ValueError(f"No saved answers: {entry['exam_id']}")
        answers = Path(entry["answers_path"])
        provenance = json.loads(answers.with_name("provenance.json").read_text(encoding="utf-8"))
        if common.digest(answers) != entry["answers_sha256"] or provenance["status"] != "completed":
            raise ValueError(f"Saved answer hash/status mismatch: {entry['exam_id']}")
        summary["exams"][position].update({k: entry[k] for k in ANSWER_FIELDS if k in entry})
    for entry in old["exams"]:  # keep the old combined grade of every run beside the new one
        run = Path(entry["answers_path"]).parent
        for source in (run / "grades/evaluation.json", run / "exam_result.json"):
            backup = source.with_name(f"{source.stem}_{old['batch_id']}.json")
            if source.exists() and not backup.exists():
                shutil.copy2(source, backup)
    summary["regraded_from"] = {"batch_id": old["batch_id"], "summary_path": str((batch / "summary.json").resolve()),
                                "summary_sha256": common.digest(batch / "summary.json"),
                                "changed_fingerprint_fields": changed,
                                "previous": {k: old["fingerprint"][k] for k in changed if k != "exams"}}
    summary["status"] = "pending"
    update_score(summary)
    out = model_root(root, model, input_mode) / "batches" / summary["batch_id"]
    out.mkdir(parents=True)
    common.save_json(out / "summary.json", summary)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch", type=Path, required=True, help="Finished batch folder to re-grade")
    parser.add_argument("--benchmark-file", type=Path, required=True, help="The manifest the batch was run with")
    add_generation_args(parser)
    args = parser.parse_args()
    out = regrade(args.batch.resolve(), args.benchmark_file.resolve(), settings_from_args(args))
    print(f"New batch: {out}\nGrade it with run_benchmark.py --resume {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
