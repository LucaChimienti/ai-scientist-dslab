"""Judge study: every judge grades every answer set of a run set with the rubric it derived itself.

Usage:
  python -u src/baseline_multimodal_harness/judge_study.py --set validation_set_v1 \
      --benchmark-file data/prepared_solutions/validation_set_v1.txt [--judges ...] [--exams ...] [--dry-run]

--rubric-from JUDGE: every judge grades with that judge's rubric (e.g. when some judges cannot derive
one); give it its own --study name. Tables then carry rubric_judge.

Answer sets: the exams of --benchmark-file in every batch summary of the set (batches/*/summary.json,
e.g. the imported v1 runs); the newest batch per answer model wins. Each (judge, answer set) is graded
per problem by eval.grade_with_judge into <run>/grades/<study>/<judge>/, with the judge settings of
evaluate_exam.judge_settings. Graded problems are reused on a rerun, so the same command resumes. A
failure (missing rubric, time limit, invalid output) is recorded and the study goes on.
Each judge works in its own thread (judges sit on different endpoints); --exam-workers answer sets per
judge and --workers problems per answer set run at once.

Writes data/benchmark_sets/<set>/<study>/:
  status.json       one row per judge x answer set: done / failed (error) / missing_rubric
  exam_scores.csv   answer_model, exam_id, judge, awarded, max, percentage, human_review
  grades_long.csv   one row per graded question: answer_model, exam_id, question_id, type, judge,
                    awarded, max, human_review (exam level)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swissai import ROOT
from baseline_multimodal_harness import batch_common as common
from baseline_multimodal_harness import rubrics
from baseline_multimodal_harness.baseline_png_harness import validate_answers
from baseline_multimodal_harness.eval_helpers.evaluate_exam import judge_settings
from baseline_multimodal_harness.models import JUDGE_STUDY_MODELS
from baseline_multimodal_harness.output_paths import benchmark_root, model_slug

DEFAULT_STUDY = "judge_study_v1"


def answer_sets(root: Path, run_set: str, ids: list[str]) -> list[dict]:
    """(answer model, exam, answers.json) for the manifest exams, newest completed batch per model."""
    latest: dict[str, dict] = {}
    for path in sorted(benchmark_root(root, run_set).glob("*/batches/*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        model = summary["model"]
        for entry in summary["exams"]:
            if entry["exam_id"] in ids and entry["status"] == "completed":
                latest.setdefault(model, {})[entry["exam_id"]] = entry  # later batches (sorted) overwrite
    rows = []
    for model in sorted(latest):
        for value in ids:
            if value in latest[model]:
                entry = latest[model][value]
                rows.append({"answer_model": model, "exam_id": value, "answers_path": Path(entry["answers_path"]),
                             "run_dir": Path(entry["answer_dir"])})
    return rows


def grade_cell(row: dict, judge: str, study: str, root: Path, *, workers: int, dry_run: bool,
               rubric_from: str | None = None) -> dict:
    from baseline_multimodal_harness.eval import grade_with_judge
    solution = common.prepared_path(root, row["exam_id"])
    rubric_judge = rubric_from or judge  # default: each judge grades with the rubric it derived itself
    rubric = rubrics.rubric_path(solution, rubric_judge)
    cell = {"answer_model": row["answer_model"], "exam_id": row["exam_id"], "judge": judge, "rubric_judge": rubric_judge}
    if not rubric.exists() or (rubric.parent / "human_review.json").exists():
        return {**cell, "status": "missing_rubric"}
    out = row["run_dir"] / "grades" / study / model_slug(judge)
    try:
        settings = judge_settings(judge)
        if dry_run:  # inputs only: rubric current, answers valid, request options accepted
            rubrics.load_rubric(rubric, solution, exam_id=row["exam_id"])
            validate_answers(json.loads(row["answers_path"].read_text(encoding="utf-8")), exam_id=row["exam_id"])
            settings.request_options(judge)
            return {**cell, "status": "dry_run"}
        report = grade_with_judge(row["answers_path"], rubric, solution, out, judge, settings,
                                  split=True, workers=workers)
    except Exception as exc:  # recorded, never fatal: one judge's failure must not stop the others
        return {**cell, "status": "failed", "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    return {**cell, "status": "done", "evaluation_path": str((out / "evaluation.json").resolve()),
            "percentage": report["percentage"]}


def write_tables(cells: list[dict], root: Path, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    common.save_json(folder / "status.json", {"utc": datetime.now(timezone.utc).isoformat(), "cells": cells})
    with open(folder / "exam_scores.csv", "w", newline="", encoding="utf-8") as scores, \
            open(folder / "grades_long.csv", "w", newline="", encoding="utf-8") as grades:
        exam_writer, grade_writer = csv.writer(scores), csv.writer(grades)
        exam_writer.writerow(["answer_model", "exam_id", "judge", "rubric_judge", "awarded", "max", "percentage", "human_review"])
        grade_writer.writerow(["answer_model", "exam_id", "question_id", "type", "judge", "rubric_judge", "awarded", "max",
                               "human_review"])
        for cell in cells:
            if cell["status"] != "done":
                continue
            report = json.loads(Path(cell["evaluation_path"]).read_text(encoding="utf-8"))
            flag = int(bool(report.get("human_review_recommended")))
            exam_writer.writerow([cell["answer_model"], cell["exam_id"], cell["judge"], cell["rubric_judge"], report["total_awarded_points"],
                                  report["total_max_points"], report["percentage"], flag])
            reference = json.loads(common.prepared_path(root, cell["exam_id"]).read_text(encoding="utf-8"))
            types = {a["question_id"]: a["type"] for a in reference["answers"]}
            for grade in report["grades"]:
                grade_writer.writerow([cell["answer_model"], cell["exam_id"], grade["rubric_item"],
                                       types.get(grade["rubric_item"], ""), cell["judge"], cell["rubric_judge"], grade["awarded_points"],
                                       grade["max_points"], flag])


def study(run_set: str, ids: list[str], judges: list[str], *, name: str = DEFAULT_STUDY, root: Path = ROOT,
          workers: int = 4, exam_workers: int = 2, dry_run: bool = False, rubric_from: str | None = None) -> list[dict]:
    rows = answer_sets(root, run_set, ids)
    if not rows:
        raise ValueError(f"No completed answer sets for these exams in run set {run_set}")
    print(f"{len(rows)} answer sets x {len(judges)} judges = {len(rows) * len(judges)} cells", flush=True)
    cells, lock = [], threading.Lock()

    def run_judge(judge: str) -> None:
        def one(row):
            cell = grade_cell(row, judge, name, root, workers=workers, dry_run=dry_run, rubric_from=rubric_from)
            with lock:
                cells.append(cell)
                if cell["status"] not in {"done", "dry_run"}:
                    print(f"  {judge} | {row['answer_model']} | {row['exam_id']}: {cell['status']} "
                          f"{cell.get('error', '')}", flush=True)
        with ThreadPoolExecutor(max(1, exam_workers)) as pool:
            list(pool.map(one, rows))

    with ThreadPoolExecutor(len(judges)) as pool:
        list(pool.map(run_judge, judges))
    order = {j: i for i, j in enumerate(judges)}
    cells.sort(key=lambda c: (order[c["judge"]], c["answer_model"], c["exam_id"]))
    if not dry_run:
        write_tables(cells, root, benchmark_root(root, run_set) / name)
    return cells


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", required=True, help="Run set, e.g. validation_set_v1")
    p.add_argument("--benchmark-file", type=Path, required=True)
    p.add_argument("--exams", nargs="+", metavar="COURSE/EXAM", help="Subset of the benchmark file (e.g. a pilot)")
    p.add_argument("--judges", nargs="+", default=list(JUDGE_STUDY_MODELS), choices=list(JUDGE_STUDY_MODELS))
    p.add_argument("--study", default=DEFAULT_STUDY, help="Output folder name under grades/ and the set root")
    p.add_argument("--rubric-from", choices=list(JUDGE_STUDY_MODELS),
                   help="Every judge grades with this judge's rubric instead of its own (use a separate --study)")
    p.add_argument("--workers", type=int, default=4, help="Problems graded in parallel per answer set")
    p.add_argument("--exam-workers", type=int, default=2, help="Answer sets graded in parallel per judge")
    p.add_argument("--dry-run", action="store_true", help="Validate inputs only; no API calls or writes")
    args = p.parse_args()
    ids = common.read_manifest(args.benchmark_file)
    if args.exams:
        unknown = set(args.exams) - set(ids)
        if unknown:
            p.error(f"Not in the benchmark file: {sorted(unknown)}")
        ids = [i for i in ids if i in args.exams]
    cells = study(args.set, ids, args.judges, name=args.study, workers=args.workers,
                  exam_workers=args.exam_workers, dry_run=args.dry_run, rubric_from=args.rubric_from)
    counts = {}
    for cell in cells:
        counts[cell["status"]] = counts.get(cell["status"], 0) + 1
    print(f"Cells: {counts}")
    if not args.dry_run:
        print(f"Tables: {benchmark_root(ROOT, args.set) / args.study}")
    return 0 if all(c["status"] in {"done", "dry_run"} for c in cells) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        raise SystemExit("Judge study stopped; rerun the same command to resume.")
