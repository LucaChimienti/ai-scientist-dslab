"""Code off: re-answer the problems a baseline batch lost to rate limits, on a copy; record a corrected score.

A problem that failed with RateLimitError was never answered by the model (every request was refused). The
baseline's batches and outputs are frozen, so this script works on copies:
  1. copies each affected exam run folder (data/benchmark_sets/...) to
     data/code_exec_harness/baseline_rate_limit_retries/<model>/<exam>/<run>/;
  2. answers the rate-limited problems there with the baseline request (answer.py with code_rounds=0 sends
     exactly the baseline per-problem request), recorded as `retry` on the problem;
  3. merges the exam's answers, copies back each judge's unchanged per-problem grades (baseline
     fill_unanswered.restore_grades) and grades the rest with the baseline's judges and settings;
  4. writes <model>/summary.json: the original batch score, the retried exams (old and new percentages), and the
     corrected benchmark score with those exams replaced (normal and strict).

  PYTHONPATH=src .venv/bin/python -u src/code_exec_harness/retry_baseline_rate_limited.py --batch <baseline batch> --dry-run
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys
import threading
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swissai import ROOT
from baseline_multimodal_harness import batch_common as common
from baseline_multimodal_harness.eval import grade_exam
from baseline_multimodal_harness.eval_helpers.evaluate_exam import JUDGES, number
from baseline_multimodal_harness.fill_unanswered import restore_grades
from baseline_multimodal_harness.models import Settings
from baseline_multimodal_harness.output_paths import model_slug
from baseline_multimodal_harness.run_benchmark import JUDGE_DEFAULTS, strict_percentage

from code_exec_harness import answer
from code_exec_harness.retry_unanswered import by_error, retry_problem

OUT = ROOT / "data" / "code_exec_harness" / "baseline_rate_limit_retries"
CODE_OFF = {"rounds": 0, "exec_timeout": 20.0, "backend": "auto"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch", type=Path, required=True, help="Baseline batch folder (contains summary.json)")
    parser.add_argument("--error", default="RateLimitError",
                        help="Retry problems that failed (or were filled with thinking off) with this error; ANY = all")
    parser.add_argument("--workers", type=int, default=1, help="Problems answered at a time")
    parser.add_argument("--judge-workers", type=int, default=2, help="Judge requests at a time per judge")
    parser.add_argument("--exam-workers", type=int, default=1, help="Exams graded at a time")
    parser.add_argument("--skip-retry", action="store_true",
                        help="Do not ask anything again: only merge and grade the copies (after a crash in grading)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    summary = json.loads((args.batch.resolve() / "summary.json").read_text(encoding="utf-8"))
    fp, model = summary["fingerprint"], summary["model"]
    grading = {k: v for k, v in JUDGE_DEFAULTS.items() if k != "workers"}
    answer_judges = list(fp["judges"])
    if fp["grading_settings"] != grading or answer_judges != list(JUDGES):
        raise SystemExit("The batch was graded with other judge settings; its scores would not be comparable")
    settings = Settings(**{k: fp["settings"][k] for k in Settings.__dataclass_fields__})
    effort_fallback = bool(fp.get("fallback_settings"))
    jobs = [(e, p, base) for e in summary["exams"] if e.get("answer_dir")
            for p, base in by_error(Path(e["answer_dir"]), e["exam_id"], None if args.error == "ANY" else args.error)]
    print(f"{model}: {len(jobs)} problems lost to {args.error} in {len({e['exam_id'] for e, _, _ in jobs})} exams "
          f"(batch score {summary['benchmark_score_percent']:.2f})")
    for e, p, _ in jobs:
        print(f"  {e['exam_id']} {p['problem_id']}")
    if args.dry_run or not jobs:
        return 0

    root = (OUT if args.error == "RateLimitError" else OUT.with_name(f"baseline_retries_{args.error}")) / model_slug(model)
    stamp = common.run_id()
    results_path = root / "summary.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {
        "model": model, "source_batch": str(args.batch.resolve()), "error": args.error,
        "batch_score_percent": summary["benchmark_score_percent"],
        "batch_score_strict_percent": summary.get("benchmark_score_strict_percent"), "exams": {}}
    copies = {}
    for exam_id in sorted({e["exam_id"] for e, _, _ in jobs}):
        source = Path(next(e for e in summary["exams"] if e["exam_id"] == exam_id)["answer_dir"])
        copies[exam_id] = root / exam_id / source.name
        if not copies[exam_id].exists():
            shutil.copytree(source, copies[exam_id])

    def retry(job) -> bool:
        entry, problem, base = job
        ok = retry_problem(entry["exam_id"], problem, copies[entry["exam_id"]] / "problems" / base.name, model=model,
                           settings=settings, code=CODE_OFF, effort_fallback=effort_fallback, stamp=stamp)
        print(f"  {entry['exam_id']} {problem['problem_id']}: {'answered' if ok else 'not answered (kept as before)'}", flush=True)
        return ok

    if not args.skip_retry:
        with ThreadPoolExecutor(max(1, args.workers)) as pool:
            outcomes = list(pool.map(retry, jobs))
        print(f"Answered {sum(outcomes)}/{len(outcomes)} with the batch's settings", flush=True)

    def save() -> None:
        by_exam = {e["exam_id"]: e for e in summary["exams"]}
        def score(key: str) -> float:
            return sum(results["exams"].get(i, {}).get(key, by_exam[i].get(key, by_exam[i]["percentage"]))
                       for i in by_exam) / len(by_exam)
        results["corrected_score_percent"] = score("percentage")
        results["corrected_score_strict_percent"] = score("percentage_strict")
        results["exams_pending"] = sorted(set(copies) - set(results["exams"]))
        root.mkdir(parents=True, exist_ok=True)
        common.save_json(results_path, results)

    lock = threading.Lock()

    def grade_one(exam_id: str) -> None:
            entry = next(e for e in summary["exams"] if e["exam_id"] == exam_id)
            copy = copies[exam_id]
            folder = ROOT / "data/items" / exam_id
            solution = ROOT / "data/prepared_solutions" / exam_id / "answers.json"
            references = json.loads(solution.read_text(encoding="utf-8"))["answers"]
            result = answer.answer_exam(folder, references, copy, model=model, settings=settings, workers=1,
                                        effort_fallback=effort_fallback, code_rounds=0, retry_failed=False)
            evaluation = copy / "grades" / "evaluation.json"
            # Set aside by this script: a marker, or (runs before the marker existed) a grades.before_fill_ folder
            # from 2026-12-10 on. The copies also carry the baseline's own grades.before_fill_<2026-11> folders.
            regraded = (copy / ".retry_grades_set_aside").exists() or any(
                d.name >= "grades.before_fill_20261210" for d in copy.glob("grades.before_fill_*"))
            if regraded and evaluation.exists() and evaluation.stat().st_mtime >= result.stat().st_mtime \
                    and exam_id in results["exams"]:
                print(f"  {exam_id}: already graded", flush=True)
                return
            if not regraded:  # first time: set the copied grades aside, keep the unchanged ones
                kept, total = restore_grades(copy, exam_id, fp["grading_settings"], stamp)
                (copy / ".retry_grades_set_aside").write_text(stamp)
                print(f"  {exam_id}: kept {kept}/{total} judge problem grades; grading the rest", flush=True)
            report = None
            for wait in (60, 120, 300, 600, 900, None):  # grade_exam reuses the per-problem grades already saved
                try:
                    report = grade_exam(result, solution, copy / "grades", judges=tuple(answer_judges),
                                        **{**JUDGE_DEFAULTS, "workers": args.judge_workers})
                    break
                except Exception as exc:  # judge rate limits outlasting the grader's own waits
                    print(f"  {exam_id}: grading failed ({type(exc).__name__}); "
                          + (f"retrying in {wait} s" if wait else "left for a later run"), flush=True)
                    if wait:
                        time.sleep(wait)
            if report is None:
                return
            provenance = json.loads(result.with_name("provenance.json").read_text(encoding="utf-8"))
            maximum = number(report["total_max_points"])
            with lock:
                results["exams"][exam_id] = {
                    "copy": str(copy), "retried_utc": stamp, "unanswered_question_ids": provenance["unanswered_question_ids"],
                    "percentage_before": entry["percentage"], "percentage": report["percentage"],
                    "percentage_strict_before": entry.get("percentage_strict", entry["percentage"]),
                    "percentage_strict": strict_percentage(report, provenance["fallback_question_ids"], maximum)}
                save()
            print(f"  {exam_id}: {entry['percentage']:.2f}% -> {report['percentage']:.2f}%", flush=True)

    with ThreadPoolExecutor(max(1, args.exam_workers)) as pool:
        list(pool.map(grade_one, sorted(copies)))
    save()
    if results["exams_pending"]:
        print(f"Not graded yet: {results['exams_pending']}; run again with --skip-retry", flush=True)
    print(f"{model}: {results['batch_score_percent']:.2f}% -> corrected {results['corrected_score_percent']:.2f}% "
          f"(strict {results['corrected_score_strict_percent']:.2f}%); {results_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
