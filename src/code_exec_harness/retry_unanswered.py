"""Re-answer the unanswered problems of a finished code_exec_harness batch with the current harness, then regrade.

A problem is unanswered when no attempt in its folder completed (all format attempts failed). This script:
  1. asks each unanswered problem again with the batch's own model, settings and code-exec settings, but with
     the current harness version (e.g. v4's JSON repair turn for a v3 batch). Completed problems are untouched;
  2. records the retry on the problem (`problem.json`, `retry`) and in the batch summary (`retries`). A retry is
     not a fallback: same model, settings and effort. If the retry itself falls back to low effort, the harness
     marks it as a fallback as usual, and the strict score counts it as 0;
  3. reopens the exams that got new answers (as baseline fill_unanswered.py does): grades/ moves to
     grades.before_fill_<utc>/, and each judge's per-problem grade whose request is unchanged is copied back,
     so only the new problems are graded again;
  4. sets the fingerprint's code_exec to the current version (the old one is kept in `retries`) and resumes the
     batch, which grades the reopened exams and leaves the others as they are.

Run it only on a batch whose run has stopped. --no-resume stops after step 3; then resume with run.py.
It also moves a stopped, unfinished batch to the current version (--force, since its summary still says
running): problems left half-done by the stop are not retries; the resume answers them with the current
version, along with the exams not started yet.

  PYTHONPATH=src .venv/bin/python -u src/code_exec_harness/retry_unanswered.py --batch <batch folder> --dry-run
  PYTHONPATH=src .venv/bin/python -u src/code_exec_harness/retry_unanswered.py --batch <batch folder> --workers 2
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swissai import ROOT
from baseline_multimodal_harness import batch_common as common
from baseline_multimodal_harness.fill_unanswered import REOPENED_FIELDS, restore_grades
from baseline_multimodal_harness.models import Settings

from code_exec_harness import answer, run


def failed(base: Path) -> bool:
    try:
        return json.loads((base / "problem.json").read_text(encoding="utf-8")).get("status") == "failed"
    except (OSError, ValueError):
        return False  # never finished (batch stopped mid-problem): the resume answers it, not a retry


def unanswered(run_dir: Path, exam_id: str) -> list[tuple[dict, Path]]:
    """(problem, folder) of every problem in run_dir that failed: no completed, valid attempt."""
    references = json.loads((ROOT / "data/prepared_solutions" / exam_id / "answers.json").read_text(encoding="utf-8"))["answers"]
    page_map, names = answer.exam_problems(ROOT / "data/items" / exam_id, references, "pages")
    return [(p, run_dir / "problems" / n) for p, n in zip(page_map["problems"], names)
            if failed(run_dir / "problems" / n)
            and not answer.completed_attempt(run_dir / "problems" / n, answer.problem_validator(p))]


def by_error(run_dir: Path, exam_id: str, error: str | None) -> list[tuple[dict, Path]]:
    """Problems that failed with `error` (e.g. RateLimitError: never answered by the model), including those
    filled afterwards with thinking off: they get a normal retry, and the fill is replaced if it succeeds.
    error=None: every failed or filled problem, whatever the error."""
    references = json.loads((ROOT / "data/prepared_solutions" / exam_id / "answers.json").read_text(encoding="utf-8"))["answers"]
    page_map, names = answer.exam_problems(ROOT / "data/items" / exam_id, references, "pages")
    out = []
    for p, n in zip(page_map["problems"], names):
        try:
            record = json.loads((run_dir / "problems" / n / "problem.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        filled = record.get("status") == "completed" and (record.get("fallback") or {}).get("to") == "thinking off"
        if (record.get("status") == "failed" and error in (None, record.get("error_type"))) or (
                filled and error in (None, record["fallback"].get("error_type"))):
            out.append((p, run_dir / "problems" / n))
    return out


def retry_problem(exam_id: str, problem: dict, base: Path, *, model: str, settings: Settings, code: dict,
                  effort_fallback: bool, stamp: str, thinking_off: bool = False) -> bool:
    try:
        before = json.loads((base / "problem.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        before = {}
    if thinking_off:  # as baseline fill_unanswered.py --thinking-off: same batch settings, thinking off, no effort fallback
        settings, effort_fallback = replace(settings, thinking="off"), False
    # A filled problem (thinking off) is retried with the batch's settings: set its answer aside, so the
    # harness does not reuse it; put it back if the retry fails.
    hidden = [a for a in base.glob("*/answers.json")] if before.get("fallback") and before.get("status") == "completed" else []
    for a in hidden:
        a.rename(a.with_name("answers.superseded.json"))
    record = answer.answer_problem(ROOT / "data/items" / exam_id, problem, base, model=model, settings=settings,
                                   mode="pages", effort_fallback=effort_fallback, code_rounds=code["rounds"],
                                   exec_timeout=code["exec_timeout"], backend=code["backend"])
    if hidden and record["status"] != "completed":
        for a in hidden:
            a.with_name("answers.superseded.json").rename(a)
        before.setdefault("retries_failed", []).append({"utc": stamp, "attempts": record.get("attempts", [])})
        answer.write_json(base / "problem.json", before)
        return False
    record = {k: v for k, v in record.items() if k != "answers"}
    record["attempts"] = [*before.get("attempts", []), *record.get("attempts", [])]
    before_info = {k: before.get(k) for k in ("status", "error_type", "effort", "attempt_count")}
    if thinking_off:
        if record["status"] == "completed":  # a fallback, like the baseline's fills: the strict score counts it as 0
            record["fallback"] = {"from_effort": before.get("effort"), "error_type": before.get("error_type"),
                                  "attempt": (before.get("attempts") or [None])[-1], "to": "thinking off",
                                  "reason": "unanswered with thinking on; retry_unanswered.py --thinking-off "
                                            "(as baseline fill_unanswered.py --thinking-off)"}
    else:
        record["retry"] = {"utc": stamp, "harness_version": answer.code_exec_record(1, 1)["harness_version"],
                           "before": before_info, "reason": "unanswered; retry_unanswered.py"}
        if hidden:
            record["retry"]["replaced_fill"] = before.get("fallback")
    answer.write_json(base / "problem.json", record)
    return record["status"] == "completed"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch", type=Path, required=True, help="Batch folder (contains summary.json)")
    parser.add_argument("--workers", type=int, default=2, help="Problems answered at a time")
    parser.add_argument("--exam-workers", type=int, default=2, help="Exams graded at a time when resuming")
    parser.add_argument("--dry-run", action="store_true", help="List the unanswered problems only")
    parser.add_argument("--no-resume", action="store_true", help="Answer and reopen only; resume with run.py later")
    parser.add_argument("--force", action="store_true", help="Run although the summary says the batch is running")
    parser.add_argument("--only-empty-exams", action="store_true",
                        help="Retry only exams in which every problem failed (no answers at all)")
    parser.add_argument("--only-error", metavar="ERROR",
                        help="Retry only problems that failed with this error, e.g. RateLimitError (never answered); "
                             "a thinking-off fill of such a problem is replaced if the retry succeeds")
    parser.add_argument("--thinking-off", action="store_true",
                        help="Fill with thinking off, recorded as a fallback (as baseline fill_unanswered.py --thinking-off)")
    parser.add_argument("--grade-only", action="store_true",
                        help="Retry nothing: only resume, which grades exams whose grading failed (e.g. judge rate limits)")
    args = parser.parse_args()

    batch = args.batch.resolve()
    summary_path = batch / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    fingerprint = summary["fingerprint"]
    model, old_code = summary["model"], fingerprint["code_exec"]
    if not old_code.get("enabled"):
        parser.error("this batch ran with code off; use the baseline's fill_unanswered.py approach instead")
    settings = Settings(**{k: fingerprint["settings"][k] for k in Settings.__dataclass_fields__})
    effort_fallback = fingerprint.get("fallback_settings") is not None
    new_code = answer.code_exec_record(old_code["rounds"], old_code["exec_timeout"], old_code["backend"])

    jobs = [(entry, problem, base) for entry in summary["exams"] if entry.get("answer_dir")
            for problem, base in unanswered(Path(entry["answer_dir"]), entry["exam_id"])]
    if args.only_error:
        jobs = [(entry, problem, base) for entry in summary["exams"] if entry.get("answer_dir")
                for problem, base in by_error(Path(entry["answer_dir"]), entry["exam_id"], args.only_error)]
    if args.grade_only:
        jobs = []
    if args.only_empty_exams:  # exams where every problem failed (no answers at all)
        empty = {e["exam_id"] for e in summary["exams"] if e.get("answer_dir") and not e.get("answers_path")
                 and len(unanswered(Path(e["answer_dir"]), e["exam_id"])) == len(list(Path(e["answer_dir"]).glob("problems/*")))}
        jobs = [j for j in jobs if j[0]["exam_id"] in empty]
    unfinished = [e["exam_id"] for e in summary["exams"] if e["status"] not in {"completed", "failed"}]
    print(f"{model}: {len(jobs)} unanswered problems in {len({e['exam_id'] for e, _, _ in jobs})} exams "
          f"(harness v{old_code.get('harness_version', 1)} -> v{new_code['harness_version']}); "
          f"batch status {summary['status']}, {len(unfinished)} exams not finished")
    for entry, problem, _ in jobs:
        print(f"  {entry['exam_id']} {problem['problem_id']}")
    if args.dry_run:
        return 0
    if summary["status"] == "running" and not args.force:
        parser.error("the summary says this batch is still running; stop it first (or --force if it was killed)")

    stamp = common.run_id()

    def retry(job) -> bool:
        entry, problem, base = job
        ok = retry_problem(entry["exam_id"], problem, base, model=model, settings=settings, code=new_code,
                           effort_fallback=effort_fallback, stamp=stamp, thinking_off=args.thinking_off)
        print(f"  {entry['exam_id']} {problem['problem_id']}: {'answered' if ok else 'still unanswered'}", flush=True)
        return ok

    with ThreadPoolExecutor(max(1, args.workers)) as pool:
        results = list(pool.map(retry, jobs))
    answered = {e["exam_id"] for (e, _, _), ok in zip(jobs, results) if ok}

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    reopened, kept_total = [], [0, 0]
    for entry in summary["exams"]:
        if entry["exam_id"] not in answered:
            continue
        kept, total = restore_grades(Path(entry["answer_dir"]), entry["exam_id"], fingerprint["grading_settings"], stamp)
        kept_total[0] += kept; kept_total[1] += total
        for key in REOPENED_FIELDS:
            entry.pop(key, None)
        entry["status"] = "pending"
        reopened.append(entry["exam_id"])
    summary["status"] = "failed"
    summary["fingerprint"]["code_exec"] = new_code
    old_policy = summary["fingerprint"].get("recovery_policy")
    summary["fingerprint"]["recovery_policy"] = answer.POLICY
    summary.setdefault("fills" if args.thinking_off else "retries", []).append({
        "utc": stamp, "method": "thinking_off" if args.thinking_off else "retry_unanswered", "code_exec_before": old_code,
        "recovery_policy_before": old_policy, "only_error": args.only_error,
        "harness_version": new_code["harness_version"], "problems_retried": len(results),
        "problems_answered": sum(results), "problems_still_unanswered": len(results) - sum(results),
        "retried_problems": [f"{e['exam_id']}:{p['problem_id']}" for e, p, _ in jobs],
        "exams_reopened": reopened, "judge_problem_grades_kept": kept_total[0],
        "judge_problem_grades_total": kept_total[1]})
    common.save_json(summary_path, summary)
    print(f"Answered {sum(results)}/{len(results)} problems; reopened {len(reopened)} exams; kept "
          f"{kept_total[0]}/{kept_total[1]} judge problem grades.", flush=True)
    if args.no_resume:
        print(f"Resume with run.py and the batch's flags plus --resume {batch}")
        return 0

    manifest = batch / "manifest.txt"
    manifest.write_text("\n".join(fingerprint["manifest_ids"]) + "\n", encoding="utf-8")
    judge_set = next(name for name, models in run.JUDGE_SETS.items() if set(models) == set(fingerprint["judges"]))
    result = run.benchmark(manifest, model=model, settings=settings, code_rounds=old_code["rounds"],
                           exec_timeout=old_code["exec_timeout"], backend=old_code["backend"], judge_set=judge_set,
                           resume=batch, answer_workers=args.workers, exam_workers=args.exam_workers,
                           input_mode=fingerprint["input"], effort_fallback=effort_fallback,
                           retry_failed=False)  # only the problems retried above; other failures stay as they are
    return int(result["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
