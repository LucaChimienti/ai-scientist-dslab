"""Fill the unanswered problems of a per-problem batch with a fallback answer, then resume it.

A problem is unanswered when no attempt in its folder completed. Two fallbacks, both recorded on the
problem (`problem.json`, `fallback`) exactly like the low-effort fallback, so the main score counts
them and the strict score (`benchmark_score_strict_percent`) sets them to 0:

  --thinking-off        ask the problem again with the batch's settings but thinking off. For models
                        without effort levels that think past the CSCS ~300 s stream cut-off (Gemma 4
                        31B on dataset v2, 2026-11-25: 102 of 303 problems). The harness's own fallback
                        does not see that cut-off: it treats a dropped stream as a time limit only after
                        max_seconds / 2 (450 s), so those attempts counted as format failures.
  --borrow-from BATCH   copy the answer another model's batch gave to the same problem (no API calls).
                        Used for Apertus 1.5 70B thinking, filled from Apertus 1.5 70B (no thinking).

Exams with a filled problem are reopened in the batch summary (answers and grade cleared, the answer
folder kept), so `run_benchmark.py --resume BATCH` with the batch's own flags merges the answers and
grades them. Their grades/ folder moves to grades.before_fill_<utc>/ and each judge's per-problem grade
whose request is unchanged is copied back, so only problems with new answers are graded again. Exams
filled by an earlier call whose grade has not completed since are reopened the same way (a rerun is safe).
The summary records each fill under `fills`.

  python src/baseline_multimodal_harness/fill_unanswered.py --batch <model>/batches/<id> --thinking-off
  python src/baseline_multimodal_harness/fill_unanswered.py --batch <thinking>/batches/<id> --borrow-from <base>/batches/<id>
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swissai import ROOT
from baseline_multimodal_harness import batch_common as common
from baseline_multimodal_harness import per_problem, rubrics
from baseline_multimodal_harness.eval import exam_label
from baseline_multimodal_harness.eval_helpers.evaluate_exam import JUDGES, build_request, judge_settings, problem_groups
from baseline_multimodal_harness.models import Settings
from baseline_multimodal_harness.output_paths import model_slug

REOPENED_FIELDS = ("answers_path", "answers_sha256", "evaluation_path", "evaluation_sha256", "awarded_points",
                   "percentage", "provisional", "per_judge_percentage", "judge_disagreement_flag", "mc_exact_match",
                   "percentage_mc_exact", "percentage_strict", "exam_percentage_difference", "error_type")


def unanswered(run_dir: Path, exam_id: str) -> list[tuple[dict, Path]]:
    """(problem, folder) of every problem in run_dir without a completed, valid attempt."""
    references = json.loads((ROOT / "data/prepared_solutions" / exam_id / "answers.json").read_text(encoding="utf-8"))["answers"]
    page_map, names = per_problem.exam_problems(ROOT / "data/items" / exam_id, references, "pages")
    return [(p, run_dir / "problems" / n) for p, n in zip(page_map["problems"], names)
            if not per_problem.completed_attempt(run_dir / "problems" / n, per_problem.problem_validator(p))]


def previous_failure(base: Path) -> dict:
    try:
        record = json.loads((base / "problem.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {"from_effort": record.get("effort"), "error_type": record.get("error_type"),
            "attempt": (record.get("attempts") or [None])[-1]}


def fill_thinking_off(exam_id: str, problem: dict, base: Path, model: str, settings: Settings) -> bool:
    failure = previous_failure(base)
    off = replace(settings, thinking="off")
    record = per_problem.answer_problem(ROOT / "data/items" / exam_id, problem, base, model=model, settings=off,
                                        mode="pages", effort_fallback=False)
    if record["status"] != "completed":
        return False
    record = {k: v for k, v in record.items() if k != "answers"}
    record["fallback"] = {**failure, "to": "thinking off",
                          "reason": "unanswered with thinking on (CSCS ~300 s stream cut-off); fill_unanswered.py"}
    per_problem.write_json(base / "problem.json", record)
    return True


def fill_borrowed(problem: dict, base: Path, source_run: Path, source_model: str) -> bool:
    source_base = source_run / "problems" / base.name
    source = per_problem.completed_attempt(source_base, per_problem.problem_validator(problem))
    if not source:
        return False
    failure = previous_failure(base)
    target = base / f"{common.run_id()}_borrowed"
    shutil.copytree(source.parent, target)
    try:
        source_record = json.loads((source_base / "problem.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        source_record = {}
    old = json.loads((base / "problem.json").read_text(encoding="utf-8")) if (base / "problem.json").exists() else {}
    per_problem.write_json(base / "problem.json", {
        "status": "completed", "effort": f"borrowed from {source_model}",
        "fallback": {**failure, "to": f"answer of {source_model}", "source": str(source.parent.resolve()),
                     "reason": "unanswered by this model; fill_unanswered.py --borrow-from"},
        "attempt_count": len(old.get("attempts", [])) + 1, "attempts": [*old.get("attempts", []), str(target)],
        "answer_seconds": source_record.get("answer_seconds"), "total_seconds": old.get("total_seconds")})
    return True


def filled_problems(run_dir: Path) -> bool:
    """Whether any problem of the run was answered by this script."""
    for record in run_dir.glob("problems/*/problem.json"):
        try:
            if "fill_unanswered" in str((json.loads(record.read_text(encoding="utf-8")).get("fallback") or {}).get("reason")):
                return True
        except (OSError, ValueError):
            continue
    return False


def merged_answers(run_dir: Path, exam_id: str) -> dict:
    """The answers.json that per_problem.answer_exam will merge from the completed problems (page-map order)."""
    references = json.loads((ROOT / "data/prepared_solutions" / exam_id / "answers.json").read_text(encoding="utf-8"))["answers"]
    page_map, names = per_problem.exam_problems(ROOT / "data/items" / exam_id, references, "pages")
    answers = []
    for problem, name in zip(page_map["problems"], names):
        done = per_problem.completed_attempt(run_dir / "problems" / name, per_problem.problem_validator(problem))
        if done:
            answers.extend(json.loads(done.read_text(encoding="utf-8"))["answers"])
    return {"answers": answers}


def restore_grades(run_dir: Path, exam_id: str, grading: dict, stamp: str) -> tuple[int, int]:
    """Move grades/ aside and copy back each judge's per-problem grade whose request is unchanged.

    A judge's grading folder is tied to the hash of the whole answers.json (eval.grade_with_judge), so it
    cannot be resumed once answers change; its per-problem grades are reused only when the request that
    the new answers produce is identical (eval.grade_request), so problems with new answers are graded."""
    old = run_dir / "grades"
    if not old.exists():
        return 0, 0
    moved = run_dir / f"grades.before_fill_{stamp}"
    old.rename(moved)
    solution = ROOT / "data/prepared_solutions" / exam_id / "answers.json"
    candidate = json.dumps(merged_answers(run_dir, exam_id), ensure_ascii=False).encode("utf-8")
    kept = total = 0
    for judge in JUDGES:
        rubric_file = rubrics.rubric_path(solution, judge)
        references = rubrics.load_rubric(rubric_file, solution, exam_id=exam_id)["answers"]
        settings = judge_settings(judge, glm_reasoning_effort=grading["glm_reasoning_effort"],
                                  deepseek_reasoning_effort=grading["deepseek_reasoning_effort"],
                                  gpt_oss_reasoning_effort=grading["gpt_oss_reasoning_effort"],
                                  max_tokens=grading["max_tokens"], timeout=grading["timeout"],
                                  max_seconds=grading["max_seconds"])
        args = (exam_label(solution), rubric_file.read_bytes(), candidate, judge, settings)
        for pid, ids in problem_groups(references):
            total += 1
            source = moved / model_slug(judge) / "problems" / pid
            if not (source / "grades.json").exists():
                continue
            if json.loads((source / "request.json").read_text(encoding="utf-8")) == build_request(*args, only=ids):
                shutil.copytree(source, run_dir / "grades" / model_slug(judge) / "problems" / pid)
                kept += 1
    return kept, total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch", type=Path, required=True, help="Batch folder (contains summary.json)")
    how = parser.add_mutually_exclusive_group(required=True)
    how.add_argument("--thinking-off", action="store_true")
    how.add_argument("--borrow-from", type=Path, metavar="BATCH")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true", help="List the unanswered problems only")
    args = parser.parse_args()

    summary_path = args.batch.resolve() / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    model, record = summary["model"], summary["fingerprint"]["settings"]
    settings = Settings(**{k: record[k] for k in Settings.__dataclass_fields__})
    if args.borrow_from:
        source = json.loads((args.borrow_from.resolve() / "summary.json").read_text(encoding="utf-8"))
        source_runs = {e["exam_id"]: Path(e["answer_dir"]) for e in source["exams"] if e.get("answer_dir")}

    jobs = [(entry, problem, base) for entry in summary["exams"] if entry.get("answer_dir")
            for problem, base in unanswered(Path(entry["answer_dir"]), entry["exam_id"])]
    print(f"{model}: {len(jobs)} unanswered problems in {len({e['exam_id'] for e, _, _ in jobs})} exams")
    if args.dry_run:
        for entry, problem, _ in jobs:
            print(f"  {entry['exam_id']} {problem['problem_id']}")
        return 0

    def fill(job) -> bool:
        entry, problem, base = job
        if args.thinking_off:
            ok = fill_thinking_off(entry["exam_id"], problem, base, model, settings)
        else:
            run = source_runs.get(entry["exam_id"])
            ok = bool(run) and fill_borrowed(problem, base, run, source["model"])
        print(f"  {entry['exam_id']} {problem['problem_id']}: {'filled' if ok else 'still unanswered'}", flush=True)
        return ok

    with ThreadPoolExecutor(max(1, args.workers)) as pool:
        results = list(pool.map(fill, jobs))
    filled = {e["exam_id"] for (e, _, _), ok in zip(jobs, results) if ok}
    summary = json.loads(summary_path.read_text(encoding="utf-8"))  # re-read: nothing else may run on it meanwhile
    # Reopen the exams filled now, and those filled earlier whose grade has not completed since.
    reopened, stamp, kept_total = [], common.run_id(), [0, 0]
    for entry in summary["exams"]:
        run = Path(entry["answer_dir"]) if entry.get("answer_dir") else None
        if not run or not (entry["exam_id"] in filled or (entry["status"] != "completed" and filled_problems(run))):
            continue
        kept, total = restore_grades(run, entry["exam_id"], summary["fingerprint"]["grading_settings"], stamp)
        kept_total[0] += kept; kept_total[1] += total
        for key in REOPENED_FIELDS:
            entry.pop(key, None)
        entry["status"] = "pending"
        reopened.append(entry["exam_id"])
    summary["status"] = "failed"
    summary.setdefault("fills", []).append({
        "utc": stamp, "method": "thinking_off" if args.thinking_off else "borrow",
        **({"source_batch": str(args.borrow_from.resolve()), "source_model": source["model"]} if args.borrow_from else {}),
        "problems_filled": sum(results), "problems_still_unanswered": len(results) - sum(results),
        "exams_reopened": reopened, "judge_problem_grades_kept": kept_total[0], "judge_problem_grades_total": kept_total[1]})
    common.save_json(summary_path, summary)
    print(f"Filled {sum(results)}/{len(results)} problems; reopened {len(reopened)} exams; kept "
          f"{kept_total[0]}/{kept_total[1]} judge problem grades. Now resume: run_benchmark.py <same flags> --resume {args.batch}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
