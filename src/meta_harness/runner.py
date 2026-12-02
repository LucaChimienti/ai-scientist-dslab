"""Run one harness file for one target model on a list of exams, grade, and write scores and traces.

Usage:
  python src/meta_harness/runner.py --harness src/meta_harness/seeds/baseline.py \
      --model RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506 \
      --exams data/prepared_solutions/meta_search_v1.txt --out data/meta_harness/seeds/baseline

Layout under --out/<model slug>/:
  run.json                      fingerprint (harness hash, model settings, budget, judges, exams); resume
                                refuses a different one
  scores.json                   summary (mean of the judges' exam percentages, per judge, MC exact,
                                unanswered parts, calls/tokens/model seconds per problem) and per exam
  <course>/<exam>/answers.json  merged answers; problems/<id>/ holds result.json, calls/NN.json (every
                                model call), tools/NN.json (every python run) and feedback.json (each
                                part's answer with every judge's points and explanation); grades_<hash>/
                                is eval.grade_exam's output.
Rerunning the same command resumes: finished problems and grades are reused; problems that failed only
because the endpoint kept failing are answered again. Console output: IDs and numbers only.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import statistics
import sys
import threading
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swissai import ROOT
from baseline_multimodal_harness import batch_common as common
from baseline_multimodal_harness import per_problem
from baseline_multimodal_harness.baseline_png_harness import validate_answers
from baseline_multimodal_harness.batch_common import save_json as write_json  # atomic, creates folders
from baseline_multimodal_harness.eval_helpers.evaluate_exam import judge_settings
from baseline_multimodal_harness.models import DEEPSEEK, GLM53, RUBRIC_MODELS, Settings, require_known
from baseline_multimodal_harness.output_paths import model_slug
from meta_harness import static_check
from meta_harness.interface import BUDGET, BudgetExceeded, Model, ModelCallError, Tools, accept, problem_view

JUDGES = (DEEPSEEK, GLM53)  # in the loop; Kimi joins only on the v2 test (decisions 2026-11-28)
INTERFACE_VERSION = 1
WALL_SECONDS = 2400  # per problem, including waits for the endpoint; the harness's own budget is BUDGET


def short(judge: str) -> str:
    return judge.rsplit("/", 1)[-1]


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_harness(path: Path, *, use_index: bool = True):
    problems = static_check.check_file(path, use_index=use_index)
    if problems:
        raise ValueError("Harness rejected by the static check: " + "; ".join(problems))
    name = f"mh_candidate_{sha256(path)[:16]}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_exam(exam_id: str, root: Path = ROOT) -> tuple[Path, list[dict]]:
    """(prepared answers.json, the page map's problems) for text mode."""
    solution = common.prepared_path(root, exam_id)
    references = json.loads(solution.read_text(encoding="utf-8"))["answers"]
    page_map = per_problem.load_map(root / "data" / "items" / exam_id, references, "text")
    return solution, page_map["problems"]


def folder_name(problem_id: str) -> str:
    return re.sub(r"[^\w.-]+", "_", problem_id)


def solve_problem(harness, problem: dict, base: Path, *, model_id: str, settings: Settings, backend=None,
                  budget: dict = BUDGET, wall_seconds: float = WALL_SECONDS, sleep=time.sleep) -> dict:
    """Run solve() once for one problem (reusing a finished result); the record has no exam text."""
    result_file = base / "result.json"
    if result_file.exists():
        record = json.loads(result_file.read_text(encoding="utf-8"))
        if record["status"] == "completed" or not record.get("infra_failure"):
            return record
        shutil.move(str(base), str(base.with_name(base.name + f"_stale_{common.run_id()}")))
    base.mkdir(parents=True, exist_ok=True)
    model = Model(model_id, settings, base, backend=backend, budget=budget, sleep=sleep)
    tools = Tools(problem, base, budget=budget)
    outcome: dict = {}

    def run():
        try:
            outcome["value"] = harness.solve(problem_view(problem), model, tools)
        except BaseException as exc:  # noqa: BLE001 - every harness failure scores 0 and is recorded
            outcome["error"] = exc
    started = time.monotonic()
    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(wall_seconds)
    model.close()
    record = {"problem_id": problem["problem_id"], "question_ids": [p["question_id"] for p in problem["parts"]],
              "calls": model.used["calls"], "tokens": model.used["tokens"],
              "model_seconds": model.used["model_seconds"], "python_runs": tools.python_runs,
              "wall_seconds": round(time.monotonic() - started, 2)}
    if worker.is_alive():
        record.update(status="failed", error_type="WallTimeExceeded", infra_failure=False)
    elif "error" in outcome:
        exc = outcome["error"]
        record.update(status="failed", error_type=type(exc).__name__,
                      error_kind=getattr(exc, "kind", None),
                      infra_failure=isinstance(exc, ModelCallError) and exc.kind == "transient")
        write_json(base / "error.json", {"error_type": type(exc).__name__, "message": str(exc)[:2000]})
    else:
        try:
            answers = accept(problem, outcome["value"])
            write_json(base / "answers.json", answers)
            record["status"] = "completed"
        except ValueError as exc:
            record.update(status="failed", error_type="InvalidAnswers", infra_failure=False)
            write_json(base / "error.json", {"error_type": "InvalidAnswers", "message": str(exc)[:2000]})
    write_json(result_file, record)
    return record


def grade(answers: Path, solution: Path, out: Path, judges: tuple[str, ...]) -> dict:
    from baseline_multimodal_harness.eval import grade_exam
    return grade_exam(answers, solution, out, judges=judges, workers=4)


def problem_feedback(run_dir: Path, grades_dir: Path, problems: list[dict], judges: tuple[str, ...]) -> dict:
    """Per problem: points per judge; writes feedback.json (answers + judges' points and explanations)."""
    graded = {}
    for judge in judges:
        data = json.loads((grades_dir / model_slug(judge) / "grades.json").read_text(encoding="utf-8"))
        graded[judge] = {g["rubric_item"]: g for g in data["grades"]}
    answers = {a["question_id"]: a for a in json.loads((run_dir / "answers.json").read_text(encoding="utf-8"))["answers"]}
    points = {}
    for problem in problems:
        parts = []
        for part in problem["parts"]:
            qid = part["question_id"]
            parts.append({"question_id": qid, "type": part["type"], "max_points": part["max_points"],
                          "answer": answers.get(qid, {}).get("answer"),
                          "judges": {short(j): {"awarded_points": graded[j][qid]["awarded_points"],
                                                "explanation": graded[j][qid].get("explanation", "")}
                                     for j in judges if qid in graded[j]}})
        awarded = {short(j): sum(float(p["judges"].get(short(j), {}).get("awarded_points") or 0) for p in parts)
                   for j in judges}
        points[problem["problem_id"]] = awarded
        write_json(run_dir / "problems" / folder_name(problem["problem_id"]) / "feedback.json",
                   {"problem_id": problem["problem_id"], "max_points": sum(p["max_points"] for p in problem["parts"]),
                    "awarded_points": awarded, "parts": parts})
    return points


def run_exam(harness, exam_id: str, out: Path, *, model_id: str, settings: Settings, judges: tuple[str, ...],
             workers: int, grade_fn=grade, backend=None, root: Path = ROOT, budget: dict = BUDGET,
             sleep=time.sleep) -> dict:
    solution, problems = load_exam(exam_id, root)
    run_dir = out / exam_id
    with ThreadPoolExecutor(max(1, min(workers, len(problems)))) as pool:
        records = list(pool.map(lambda p: solve_problem(
            harness, p, run_dir / "problems" / folder_name(p["problem_id"]), model_id=model_id, settings=settings,
            backend=backend, budget=budget, sleep=sleep), problems))
    answers = [a for p, r in zip(problems, records) if r["status"] == "completed"
               for a in json.loads((run_dir / "problems" / folder_name(p["problem_id"]) / "answers.json")
                                   .read_text(encoding="utf-8"))["answers"]]
    maximum = sum(p["max_points"] for prob in problems for p in prob["parts"])
    entry = {"exam_id": exam_id, "max_points": maximum, "problems": {r["problem_id"]: r for r in records},
             "unanswered_question_ids": [q for r in records if r["status"] != "completed" for q in r["question_ids"]]}
    if any(r.get("infra_failure") for r in records):
        print(f"{exam_id}: endpoint failures in {sum(bool(r.get('infra_failure')) for r in records)} problems; "
              "rerun to answer them again", flush=True)
    if not answers:
        entry.update(status="no_answers", percentage=0.0, per_judge={short(j): 0.0 for j in judges},
                     percentage_mc_exact=0.0)
        return entry
    value = {"answers": answers}
    validate_answers(value)
    write_json(run_dir / "answers.json", value)
    grades_dir = run_dir / f"grades_{sha256(run_dir / 'answers.json')[:12]}"
    try:
        combined = grade_fn(run_dir / "answers.json", solution, grades_dir, judges)
    except Exception as exc:  # noqa: BLE001 - the exam stays unscored; rerun to grade it
        print(f"{exam_id}: grading failed ({type(exc).__name__}); rerun to resume", flush=True)
        entry.update(status="grading_failed", error_type=type(exc).__name__)
        return entry
    points = problem_feedback(run_dir, grades_dir, problems, judges)
    for pid, awarded in points.items():
        entry["problems"][pid]["awarded_points"] = awarded
    entry.update(status="graded", percentage=combined["percentage"],
                 per_judge={short(j): v["percentage"] for j, v in combined["per_judge"].items()},
                 percentage_mc_exact=combined["percentage_mc_exact"],
                 judge_disagreement_flag=combined.get("judge_disagreement_flag", False))
    return entry


def summarize(entries: list[dict], exams: list[str]) -> dict:
    scored = [e for e in entries if e["status"] in {"graded", "no_answers"}]
    records = [r for e in entries for r in e["problems"].values()]
    mean = lambda key: statistics.mean(r[key] for r in records) if records else None
    judges = sorted({j for e in scored for j in e["per_judge"]})
    return {"exams": len(exams), "scored_exams": len(scored), "complete": len(scored) == len(exams),
            "score_percent": statistics.mean(e["percentage"] for e in scored) if scored else None,
            "per_judge_percent": {j: statistics.mean(e["per_judge"][j] for e in scored) for j in judges},
            "mc_exact_percent": statistics.mean(e["percentage_mc_exact"] for e in scored) if scored else None,
            "problems": len(records), "failed_problems": sum(r["status"] != "completed" for r in records),
            "unanswered_parts": sum(len(e["unanswered_question_ids"]) for e in entries),
            "calls_per_problem": mean("calls"), "tokens_per_problem": mean("tokens"),
            "model_seconds_per_problem": mean("model_seconds"),
            "failures_by_type": dict(sorted({t: sum(r.get("error_type") == t for r in records)
                                             for t in {r.get("error_type") for r in records} if t}.items()))}


def run(harness_path: Path, model_id: str, exams: list[str], out_root: Path, *, judges: tuple[str, ...] = JUDGES,
        settings: Settings = Settings(), workers: int = 4, exam_workers: int = 2, grade_fn=grade, backend=None,
        root: Path = ROOT, budget: dict = BUDGET, use_index: bool = True, sleep=time.sleep) -> dict:
    require_known(model_id)
    harness = load_harness(harness_path, use_index=use_index)
    out = out_root / model_slug(model_id)
    fingerprint = {"interface_version": INTERFACE_VERSION, "harness_sha256": sha256(harness_path),
                   "model": model_id, "settings": settings.record(model_id), "budget": budget,
                   "judges": {j: judge_settings(j).record(j) for j in judges}, "exams": exams}
    if (out / "run.json").exists():
        saved = json.loads((out / "run.json").read_text(encoding="utf-8"))
        if saved["fingerprint"] != fingerprint:
            raise ValueError(f"{out} holds a run with other settings; use another --out")
    else:
        write_json(out / "run.json", {"fingerprint": fingerprint, "harness_path": str(Path(harness_path).resolve())})
    lock = threading.Lock()
    entries: dict[str, dict] = {}

    def one(exam_id: str) -> None:
        entry = run_exam(harness, exam_id, out, model_id=model_id, settings=settings, judges=judges,
                         workers=workers, grade_fn=grade_fn, backend=backend, root=root, budget=budget, sleep=sleep)
        with lock:
            entries[exam_id] = entry
            ordered = [entries[e] for e in exams if e in entries]
            write_json(out / "scores.json", {"summary": summarize(ordered, exams), "exams": ordered})
        print(f"{exam_id}: {entry['status']} {entry.get('percentage', float('nan')):.2f}% "
              f"({len(entry['unanswered_question_ids'])} parts unanswered)", flush=True)
    with ThreadPoolExecutor(max(1, exam_workers)) as pool:
        list(pool.map(one, exams))
    ordered = [entries[e] for e in exams]
    summary = summarize(ordered, exams)
    write_json(out / "scores.json", {"summary": summary, "exams": ordered})
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--harness", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--exams", type=Path, required=True, help="Exam list (Course/exam per line)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4, help="Problems answered at a time per exam")
    p.add_argument("--exam-workers", type=int, default=2, help="Exams at a time")
    p.add_argument("--judges", nargs="+", default=list(JUDGES), choices=list(RUBRIC_MODELS),
                   help="Default DeepSeek + GLM 5.3 (search/selection); add Kimi for the v2 test")
    args = p.parse_args()
    summary = run(args.harness, args.model, common.read_manifest(args.exams), args.out, judges=tuple(args.judges),
                  workers=args.workers, exam_workers=args.exam_workers)
    print(json.dumps({k: summary[k] for k in ("score_percent", "per_judge_percent", "mc_exact_percent",
                                              "scored_exams", "exams", "failed_problems", "unanswered_parts",
                                              "calls_per_problem", "tokens_per_problem")}, indent=1), flush=True)
    return 0 if summary["complete"] else 2


if __name__ == "__main__":
    sys.exit(main())
