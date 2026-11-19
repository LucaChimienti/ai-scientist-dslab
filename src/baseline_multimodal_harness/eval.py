"""Evaluate one answer JSON with two judges, each using the rubric it derived itself.

Usage:
  python src/baseline_multimodal_harness/eval.py --dry-run
  python -u src/baseline_multimodal_harness/eval.py --answers path/to/answers.json --solutions path/to/answers.json

Defaults to the latest GLM 5.3 Flash answers on wq2npp8i. --solutions is the published
transcription (data/prepared_solutions/<course>/<stem>/answers.json); each judge's rubric
is read from rubrics/<judge>/ beside it (create with derive_rubrics.py). Every judge grades
all items, MC included, following external/command_line_scoring.
Each judge grades one problem per request (default; --whole-exam for one request per exam).
The exam score is the mean of the judges' percentages; agreement metrics are reported
and an exam is flagged when the judges' percentages differ by more than
DISAGREEMENT_FLAG_POINTS. The local exact MC comparison is saved as a diagnostic only.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
import sys
import random
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swissai import ROOT
from baseline_multimodal_harness.baseline_png_harness import validate_answers, write_json
from baseline_multimodal_harness.eval_helpers.check_mc import compare, load, solution_for_exam, answer_for_exam
from baseline_multimodal_harness.eval_helpers.evaluate_exam import (
    GRADE_FIELDS, JUDGE_EFFORT, JUDGES, PROMPT_TEMPLATE, RESULT_FIELDS, RESULT_SCHEMA, build_request, check_grades,
    evaluate, judge_settings, number, problem_groups, validate_result)
from baseline_multimodal_harness.models import Settings, effort_arg
from baseline_multimodal_harness.output_paths import benchmark_root, exam_runs, exam_id_from_folder, model_slug
from baseline_multimodal_harness import rubrics
from baseline_multimodal_harness.text_llm import time_limited

DISAGREEMENT_FLAG_POINTS = 10.0  # percentage points between the judges' exam percentages
# Pilot 2026-11-07: with both judges grading problems in parallel the endpoint answered some
# requests with HTTP 429 at once, and GLM 5.3 (low) occasionally added a stray field to one
# grade. Rate-limited or 5xx requests are retried after these waits (seconds); invalid content
# is sent back with the validation error for a corrected answer, at most CORRECTIONS times.
# Text runs 2026-11-08, four batches at once: up to ~170 HTTP 429 per batch in 15 min, and a request
# still rejected after 7.5 min failed its exam. Waits now total ~25 min, each varied by +-25 % so
# rejected requests do not all retry at the same instant.
TRANSIENT_WAITS = (30, 60, 120, 240, 300, 300, 300, 300)
# Text runs 2026-11-08 (four batches in parallel): a judge request queued by the endpoint got no
# data for the 180 s read timeout (APITimeoutError); such requests are retried after the same waits.
# The DeepSeek deployment also closed some streams after 260-400 s without a finish reason
# ("Incomplete response: finish_reason=None"); those are retried too. Output cut at max_tokens
# (finish_reason=length) is not.
TRANSIENT_ERRORS = {"RateLimitError", "InternalServerError", "APITimeoutError", "APIConnectionError",
                    "APIError"}  # a generic server error event in the stream (DeepSeek, 2026-11-08)


def transient(exc: Exception) -> bool:
    return type(exc).__name__ in TRANSIENT_ERRORS or (
        isinstance(exc, ValueError) and str(exc).startswith("Incomplete response: finish_reason=None"))
CORRECTIONS = 2
# 2026-11-09, text runs under load: the DeepSeek judge (max effort) reasoned past the 880 s budget on
# one problem (166k characters). A judge that hits its time limit is retried once with the same
# settings (it samples, so the retry is a fresh attempt); a second time limit fails the exam visibly.
TIME_LIMIT_RETRIES = 1


def exam_label(solution_path: Path) -> str:
    """Course/exam for prepared solutions (data/prepared_solutions/<course>/<stem>/answers.json)."""
    return exam_id_from_folder(solution_path.parent)


def local_mc_diagnostic(answers: dict, solutions: dict, grades: list[dict], exam_id: str) -> dict:
    """Exact-letter MC check, compared with the judge; informational only."""
    if not any(s["type"] == "multiple_choice" for s in solutions.values()):
        return {"awarded_points": 0, "max_points": 0, "questions": [], "question_count": 0, "judge_disagreements": []}
    mc = compare(answers, solutions)
    judged = {g["rubric_item"]: number(g["awarded_points"]) for g in grades}
    mc["judge_disagreements"] = [
        {"question_id": q["question_id"], "local_status": q["status"], "local_points": q["awarded_points"],
         "judge_points": float(judged[q["question_id"]])}
        for q in mc["questions"] if Decimal(str(q["awarded_points"])) != judged[q["question_id"]]]
    return mc


def summarize(result: dict, solutions: dict, mc: dict) -> dict:
    types = {qid: s["type"] for qid, s in solutions.items()}
    def subtotal(kind, field):
        return float(sum((number(g[field]) for g in result["grades"] if types[g["rubric_item"]] == kind), Decimal(0)))
    earned = sum((number(g["awarded_points"]) for g in result["grades"]), Decimal(0))
    maximum = sum((number(g["max_points"]) for g in result["grades"]), Decimal(0))
    return {"total_awarded_points": float(earned), "total_max_points": float(maximum),
            "score": f"{earned:g} / {maximum:g}", "percentage": float(earned / maximum * 100),
            "scope": "full_exam", "full_exam_max_points": float(maximum),
            "mc_awarded_points": subtotal("multiple_choice", "awarded_points"),
            "mc_max_points": subtotal("multiple_choice", "max_points"),
            "free_response_awarded_points": subtotal("free_response", "awarded_points"),
            "free_response_max_points": subtotal("free_response", "max_points"),
            "human_review_recommended": result["human_review_recommended"],
            "human_review_reason": result["human_review_reason"],
            "provisional": result["human_review_recommended"],
            "derived_rubric_items": [qid for qid, s in solutions.items() if s.get("partial_credit_source") == "derived"],
            "grades": result["grades"],
            "local_mc_check": {"awarded_points": mc["awarded_points"], "max_points": mc["max_points"],
                               "judge_disagreements": mc["judge_disagreements"]}}


def grade_request(request: dict, part: Path, references: list[dict], model: str, settings: Settings, label: str) -> dict:
    """One judge request; reuse only an identical, re-validated saved grade."""
    from baseline_multimodal_harness.batch_common import save_json

    grade_file = part / "grades.json"
    if grade_file.exists():
        if json.loads((part / "request.json").read_text(encoding="utf-8")) != request:
            raise ValueError("Cached grade request differs from the current prompt or settings")
        print(f"  {model}: reusing saved grade ({label})", flush=True)
        return check_grades(json.loads(grade_file.read_text(encoding="utf-8")), references)
    part.mkdir(parents=True, exist_ok=True)
    save_json(part / "request.json", request)
    feedback, waits, time_retries = [], list(TRANSIENT_WAITS), TIME_LIMIT_RETRIES
    print(f"  {model}: grading {len(references)} items ({label})", flush=True)
    while True:  # every attempt keeps its own folder with the exact request sent
        attempt = part / "attempts" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        try:
            result = evaluate({**request, "messages": request["messages"] + feedback}, attempt, references,
                              settings.timeout, settings.max_seconds)
            break
        except Exception as exc:
            if isinstance(exc, TimeoutError) and time_retries:
                time_retries -= 1
                print(f"  {model}: time limit ({label}); retrying once", flush=True)
                continue
            if transient(exc) and waits:
                wait = round(waits.pop(0) * random.uniform(0.75, 1.25))
                print(f"  {model}: {type(exc).__name__} ({label}); retrying in {wait} s", flush=True)
                time.sleep(wait)
                continue
            if isinstance(exc, ValueError) and not time_limited(exc) and len(feedback) < 2 * CORRECTIONS:
                print(f"  {model}: invalid grades ({label}); asking for a correction", flush=True)
                response = attempt / "response.txt"
                feedback += [{"role": "assistant", "content": response.read_text(encoding="utf-8") if response.exists() else ""},
                             {"role": "user", "content": f"Your output is invalid: {exc}\nReturn the complete corrected JSON "
                              f"object with exactly the keys {', '.join(RESULT_FIELDS)}, and one grade per rubric item in "
                              f"the given order with exactly the fields {', '.join(GRADE_FIELDS)}."}]
                continue
            raise
    save_json(grade_file, result)
    return result


def grade_with_judge(answer_path: Path, rubric_path: Path, transcription_path: Path, out: Path, model: str,
                     settings: Settings, *, split: bool = True, workers: int = 4, dry_run: bool = False) -> dict:
    """Whole exam in one request, or (split) one request per problem, `workers` at a time, merged into one exam grade."""
    from baseline_multimodal_harness.batch_common import object_hash, save_json

    identity = exam_label(transcription_path)
    rubric = rubrics.load_rubric(rubric_path, transcription_path, exam_id=identity)
    answers, answer_hash = load(answer_path)
    solutions, rubric_hash = load(rubric_path)
    validate_answers({"answers": list(answers.values())}, exam_id=identity)
    references = rubric["answers"]
    args = (exam_label(transcription_path), rubric_path.read_bytes(), answer_path.read_bytes(), model, settings)
    parts = ([(pid, ids, build_request(*args, only=ids)) for pid, ids in problem_groups(references)] if split
             else [(None, [r["question_id"] for r in references], build_request(*args))])
    if dry_run:
        for _, _, request in parts:
            print(json.dumps(request, indent=2, ensure_ascii=False))
        return {}
    fingerprint = {"mode": "per_problem" if split else "whole_exam", "answers_sha256": answer_hash,
                   "rubric_sha256": rubric_hash, "judge_model": model, "settings": settings.record(model),
                   "prompt_sha256": object_hash(PROMPT_TEMPLATE), "schema_sha256": object_hash(RESULT_SCHEMA)}
    input_file = out / "inputs.json"
    if input_file.exists():
        if json.loads(input_file.read_text(encoding="utf-8"))["fingerprint"] != fingerprint:
            raise ValueError(f"Grading inputs/settings changed for {model}; start a new run")
    else:
        out.mkdir(parents=True, exist_ok=True)
        save_json(input_file, {"fingerprint": fingerprint, "answers_path": str(answer_path.resolve()),
                               "rubric_path": str(rubric_path.resolve())})
    if not split:
        result = grade_request(parts[0][2], out, references, model, settings, "whole exam, one request")
    else:
        def grade_problem(part):  # each problem writes only its own folder
            pid, ids, request = part
            subset = [r for r in references if r["question_id"] in ids]
            return grade_request(request, out / "problems" / pid, subset, model, settings, f"problem {pid}")
        with ThreadPoolExecutor(max(1, min(workers, len(parts)))) as pool:
            graded = list(pool.map(grade_problem, parts))
        grades, reasons = [], []
        for (pid, _, _), part in zip(parts, graded):
            grades.extend(part["grades"])
            if part["human_review_reason"].strip():
                reasons.append(f"[Problem {pid}] {part['human_review_reason'].strip()}")
        result = validate_result({"grades": grades, "human_review_recommended": bool(reasons),
                                  "human_review_reason": "\n".join(reasons)}, references)
        save_json(out / "grades.json", result)
    mc = local_mc_diagnostic(answers, solutions, result["grades"], identity)
    save_json(out / "mc_check.json", mc)
    report = summarize(result, solutions, mc)
    report.update(unmatched_candidate_ids=sorted(set(answers) - set(solutions)), judge_model=model,
                  settings=settings.record(model), rubric_path=str(rubric_path.resolve()))
    save_json(out / "evaluation.json", report)
    print(f"  {model}: {report['score']} points ({report['percentage']:.2f}%)", flush=True)
    if mc["judge_disagreements"]:
        print(f"    judge and local MC check disagree on: {[d['question_id'] for d in mc['judge_disagreements']]}", flush=True)
    return report


def agreement(reports: dict[str, dict]) -> dict:
    """Pairwise-free metrics that also work for more than two judges (max - min per item)."""
    models = list(reports)
    grades = {m: {g["rubric_item"]: g for g in reports[m]["grades"]} for m in models}
    ids = [g["rubric_item"] for g in reports[models[0]]["grades"]]
    differing, total_diff = [], Decimal(0)
    for qid in ids:
        awards = {m: number(grades[m][qid]["awarded_points"]) for m in models}
        maximum = number(grades[models[0]][qid]["max_points"])
        diff = max(awards.values()) - min(awards.values())
        total_diff += diff
        if diff:
            differing.append({"question_id": qid, "max_points": float(maximum), "difference": float(diff),
                              "large": bool(maximum) and diff * 2 >= maximum,
                              "awarded_points": {m: float(v) for m, v in awards.items()}})
    percentages = [reports[m]["percentage"] for m in models]
    return {"judges": models, "exam_percentage_difference": max(percentages) - min(percentages),
            "items_compared": len(ids), "exact_agreement_rate": (len(ids) - len(differing)) / len(ids),
            "mean_absolute_item_difference_points": float(total_diff / len(ids)),
            "large_disagreement_item_ids": [d["question_id"] for d in differing if d["large"]],
            "differing_items": differing}


def mc_exact_match(answer_path: Path, solutions: dict, reports: dict[str, dict]) -> dict | None:
    """Judge-free MC score (exact official option set) beside each judge's MC points; None without MC items."""
    if not any(s["type"] == "multiple_choice" for s in solutions.values()):
        return None
    answers, _ = load(answer_path)
    exact = compare(answers, solutions)
    rows = {q["question_id"]: Decimal(str(q["awarded_points"])) for q in exact["questions"]}
    per_judge = {}
    for model, report in reports.items():
        judged = {g["rubric_item"]: number(g["awarded_points"]) for g in report["grades"] if g["rubric_item"] in rows}
        differing = [qid for qid, points in rows.items() if judged[qid] != points]
        per_judge[model] = {"mc_awarded_points": float(sum(judged.values(), Decimal(0))),
                            "agreeing_items": len(rows) - len(differing),
                            "agreement_rate": (len(rows) - len(differing)) / len(rows),
                            "disagreeing_item_ids": differing}
    return {"awarded_points": exact["awarded_points"], "max_points": exact["max_points"],
            "percentage": exact["awarded_points"] / exact["max_points"] * 100 if exact["max_points"] else None,
            "items": len(rows), "counts": exact["counts"], "per_judge": per_judge}


def grade_exam(answer_path: Path, solution_path: Path, out: Path, *, judges: tuple[str, ...] = JUDGES,
               glm_reasoning_effort: str = JUDGE_EFFORT["glm"], deepseek_reasoning_effort: str = JUDGE_EFFORT["deepseek"],
               gpt_oss_reasoning_effort: str = JUDGE_EFFORT["gpt_oss"],
               max_tokens: int = 65536, timeout: float = 180, max_seconds: float = 880,
               split: bool = True, workers: int = 4, dry_run: bool = False) -> dict:
    """Grade with every judge (in parallel), then combine: mean of exam percentages plus agreement metrics."""
    from baseline_multimodal_harness.batch_common import save_json

    solutions, _ = load(solution_path)
    maximum = sum((number(s["max_points"]) for s in solutions.values()), Decimal(0))
    if maximum <= 0:
        raise ValueError("An exam needs positive maximum points to compute its percentage")
    def grade_judge(model: str) -> dict:  # each judge writes only its own folder
        settings = judge_settings(model, glm_reasoning_effort=glm_reasoning_effort,
                                  deepseek_reasoning_effort=deepseek_reasoning_effort,
                                  gpt_oss_reasoning_effort=gpt_oss_reasoning_effort, max_tokens=max_tokens,
                                  timeout=timeout, max_seconds=max_seconds)
        return grade_with_judge(answer_path, rubrics.rubric_path(solution_path, model), solution_path,
                                out / model_slug(model), model, settings, split=split, workers=workers, dry_run=dry_run)
    if dry_run:
        for model in judges:
            grade_judge(model)
        return {}
    with ThreadPoolExecutor(len(judges)) as pool:
        reports = dict(zip(judges, pool.map(grade_judge, judges)))
    # Reports store their maximum as a float: 18 parts of 1/6 point sum to 14.99999999999999988 as
    # Decimals but 15.0 as a float (Festkörper gdcrhffv, v2 text runs 2026-11-19), so compare floats.
    for model, report in reports.items():
        if number(report["total_max_points"]) != number(float(maximum)):
            raise ValueError(f"{model}: graded maximum differs from official maximum")
    percentage = sum(r["percentage"] for r in reports.values()) / len(reports)
    combined = {"scope": "full_exam", "aggregation": "mean_of_judge_percentages", "percentage": percentage,
                "total_max_points": float(maximum), "full_exam_max_points": float(maximum),
                "total_awarded_points": percentage * float(maximum) / 100,
                "score": f"{percentage * float(maximum) / 100:.4g} / {maximum:g}",
                "per_judge": {m: {k: r[k] for k in ("percentage", "total_awarded_points", "score",
                                                    "human_review_recommended", "human_review_reason",
                                                    "derived_rubric_items", "rubric_path")}
                              | {"evaluation_path": str((out / model_slug(m) / "evaluation.json").resolve())}
                              for m, r in reports.items()}}
    flag = False
    if len(reports) > 1:
        combined["agreement"] = agreement(reports)
        flag = combined["agreement"]["exam_percentage_difference"] > DISAGREEMENT_FLAG_POINTS
    combined.update(judge_disagreement_flag=flag, disagreement_threshold_points=DISAGREEMENT_FLAG_POINTS,
                    provisional=flag or any(r["provisional"] for r in reports.values()))
    # Reported beside the main score: MC by exact match, free response by the judges (mean).
    exact = mc_exact_match(answer_path, solutions, reports)
    free = sum(r["free_response_awarded_points"] for r in reports.values()) / len(reports)
    combined.update(mc_exact_match=exact, percentage_mc_exact=(
        (exact["awarded_points"] + free) / float(maximum) * 100 if exact else percentage))
    save_json(out / "evaluation.json", combined)
    line = " | ".join(f"{m.rsplit('/', 1)[-1]} {r['percentage']:.2f}%" for m, r in reports.items())
    print(f"Exam grade: {percentage:.2f}% (mean; {line})", flush=True)
    if exact:
        judged = ", ".join(f"{m.rsplit('/', 1)[-1]} {j['mc_awarded_points']:g} ({j['agreement_rate']:.0%} items agree)"
                           for m, j in exact["per_judge"].items())
        print(f"  MC exact match: {exact['awarded_points']:g} / {exact['max_points']:g} points; judges: {judged}; "
              f"exam with MC by exact match: {combined['percentage_mc_exact']:.2f}%", flush=True)
    if flag:
        print(f"  Judges disagree by {combined['agreement']['exam_percentage_difference']:.1f} percentage points: flagged", flush=True)
    return combined


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exam-dir", type=Path, default=ROOT / "data/items/PhysikI/wq2npp8i")
    p.add_argument("--answer-model", default="GLM-5.3-Flash", help="Input folder suffix, not the judge model")
    p.add_argument("--answers", type=Path)
    p.add_argument("--solutions", type=Path, help="Published transcription; rubrics are read from rubrics/<judge>/ beside it")
    p.add_argument("--judges", nargs="+", default=list(JUDGES), choices=list(JUDGES))
    p.add_argument("--glm-reasoning-effort", choices=["low", "high", "max"], default=JUDGE_EFFORT["glm"],
                   help="GLM 5.3 judge only")
    p.add_argument("--deepseek-reasoning-effort", type=effort_arg, default=JUDGE_EFFORT["deepseek"],
                   help="DeepSeek judge (default max): low/high/xhigh/max or an integer 1-100")
    p.add_argument("--gpt-oss-reasoning-effort", choices=["low", "medium", "high"], default=JUDGE_EFFORT["gpt_oss"],
                   help="gpt-oss-120b judge (default high)")
    p.add_argument("--max-tokens", type=int, default=65536, help="Whole-exam output budget per judge, including reasoning")
    p.add_argument("--timeout", type=float, default=180)
    p.add_argument("--max-seconds", type=float, default=880, help="Per judge; the endpoint ends requests at ~900 s")
    p.add_argument("--whole-exam", action="store_true",
                   help="One judge request per exam instead of one per problem (GLM 5.3 fits only at low effort)")
    p.add_argument("--workers", type=int, default=4, help="Parallel problem requests per judge (judges also run in parallel)")
    p.add_argument("--resume", type=Path, help="Resume an evaluation run folder; reuse validated saved grades")
    p.add_argument("--dry-run", action="store_true", help="Validate inputs and print the judge requests; no API calls or writes")
    args = p.parse_args()
    if min(args.max_tokens, args.timeout, args.max_seconds, args.workers) <= 0:
        p.error("Token and time budgets must be positive")
    answer_path = (args.answers or answer_for_exam(args.exam_dir, args.answer_model)).resolve()
    solution_path = (args.solutions or solution_for_exam(args.exam_dir, args.answer_model)).resolve()
    print(f"Answers: {answer_path}\nTranscription: {solution_path}", flush=True)
    settings = dict(judges=tuple(args.judges), glm_reasoning_effort=args.glm_reasoning_effort,
                    deepseek_reasoning_effort=args.deepseek_reasoning_effort,
                    gpt_oss_reasoning_effort=args.gpt_oss_reasoning_effort, split=not args.whole_exam,
                    max_tokens=args.max_tokens, timeout=args.timeout, max_seconds=args.max_seconds,
                    workers=args.workers)
    if args.dry_run:
        grade_exam(answer_path, solution_path, Path(), dry_run=True, **settings)
        return 0
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    if args.resume:
        out = args.resume.resolve()
    elif answer_path.is_relative_to(benchmark_root(ROOT).resolve()):
        out = answer_path.parent / "grades" / run_id
    else:
        # Keep historical source files intact; put new grades and an answer copy in the new layout.
        generation_model = args.answer_model
        previous_provenance = answer_path.with_name("provenance.json")
        if previous_provenance.exists():
            generation_model = json.loads(previous_provenance.read_text(encoding="utf-8")).get("requested_model", generation_model)
        imported = exam_runs(ROOT, generation_model, exam_id_from_folder(args.exam_dir)) / f"imported_{run_id}"
        imported.mkdir(parents=True, exist_ok=False)
        (imported / "answers.json").write_bytes(answer_path.read_bytes())
        write_json(imported / "import_provenance.json", {"source_path": str(answer_path), "answers_sha256": load(answer_path)[1]})
        out = imported / "grades" / run_id
    print(f"Output: {out}", flush=True)
    grade_exam(answer_path, solution_path, out, **settings)
    print(f"Saved: {out / 'evaluation.json'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        raise SystemExit("Evaluation stopped; any partial output has been preserved.")
    except Exception as exc:
        # Avoid printing SDK errors that may contain credential or request data.
        if isinstance(exc, (ValueError, KeyError, OSError)):
            raise SystemExit(f"Evaluation failed: {exc}")
        raise SystemExit(f"Evaluation failed: {type(exc).__name__}; see saved run files if a run started.")
