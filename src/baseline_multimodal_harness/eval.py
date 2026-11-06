"""Evaluate both answer JSONs: local MC checks + GLM 5.3, one free-response question at a time.

Usage:
  python src/baseline_multimodal_harness/eval.py --dry-run
  python -u src/baseline_multimodal_harness/eval.py --answers path/to/answers.json --solutions path/to/answers.json

Defaults to the latest GLM 5.3 Flash answers and graded solution extraction on
wq2npp8i. Saves evaluation.json with total achieved / maximum points alongside
the candidate run under grades/<UTC run id>/ in data/mulidmodal_hanress_benchmark/.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swissai import ROOT
from baseline_multimodal_harness.mc_policy import exam_from_path
from baseline_multimodal_harness.baseline_png_harness import validate_answers, write_json
from baseline_multimodal_harness.parse_solution_from_png import validate_solutions
from baseline_multimodal_harness.eval_helpers.check_mc import compare, latest, load, solution_for_exam, answer_for_exam
from baseline_multimodal_harness.eval_helpers.evaluate_free_response import MODEL, build_request, evaluate, number
from baseline_multimodal_harness.output_paths import benchmark_root, exam_runs, exam_id_from_folder


def summarize(mc: dict, free: dict) -> dict:
    free_earned = sum((number(g["awarded_points"]) for g in free["grades"]), Decimal(0))
    free_max = sum((number(g["max_points"]) for g in free["grades"]), Decimal(0))
    earned, maximum = number(mc["awarded_points"]) + free_earned, number(mc["max_points"]) + free_max
    reviews = [g["question_id"] for g in free["grades"] if g["human_review_reason"].strip()]
    return {"total_awarded_points": float(earned), "total_max_points": float(maximum),
            "score": f"{earned:g} / {maximum:g}",
            "mc_awarded_points": mc["awarded_points"], "mc_max_points": mc["max_points"],
            "free_response_awarded_points": float(free_earned), "free_response_max_points": float(free_max),
            "human_review_question_ids": reviews, "provisional": bool(reviews),
            "mc": mc, "free_response": free}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exam-dir", type=Path, default=ROOT / "data/items/PhysikI/wq2npp8i")
    p.add_argument("--answer-model", default="GLM-5.3-Flash", help="Input folder suffix, not the judge model")
    p.add_argument("--answers", type=Path)
    p.add_argument("--solutions", type=Path)
    p.add_argument("--reasoning-effort", choices=["low", "high", "max"], default="low")
    p.add_argument("--questions", nargs="+", help="Evaluate only these free-response IDs (MC subtotal remains separate)")
    p.add_argument("--max-tokens", type=int, default=65536, help="Per-question output budget including reasoning")
    p.add_argument("--timeout", type=float, default=180)
    p.add_argument("--max-seconds", type=float, default=1800, help="Per-question streaming time budget")
    p.add_argument("--resume", type=Path, help="Resume a per-question evaluation run folder; reuse validated saved grades")
    p.add_argument("--dry-run", action="store_true", help="Validate inputs and print each judge request; no API calls or writes")
    args = p.parse_args()
    if min(args.max_tokens, args.timeout, args.max_seconds) <= 0:
        p.error("Token and time budgets must be positive")
    answer_path = (args.answers or answer_for_exam(args.exam_dir, args.answer_model)).resolve()
    solution_path = (args.solutions or solution_for_exam(args.exam_dir, args.answer_model)).resolve()
    answers, answer_hash = load(answer_path)
    solutions, solution_hash = load(solution_path)
    if any("question" not in s for s in solutions.values()):
        raise ValueError("Solution JSON lacks question text; regenerate it with the updated parse_solution_from_png.py")
    validate_answers({"answers": list(answers.values())}, exam_id=exam_from_path(solution_path))
    validate_solutions({"answers": list(solutions.values())}, exam_id=exam_from_path(solution_path))
    for reference in solutions.values():
        number(reference["max_points"])  # An unknown maximum cannot yield a reliable denominator.
    extras = sorted(set(answers) - set(solutions))
    if extras:
        print(f"Ignoring candidate IDs absent from reference: {extras}", flush=True)
    has_mc = any(s["type"] == "multiple_choice" for s in solutions.values())
    mc = compare(answers, solutions, exam_id=exam_from_path(solution_path)) if has_mc else {
        "awarded_points": 0, "max_points": 0, "questions": [], "question_count": 0}
    free_refs = [s for s in solutions.values() if s["type"] == "free_response"]
    if args.questions:
        unknown = set(args.questions) - {s["question_id"] for s in free_refs}
        if unknown:
            raise ValueError(f"Unknown/non-free-response question IDs: {sorted(unknown)}")
        free_refs = [s for s in free_refs if s["question_id"] in args.questions]
    requests = [build_request(answers, [reference], args.max_tokens, args.reasoning_effort) for reference in free_refs]
    print(f"Answers: {answer_path}\nOfficial solutions: {solution_path}")
    print(f"MC: {mc['awarded_points']:g} / {mc['max_points']:g} points (local)")
    print(f"Free response: {len(free_refs)} sequential requests; judge {MODEL}; reasoning={args.reasoning_effort}", flush=True)
    if args.dry_run:
        print(json.dumps(requests, indent=2, ensure_ascii=False))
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
        write_json(imported / "import_provenance.json", {"source_path": str(answer_path), "answers_sha256": answer_hash})
        out = imported / "grades" / run_id
    fingerprint = {
        "mode": "per_question", "judge_model": MODEL, "reasoning_effort": args.reasoning_effort,
        "answers_path": str(answer_path), "answers_sha256": answer_hash,
        "solutions_path": str(solution_path), "solutions_sha256": solution_hash,
        "max_tokens": args.max_tokens, "timeout_seconds": args.timeout, "max_seconds": args.max_seconds,
    }
    if args.questions:
        fingerprint["question_ids"] = [s["question_id"] for s in free_refs]
    if args.resume:
        saved = json.loads((out / "inputs.json").read_text(encoding="utf-8"))
        if any(saved.get(k) != v for k, v in fingerprint.items()):
            raise ValueError("Resume inputs/settings differ from this run; use matching settings or start a new run")
    else:
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "inputs.json", {**fingerprint, "created_utc": datetime.now(timezone.utc).isoformat()})
    write_json(out / "mc_check.json", mc)
    print(f"Output: {out}", flush=True)
    free = evaluate_questions(requests, out, free_refs, answers, mc, args.timeout, args.max_seconds)
    report = summarize(mc, free)
    expected = number(mc["max_points"]) + sum((number(s["max_points"]) for s in free_refs), Decimal(0))
    if number(report["total_max_points"]) != expected:
        raise ValueError("Combined maximum differs from the official solution total")
    report["scope"] = "selected_free_response_plus_mc" if args.questions else "full_exam"
    report["full_exam_max_points"] = float(sum((number(s["max_points"]) for s in solutions.values()), Decimal(0)))
    report["percentage"] = (100 * report["total_awarded_points"] / report["total_max_points"]
                            if report["total_max_points"] else None)
    write_json(out / "evaluation.json", report)
    label = "Selected questions + MC subtotal" if args.questions else "Total"
    print(f"\n{label}: {report['score']} points")
    print(f"MC: {report['mc_awarded_points']:g} / {report['mc_max_points']:g}")
    print(f"Free response: {report['free_response_awarded_points']:g} / {report['free_response_max_points']:g}")
    if report["provisional"]:
        print(f"Provisional: human review flagged for {len(report['human_review_question_ids'])} questions.")
    print(f"Saved: {out / 'evaluation.json'}")
    return 0


def grade_exam(answer_path: Path, solution_path: Path, out: Path, *, reasoning_effort: str = "low",
               max_tokens: int = 65536, timeout: float = 180, max_seconds: float = 1800) -> dict:
    """Grade a complete exam; reuse only identical per-question grading checkpoints."""
    from baseline_multimodal_harness.eval_helpers.evaluate_free_response import PROMPT as JUDGE_PROMPT, GRADE_SCHEMA
    from baseline_multimodal_harness.batch_common import object_hash, save_json

    answers, answer_hash = load(answer_path)
    solutions, solution_hash = load(solution_path)
    validate_answers({"answers": list(answers.values())}, exam_id=exam_from_path(solution_path))
    validate_solutions({"answers": list(solutions.values())}, exam_id=exam_from_path(solution_path))
    maximum = sum((number(s["max_points"]) for s in solutions.values()), Decimal(0))
    if maximum <= 0:
        raise ValueError("An exam needs positive maximum points to compute its percentage")
    extras = sorted(set(answers) - set(solutions))
    if extras:
        print(f"Ignoring candidate IDs absent from reference: {extras}", flush=True)
    refs = [s for s in solutions.values() if s["type"] == "free_response"]
    requests = [build_request(answers, [s], max_tokens, reasoning_effort) for s in refs]
    fingerprint = {"answers_sha256": answer_hash, "solutions_sha256": solution_hash,
                   "judge_model": MODEL, "reasoning_effort": reasoning_effort, "max_tokens": max_tokens,
                   "timeout": timeout, "max_seconds": max_seconds,
                   "prompt_sha256": object_hash(JUDGE_PROMPT), "schema_sha256": object_hash(GRADE_SCHEMA)}
    input_file = out / "inputs.json"
    if input_file.exists():
        if json.loads(input_file.read_text(encoding="utf-8"))["fingerprint"] != fingerprint:
            raise ValueError("Grading inputs/settings changed; start a new run")
    else:
        out.mkdir(parents=True, exist_ok=True)
        save_json(input_file, {"fingerprint": fingerprint, "answers_path": str(answer_path.resolve()),
                               "solutions_path": str(solution_path.resolve())})
    mc = compare(answers, solutions, exam_id=exam_from_path(solution_path)) if any(s["type"] == "multiple_choice" for s in solutions.values()) else {
        "awarded_points": 0, "max_points": 0, "questions": [], "question_count": 0}
    save_json(out / "mc_check.json", mc)
    free = evaluate_questions(requests, out, refs, answers, mc, timeout, max_seconds)
    report = summarize(mc, free)
    if number(report["total_max_points"]) != maximum:
        raise ValueError("Graded maximum differs from official maximum")
    report.update(ignored_candidate_ids=extras, scope="full_exam", percentage=float(number(report["total_awarded_points"]) / maximum * 100),
                  full_exam_max_points=float(maximum), judge_model=MODEL, reasoning_effort=reasoning_effort)
    save_json(out / "evaluation.json", report)
    print(f"Exam grade: {report['score']} points ({report['percentage']:.2f}%)", flush=True)
    return report


def evaluate_questions(requests: list[dict], out: Path, references: list[dict],
                       answers: dict[str, dict], mc: dict, timeout: float, max_seconds: float) -> dict:
    """Checkpoint each validated question; retrying a stopped run keeps prior attempts."""
    from baseline_multimodal_harness.eval_helpers.evaluate_free_response import validate_grades

    if len(requests) != len(references):
        raise ValueError("Each reference question needs exactly one request")
    grades = []
    maximum = number(mc["max_points"]) + sum((number(s["max_points"]) for s in references), Decimal(0))
    write_json(out / "progress.json", {"completed": 0, "question_count": len(references),
                                      "complete": not references, "total_max_points": float(maximum)})
    for index, (request, reference) in enumerate(zip(requests, references), 1):
        question_out = out / "questions" / f"{index:02d}"
        question_out.mkdir(parents=True, exist_ok=True)
        grade_file = question_out / "grade.json"
        request_file = question_out / "request.json"
        label = f"Question {reference['question_id']} — {index}/{len(references)}"
        if grade_file.exists():
            if json.loads(request_file.read_text(encoding="utf-8")) != request:
                raise ValueError("Cached grade request differs from the current prompt or settings")
            result = json.loads(grade_file.read_text(encoding="utf-8"))
            validate_grades(result, [reference], answers)
            print(f"{label}: reusing saved grade", flush=True)
        else:
            write_json(request_file, request)
            attempt = question_out / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
            attempt.mkdir(exist_ok=False)
            print(f"{label}: evaluating", flush=True)
            candidate = answers.get(reference['question_id'])
            if candidate is None or not str(candidate.get('answer', '')).strip():
                from baseline_multimodal_harness.eval_helpers.evaluate_free_response import apply_reference_review_flags
                result = {'grades': [{
                    'question_id': reference['question_id'], 'max_points': reference['max_points'],
                    'awarded_points': 0, 'explanation': 'No matching candidate answer; scored zero locally.',
                    'partial_credit': [dict(step_index=i, awarded_points=0 if step['points'] is not None else None,
                                           explanation='No matching candidate answer.')
                                       for i, step in enumerate(reference['partial_credit'])],
                    'human_review_reason': '',
                }]}
                apply_reference_review_flags(result, [reference])
                validate_grades(result, [reference], answers)
                write_json(attempt / 'free_response_grades.json', result)
                write_json(attempt / 'free_response_provenance.json',
                           {'status': 'completed', 'mode': 'local_missing_answer_zero', 'api_called': False})
            else:
                result = evaluate(request, attempt, [reference], answers, timeout, max_seconds)
            write_json(grade_file, result)
        grade = result["grades"][0]
        grades.append(grade)
        print(f"  {grade['question_id']}: {grade['awarded_points']:g} / {grade['max_points']:g} points", flush=True)
        write_json(out / "free_response_grades.json", {"grades": grades})
        earned = number(mc["awarded_points"]) + sum((number(g["awarded_points"]) for g in grades), Decimal(0))
        write_json(out / "progress.json", {
            "completed": index, "question_count": len(references), "complete": index == len(references),
            "awarded_points_so_far": float(earned), "total_max_points": float(maximum),
            "completed_question_ids": [g["question_id"] for g in grades],
        })
    return {"grades": grades}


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
