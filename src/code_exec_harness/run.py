"""Answer and grade a benchmark with code execution switched on or off (one harness, one switch).

  --code-exec off   the baseline per-problem harness (copied in answer.py): same prompt, same request
  --code-exec on    the model may run up to --max-code-rounds Python blocks per problem (sandbox.py)

A trimmed copy of baseline_multimodal_harness/run_benchmark.benchmark: per-problem answering only. Grading
is the unchanged benchmark grader (eval.grade_exam with run_benchmark.JUDGE_DEFAULTS), imported read-only,
so scores compare with the baseline batches. --judges kimi grades with Kimi K3.1 Pro alone, as the
meta-harness search does (a third of the grading requests); the default is the benchmark's three judges.

Output: data/code_exec_harness/runs/<condition>/<model>/ with batches/<batch_id>/summary.json and
<course>/<exam>/<run_id>/ per exam; <condition> is code_off or code_on_r<rounds>. Nothing is written under
the baseline's folders.

Usage (from the repository root):
  export PYTHONPATH=src
  .venv/bin/python src/code_exec_harness/run.py --model M --code-exec on --dry-run
  .venv/bin/python -u src/code_exec_harness/run.py --benchmark-file data/prepared_solutions/validation_set_v1.txt \\
      --model M --code-exec on --exam-workers 2
  .venv/bin/python src/code_exec_harness/run.py --resume data/code_exec_harness/runs/.../batches/<id> --model M --code-exec on
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import sys
import threading

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swissai import ROOT
from baseline_multimodal_harness import batch_common as common
from baseline_multimodal_harness.baseline_png_harness import ANSWER_SCHEMA, validate_answers
from baseline_multimodal_harness.eval import grade_exam
from baseline_multimodal_harness.eval_helpers.evaluate_exam import (JUDGES, PROMPT_TEMPLATE as JUDGE_PROMPT,
                                                                     RESULT_SCHEMA as GRADE_SCHEMA, judge_settings,
                                                                     number, POINTS_TOLERANCE, same_points)
from baseline_multimodal_harness.models import (KIMI, Settings, add_generation_args, available_models, lower_effort,
                                                 require_known, require_multimodal, settings_from_args)
from baseline_multimodal_harness.output_paths import model_slug
from baseline_multimodal_harness.run_benchmark import (JUDGE_DEFAULTS, comparable, preflight, strict_percentage,
                                                        update_score)

from code_exec_harness import answer, sandbox

OUTPUT_ROOT = ROOT / "data" / "code_exec_harness" / "runs"
JUDGE_SETS = {"all": tuple(JUDGES), "kimi": (KIMI,)}
DEFAULT_ROUNDS = 4


def condition(code_rounds: int) -> str:
    return f"code_on_r{code_rounds}" if code_rounds else "code_off"


def model_root(model: str, code_rounds: int, input_mode: str = "pages") -> Path:
    return OUTPUT_ROOT / condition(code_rounds) / (model_slug(model) + ("" if input_mode == "pages" else f"__{input_mode}"))


def add_code_stats(summary: dict) -> None:
    records = [r for e in summary["exams"] for r in e.get("problem_records", [])]
    summary["code_exec_usage"] = {
        "problems": len(records),
        "problems_with_code": sum(bool(r.get("code_runs")) for r in records),
        "code_runs_total": sum(r.get("code_runs") or 0 for r in records),
    } if records else None


def benchmark(manifest: Path, *, model: str, settings: Settings = Settings(), code_rounds: int = DEFAULT_ROUNDS,
              exec_timeout: float = sandbox.DEFAULT_TIMEOUT, backend: str = "auto", judge_set: str = "all",
              dry_run: bool = False, resume: Path | None = None, answer_workers: int = 4, exam_workers: int = 1,
              input_mode: str = "pages", effort_fallback: bool = True, grade: bool = True,
              retry_failed: bool = True) -> dict:
    if answer_workers < 1 or exam_workers < 1 or code_rounds < 0 or input_mode not in answer.INPUT_MODES:
        raise ValueError("Invalid worker count, code rounds or input mode")
    require_known(model) if input_mode == "text" else require_multimodal(model)
    judges = JUDGE_SETS[judge_set]
    judge = dict(JUDGE_DEFAULTS)
    ids = common.read_manifest(manifest)
    snapshots = preflight(ROOT, ids, "per_problem", input_mode)
    code_exec = answer.code_exec_record(code_rounds, exec_timeout, backend)
    fingerprint = {"mode": "code_exec_harness_v1", "answering": "per_problem", "input": input_mode, "model": model,
                   "code_exec": code_exec, "recovery_policy": answer.POLICY,
                   "fallback_settings": (lambda s: s and s.record(model))(
                       answer.fallback_settings(model, settings) if effort_fallback else None),
                   "settings": settings.record(model), "manifest_ids": ids,
                   "prompt_sha256": common.object_hash(answer.prompt_template(input_mode)),
                   "schema_sha256": common.object_hash(ANSWER_SCHEMA), "exams": snapshots,
                   "judges": {m: judge_settings(m, **{k: v for k, v in judge.items() if k not in {"split", "workers"}}).record(m)
                              for m in judges},
                   "grading_settings": {k: v for k, v in judge.items() if k != "workers"},
                   "judge_prompt_sha256": common.object_hash(JUDGE_PROMPT),
                   "grade_schema_sha256": common.object_hash(GRADE_SCHEMA)}
    if resume:
        summary = json.loads((resume / "summary.json").read_text(encoding="utf-8"))
        if comparable(summary["fingerprint"]) != comparable(fingerprint):
            raise ValueError("Cannot resume: model, inputs, code-exec settings, generation/grading settings, prompt, or schema changed")
        summary["fingerprint"] = fingerprint
        out = resume
    else:
        out = model_root(model, code_rounds, input_mode) / "batches" / common.run_id()
        summary = {"batch_id": out.name, "status": "running", "model": model, "fingerprint": fingerprint,
                   "exams": [{"exam_id": value, "status": "pending", "attempts": []} for value in ids]}
    update_score(summary)
    if dry_run:
        for snapshot in snapshots:
            folder = ROOT / "data/items" / snapshot["exam_id"]
            count = len(json.loads(answer.map_path(folder).read_text(encoding="utf-8"))["problems"])
            print(f"{snapshot['exam_id']}: {count} problem requests -> {model} ({condition(code_rounds)}); "
                  f"grade / {snapshot['max_points']:g} points with {', '.join(judges)}")
        first = snapshots[0]
        folder = ROOT / "data/items" / first["exam_id"]
        references = json.loads(Path(first["solution_path"]).read_text(encoding="utf-8"))["answers"]
        page_map, _ = answer.exam_problems(folder, references, input_mode)
        print("\nCode execution:", json.dumps(code_exec))
        print(f"\nFirst request prompt ({first['exam_id']}, problem {page_map['problems'][0]['problem_id']}):\n")
        print(answer.problem_prompt(page_map["problems"][0], input_mode, code_rounds, exec_timeout))
        return summary
    if model not in available_models(include_text_only=input_mode == "text"):
        raise ValueError(f"Model is not currently available: {model}")
    out.mkdir(parents=True, exist_ok=True)
    common.save_json(out / "summary.json", summary)
    print(f"Batch folder: {out}", flush=True)
    lock = threading.Lock()

    def publish(position: int, entry: dict) -> None:
        with lock:
            summary["exams"][position] = copy.deepcopy(entry)
            update_score(summary)
            add_code_stats(summary)
            common.save_json(out / "summary.json", summary)

    def process(position: int) -> None:
        snapshot = snapshots[position]
        entry = copy.deepcopy(summary["exams"][position])
        value = snapshot["exam_id"]
        folder = ROOT / "data/items" / value
        print(f"Exam {value} — {position + 1}/{len(ids)}", flush=True)
        try:
            if preflight(ROOT, [value], "per_problem", input_mode)[0] != snapshot:
                raise ValueError(f"Inputs changed after preflight: {value}")
            if entry.get("answers_path"):
                result = Path(entry["answers_path"])
                validate_answers(json.loads(result.read_text(encoding="utf-8")), exam_id=value)
                if common.digest(result) != entry["answers_sha256"]:
                    raise ValueError("Saved answer hash mismatch")
                print("  Reusing validated answers", flush=True)
            else:
                run_dir = Path(entry.get("answer_dir") or model_root(model, code_rounds, input_mode) / value / common.run_id())
                entry.update(answer_dir=str(run_dir.resolve()), status="answering")
                publish(position, entry)
                references = json.loads(Path(snapshot["solution_path"]).read_text(encoding="utf-8"))["answers"]
                result = answer.answer_exam(folder, references, run_dir, model=model, settings=settings,
                                            workers=answer_workers, mode=input_mode, effort_fallback=effort_fallback,
                                            code_rounds=code_rounds, exec_timeout=exec_timeout, backend=backend,
                                            retry_failed=retry_failed)
                answered = json.loads(result.with_name("provenance.json").read_text(encoding="utf-8"))
                entry.update(answers_path=str(result.resolve()), answers_sha256=common.digest(result),
                             failed_problems=answered["failed_problems"],
                             unanswered_question_ids=answered["unanswered_question_ids"],
                             fallback_problems=answered["fallback_problems"],
                             fallback_question_ids=answered["fallback_question_ids"],
                             answering=answered["timing"], answer_wall_seconds=answered["wall_seconds"],
                             problem_records=[{k: r.get(k) for k in ("problem_id", "status", "effort", "answer_seconds",
                                                                      "total_seconds", "attempt_count", "code_runs")}
                                              | {"fallback": bool(r.get("fallback"))} for r in answered["problems"]])
            if not grade:
                entry["status"] = "answered"
                return
            grading_dir = result.parent / "grades"
            evaluation_file = grading_dir / "evaluation.json"
            if entry["status"] == "completed":
                if common.digest(evaluation_file) != entry["evaluation_sha256"]:
                    raise ValueError("Saved evaluation hash mismatch")
                report = json.loads(evaluation_file.read_text(encoding="utf-8"))
            else:
                entry["status"] = "grading"
                publish(position, entry)
                report = grade_exam(result, Path(snapshot["solution_path"]), grading_dir, judges=judges, **judge)
            awarded, maximum = number(report["total_awarded_points"]), number(report["total_max_points"])
            if report.get("scope") != "full_exam" or not same_points(maximum, number(snapshot["max_points"])) \
                    or awarded > maximum + POINTS_TOLERANCE:
                raise ValueError("Evaluation must cover the entire exam with valid points")
            percentage = report["percentage"]
            entry.update(status="completed", evaluation_path=str(evaluation_file.resolve()),
                         evaluation_sha256=common.digest(evaluation_file), awarded_points=float(awarded),
                         max_points=float(maximum), percentage=percentage, provisional=report.get("provisional", False),
                         per_judge_percentage={m: r["percentage"] for m, r in report["per_judge"].items()},
                         judge_disagreement_flag=report["judge_disagreement_flag"],
                         mc_exact_match=report.get("mc_exact_match") and {
                             k: report["mc_exact_match"][k] for k in ("awarded_points", "max_points", "items", "per_judge")},
                         percentage_mc_exact=report.get("percentage_mc_exact", percentage),
                         percentage_strict=strict_percentage(report, entry.get("fallback_question_ids", []), maximum),
                         exam_percentage_difference=report["agreement"]["exam_percentage_difference"])
            entry.pop("error_type", None)
            common.save_json(result.parent / "exam_result.json", {**entry, "model": model, "batch_id": summary["batch_id"],
                                                                   "code_exec": code_exec})
            print(f"  {value}: {awarded:g} / {maximum:g} points = {percentage:.2f}%", flush=True)
        except KeyboardInterrupt:
            entry["status"] = "interrupted"
            summary["status"] = "interrupted"
            raise
        except Exception as exc:
            entry.update(status="failed", error_type=type(exc).__name__)
            print(f"  {value}: failed: {type(exc).__name__}: {str(exc)[:200]}; continuing", flush=True)
        finally:
            publish(position, entry)

    with ThreadPoolExecutor(max(1, min(exam_workers, len(snapshots)))) as pool:
        list(pool.map(process, range(len(snapshots))))
    done = {"completed"} if grade else {"completed", "answered"}
    summary["status"] = "completed" if all(e["status"] in done for e in summary["exams"]) else "failed"
    update_score(summary)
    add_code_stats(summary)
    common.save_json(out / "summary.json", summary)
    if summary["benchmark_score_percent"] is not None:
        print(f"Benchmark score ({condition(code_rounds)}): {summary['benchmark_score_percent']:.2f}% "
              f"(mean of {len(ids)} exam percentages, judges: {', '.join(judges)})")
    elif summary["completed_exam_average_percent"] is not None:
        print(f"Partial: {summary['completed_exam_average_percent']:.2f}% over {summary['scored_exam_count']} graded exams")
    if summary.get("code_exec_usage"):
        u = summary["code_exec_usage"]
        print(f"Code: {u['problems_with_code']}/{u['problems']} problems ran code, {u['code_runs_total']} runs in total")
    print(f"Batch {summary['status']}; summary: {out / 'summary.json'}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark-file", type=Path, default=ROOT / "data/prepared_solutions/validation_set_v1.txt")
    parser.add_argument("--model", required=True)
    parser.add_argument("--code-exec", choices=["on", "off"], required=True)
    parser.add_argument("--max-code-rounds", type=int, default=DEFAULT_ROUNDS,
                        help=f"Code runs allowed per problem attempt with --code-exec on (default {DEFAULT_ROUNDS})")
    parser.add_argument("--exec-timeout", type=float, default=sandbox.DEFAULT_TIMEOUT, help="Seconds per code run")
    parser.add_argument("--sandbox", choices=["auto", "bwrap", "audit"], default="auto",
                        help="auto: bwrap where it works, else the audit-hook backend (see sandbox.py)")
    parser.add_argument("--judges", choices=sorted(JUDGE_SETS), default="all",
                        help="all: the benchmark's three judges (default); kimi: Kimi K3.1 Pro alone")
    parser.add_argument("--no-grade", action="store_true", help="Answer only")
    parser.add_argument("--dry-run", action="store_true", help="Local preflight and the first prompt; no requests")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--answer-workers", type=int, default=4)
    parser.add_argument("--exam-workers", type=int, default=1)
    parser.add_argument("--input", choices=list(answer.INPUT_MODES), default="pages")
    parser.add_argument("--no-effort-fallback", action="store_true")
    add_generation_args(parser)
    args = parser.parse_args()
    rounds = args.max_code_rounds if args.code_exec == "on" else 0
    if args.code_exec == "on" and rounds < 1:
        parser.error("--max-code-rounds must be at least 1 with --code-exec on")
    result = benchmark(args.benchmark_file.resolve(), model=args.model, settings=settings_from_args(args),
                       code_rounds=rounds, exec_timeout=args.exec_timeout, backend=args.sandbox,
                       judge_set=args.judges, dry_run=args.dry_run,
                       resume=args.resume.resolve() if args.resume else None, answer_workers=args.answer_workers,
                       exam_workers=args.exam_workers, input_mode=args.input,
                       effort_fallback=not args.no_effort_fallback, grade=not args.no_grade)
    return int(result["status"] == "failed")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        raise SystemExit("Stopped; resume with --resume and the printed batch folder.")
    except Exception as exc:
        raise SystemExit(f"Failed: {type(exc).__name__}" + (f": {exc}" if isinstance(exc, (ValueError, OSError, RuntimeError)) else ""))
