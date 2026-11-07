"""Answer and grade prepared exams; report the mean exam percentage as the benchmark.

Use --benchmark-file data/prepared_solutions/benchmark_exams.txt --model MODEL_ID.
--dry-run is entirely local; --list-models makes only a catalogue request.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from decimal import Decimal
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swissai import ROOT
from baseline_multimodal_harness import batch_common as common
from baseline_multimodal_harness.baseline_png_harness import ANSWER_SCHEMA, PROMPT, exam_pages, run_pngs, validate_answers
from baseline_multimodal_harness.models import Settings, add_generation_args, available_models, effort_arg, require_multimodal, settings_from_args
from baseline_multimodal_harness.output_paths import model_root, exam_runs
from baseline_multimodal_harness.eval import grade_exam
from baseline_multimodal_harness.eval_helpers.evaluate_exam import JUDGE_EFFORT, JUDGES, PROMPT_TEMPLATE as JUDGE_PROMPT, RESULT_SCHEMA as GRADE_SCHEMA, judge_settings, number
from baseline_multimodal_harness import rubrics


def preflight(root: Path, ids: list[str]) -> list[dict]:
    """Validate the entire benchmark and capture immutable identities before inference."""
    snapshots = []
    for value in ids:
        path = common.prepared_path(root, value)
        data = json.loads(path.read_text(encoding="utf-8"))
        common.validate_prepared(data, exam_id=value)
        provenance_path = path.with_name("provenance.json")
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        if provenance.get("status") != "completed" or provenance.get("answers_sha256") != common.digest(path):
            raise ValueError(f"Prepared solution hash/status mismatch: {value}")
        maximum = sum((number(a["max_points"]) for a in data["answers"]), Decimal(0))
        if maximum <= 0:
            raise ValueError(f"Exam must have positive maximum points: {value}")
        folder = root / "data/items" / value
        record = common.verify_render(folder, "exam")
        if record != provenance["renders"]["exam"]:
            raise ValueError(f"Exam pages do not match the prepared source: {value}")
        judged = {}
        for judge in JUDGES:
            rubric = rubrics.rubric_path(path, judge)
            if (rubric.parent / "human_review.json").exists():
                raise ValueError(f"Rubric for {judge} is flagged for human review: {value}")
            try:
                rubrics.load_rubric(rubric, path, exam_id=value)
            except OSError:
                raise ValueError(f"Missing rubric for {judge}; run derive_rubrics.py: {value}") from None
            judged[judge] = {"rubric_path": str(rubric.resolve()), "rubric_sha256": common.digest(rubric)}
        snapshots.append({"exam_id": value, "solution_path": str(path.resolve()), "rubrics": judged,
                          "solution_sha256": common.digest(path),
                          "preparation_provenance_sha256": common.digest(provenance_path),
                          "exam_render": record, "max_points": float(maximum)})
    if not snapshots:
        raise ValueError("Benchmark manifest contains no exams")
    return snapshots


from baseline_multimodal_harness.recovery import RECOVERY_POLICY, run_with_recovery

JUDGE_DEFAULTS = {"glm_reasoning_effort": JUDGE_EFFORT["glm"], "deepseek_reasoning_effort": JUDGE_EFFORT["deepseek"],
                  "max_tokens": 65536, "timeout": 180, "max_seconds": 880, "split": True, "workers": 4}
NOT_FINGERPRINTED = {"workers"}  # parallelism does not change grades; resume may use another value


def update_score(summary: dict) -> None:
    completed = [e for e in summary["exams"] if e["status"] == "completed"]
    values = [Decimal(str(e["percentage"])) for e in completed]
    partial = float(sum(values) / len(values)) if values else None
    summary.update(aggregation="arithmetic_mean_of_exam_percentages", exam_count=len(summary["exams"]),
                   scored_exam_count=len(completed), completed_exam_average_percent=partial,
                   benchmark_score_percent=partial if len(completed) == len(summary["exams"]) else None,
                   provisional=any(e.get("provisional", False) for e in completed),
                   judge_disagreement_exams=[e["exam_id"] for e in completed if e.get("judge_disagreement_flag")])
    full = len(completed) == len(summary["exams"])
    summary["per_judge_benchmark_score_percent"] = {
        judge: float(sum(Decimal(str(e["per_judge_percentage"][judge])) for e in completed) / len(completed))
        for judge in JUDGES} if full and completed and all("per_judge_percentage" in e for e in completed) else None


def benchmark(manifest: Path, *, model: str, settings: Settings = Settings(), root: Path = ROOT,
              dry_run: bool = False, resume: Path | None = None, grading_settings: dict | None = None) -> dict:
    require_multimodal(model)
    judge = {**JUDGE_DEFAULTS, **(grading_settings or {})}
    if set(judge) != set(JUDGE_DEFAULTS) or judge["glm_reasoning_effort"] not in {"low", "high", "max"}:
        raise ValueError("Invalid judge settings")
    if any(not number(judge[k]) > 0 for k in ("max_tokens", "timeout", "max_seconds", "workers")):
        raise ValueError("Judge token/time budgets must be positive")
    ids = common.read_manifest(manifest)
    snapshots = preflight(root, ids)
    fingerprint = {"mode": "scored_multimodal_batch_v4_two_judges", "model": model, "recovery_policy": RECOVERY_POLICY,
                   "settings": settings.record(model), "manifest_ids": ids,
                   "prompt_sha256": common.object_hash(PROMPT),
                   "schema_sha256": common.object_hash(ANSWER_SCHEMA), "exams": snapshots,
                   "judges": {m: judge_settings(m, **{k: v for k, v in judge.items() if k not in {"split", *NOT_FINGERPRINTED}}).record(m) for m in JUDGES},
                   "grading_settings": {k: v for k, v in judge.items() if k not in NOT_FINGERPRINTED},
                   "judge_prompt_sha256": common.object_hash(JUDGE_PROMPT),
                   "grade_schema_sha256": common.object_hash(GRADE_SCHEMA)}
    if resume:
        summary = json.loads((resume / "summary.json").read_text(encoding="utf-8"))
        if summary["fingerprint"] != fingerprint:
            raise ValueError("Cannot resume: model, inputs, generation/grading settings, prompt, or schema changed")
        out = resume
    else:
        out = model_root(root, model) / "batches" / common.run_id()
        summary = {"batch_id": out.name, "status": "running", "model": model, "fingerprint": fingerprint,
                   "exams": [{"exam_id": value, "status": "pending", "attempts": []} for value in ids]}
    update_score(summary)
    if dry_run:
        for snapshot in snapshots:
            print(f"{snapshot['exam_id']}: {snapshot['exam_render']['page_count']} ordered exam PNGs -> {model}; "
                  f"grade / {snapshot['max_points']:g} points with {', '.join(JUDGES)}")
        print("Local preflight passed; live model availability will be checked before inference.")
        print(json.dumps({"fingerprint": fingerprint, "prompt": PROMPT}, indent=2, ensure_ascii=False))
        return summary
    if model not in available_models():
        raise ValueError(f"Model is not currently available: {model}")
    out.mkdir(parents=True, exist_ok=True)
    summary["status"] = "running"
    common.save_json(out / "summary.json", summary)
    print(f"Batch folder: {out}", flush=True)
    for index, (snapshot, entry) in enumerate(zip(snapshots, summary["exams"]), 1):
        value = snapshot["exam_id"]
        folder = root / "data/items" / value
        print(f"Exam {value} — {index}/{len(ids)}", flush=True)
        try:
            if preflight(root, [value])[0] != snapshot:
                raise ValueError(f"Inputs changed after preflight: {value}")
            if entry.get("answers_path"):
                result = Path(entry["answers_path"])
                validate_answers(json.loads(result.read_text(encoding="utf-8")), exam_id=value)
                provenance = json.loads(result.with_name("provenance.json").read_text(encoding="utf-8"))
                if common.digest(result) != entry["answers_sha256"] or provenance["status"] != "completed":
                    raise ValueError("Saved answer hash/status mismatch")
                print("  Reusing validated answers", flush=True)
            else:
                def record_attempt(attempt):
                    entry['attempts'].append(str(attempt.resolve()))
                    entry['status'] = 'answering'
                    common.save_json(out / 'summary.json', summary)
                result = run_with_recovery(
                    lambda attempt, prompt: run_pngs(folder, exam_pages(folder), attempt,
                                                     model=model, settings=settings, prompt=prompt),
                    lambda: exam_runs(root, model, value) / common.run_id(),
                    references=json.loads(Path(snapshot['solution_path']).read_text(encoding='utf-8'))['answers'],
                    record_attempt=record_attempt,
                    read_json=lambda path: json.loads(path.read_text(encoding='utf-8')),
                    write_json=common.save_json, base_prompt=PROMPT)
                entry.update(answers_path=str(result.resolve()), answers_sha256=common.digest(result))
            if preflight(root, [value])[0] != snapshot:
                raise ValueError("Inputs changed during inference")
            grading_dir = result.parent / "grades"
            evaluation_file = grading_dir / "evaluation.json"
            if entry["status"] == "completed":
                if common.digest(evaluation_file) != entry["evaluation_sha256"]:
                    raise ValueError("Saved evaluation hash mismatch")
                report = json.loads(evaluation_file.read_text(encoding="utf-8"))
            else:
                entry["status"] = "grading"
                common.save_json(out / "summary.json", summary)
                report = grade_exam(result, Path(snapshot["solution_path"]), grading_dir, **judge)
            awarded, maximum = number(report["total_awarded_points"]), number(report["total_max_points"])
            if report.get("scope") != "full_exam" or maximum != number(snapshot["max_points"]) or awarded > maximum:
                raise ValueError("Evaluation must cover the entire exam with valid points")
            if preflight(root, [value])[0] != snapshot:
                raise ValueError("Prepared solutions changed during grading")
            percentage = report["percentage"]
            entry.update(status="completed", evaluation_path=str(evaluation_file.resolve()),
                         evaluation_sha256=common.digest(evaluation_file), awarded_points=float(awarded),
                         max_points=float(maximum), percentage=percentage, provisional=report.get("provisional", False),
                         per_judge_percentage={m: r["percentage"] for m, r in report["per_judge"].items()},
                         judge_disagreement_flag=report["judge_disagreement_flag"],
                         exam_percentage_difference=report["agreement"]["exam_percentage_difference"])
            entry.pop("error_type", None)
            common.save_json(result.parent / "exam_result.json", {**entry, "model": model, "batch_id": summary["batch_id"]})
            print(f"  {awarded:g} / {maximum:g} points = {percentage:.2f}%", flush=True)
        except KeyboardInterrupt:
            entry["status"] = "interrupted"
            summary["status"] = "interrupted"
            update_score(summary)
            common.save_json(out / "summary.json", summary)
            raise
        except Exception as exc:
            entry.update(status="failed", error_type=type(exc).__name__)
            print(f"  Failed: {type(exc).__name__}; continuing", flush=True)
        finally:
            update_score(summary)
            common.save_json(out / "summary.json", summary)
    summary["status"] = "completed" if all(e["status"] == "completed" for e in summary["exams"]) else "failed"
    update_score(summary)
    common.save_json(out / "summary.json", summary)
    if summary["benchmark_score_percent"] is not None:
        print(f"Benchmark score: {summary['benchmark_score_percent']:.2f}% (mean of {len(ids)} exam percentages, "
              f"each the mean of {len(JUDGES)} judges)")
        for judge, score in (summary["per_judge_benchmark_score_percent"] or {}).items():
            print(f"  {judge}: {score:.2f}%")
        if summary["judge_disagreement_exams"]:
            print(f"  Judges disagree (> threshold) on: {summary['judge_disagreement_exams']}")
    else:
        print("Benchmark incomplete: no final score until all exams have been graded.")
    print(f"Batch {summary['status']}; summary: {out / 'summary.json'}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-file", type=Path, default=ROOT / "data/prepared_solutions/benchmark_exams.txt")
    parser.add_argument("--model")
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--judge-reasoning-effort", choices=["low", "high", "max"], default=JUDGE_EFFORT["glm"],
                        help="GLM 5.3 judge (default low; high/max exceed the ~900 s limit on a whole exam)")
    parser.add_argument("--judge-deepseek-reasoning-effort", type=effort_arg, default=JUDGE_EFFORT["deepseek"],
                        help="DeepSeek judge (default max): low/high/xhigh/max or an integer 1-100")
    parser.add_argument("--judge-whole-exam", action="store_true",
                        help="One judge request per exam instead of one per problem")
    parser.add_argument("--judge-workers", type=int, default=4,
                        help="Parallel problem requests per judge; both judges run in parallel (default 4, i.e. up to 8 requests)")
    parser.add_argument("--judge-max-tokens", type=int, default=65536)
    parser.add_argument("--judge-timeout", type=float, default=180)
    parser.add_argument("--judge-max-seconds", type=float, default=880)
    add_generation_args(parser)
    args = parser.parse_args()
    if args.list_models:
        print("\n".join(available_models()))
        return 0
    if not args.model:
        parser.error("--model is required (use --list-models to see eligible live deployments)")
    result = benchmark(args.benchmark_file.resolve(), model=args.model, settings=settings_from_args(args),
                       dry_run=args.dry_run, resume=args.resume.resolve() if args.resume else None,
                       grading_settings={"glm_reasoning_effort": args.judge_reasoning_effort,
                                         "deepseek_reasoning_effort": args.judge_deepseek_reasoning_effort,
                                         "split": not args.judge_whole_exam, "workers": args.judge_workers,
                                         "max_tokens": args.judge_max_tokens, "timeout": args.judge_timeout,
                                         "max_seconds": args.judge_max_seconds})
    return int(result["status"] == "failed")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        raise SystemExit("Benchmark stopped; resume using the printed batch folder.")
    except Exception as exc:
        raise SystemExit(f"Benchmark failed: {type(exc).__name__}" + (f": {exc}" if isinstance(exc, (ValueError, OSError)) else ""))
