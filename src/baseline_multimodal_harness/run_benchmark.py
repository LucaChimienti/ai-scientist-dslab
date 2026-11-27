"""Answer and grade prepared exams; report the mean exam percentage as the benchmark.

Use --benchmark-file data/prepared_solutions/benchmark_exams.txt --model MODEL_ID.
--dry-run is entirely local; --list-models makes only a catalogue request.
Answers one problem per request (per_problem.py; default) or the whole exam in one request
(--whole-exam-answers, the original baseline). --input chooses what a per-problem request shows:
pages (page images, default) or text (the dataset transcription with figure descriptions; text-only
models allowed). text+figures was dropped on 2026-11-14.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
from decimal import Decimal
import sys
import threading

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swissai import ROOT
from baseline_multimodal_harness import batch_common as common
from baseline_multimodal_harness.baseline_png_harness import ANSWER_SCHEMA, PROMPT, exam_pages, run_pngs, validate_answers
from baseline_multimodal_harness.models import (Settings, add_generation_args, available_models, effort_arg,
                                                 lower_effort, require_known, require_multimodal, settings_from_args)
from baseline_multimodal_harness.output_paths import model_root, exam_runs
from baseline_multimodal_harness.eval import grade_exam
from baseline_multimodal_harness.eval_helpers.evaluate_exam import JUDGE_EFFORT, JUDGES, PROMPT_TEMPLATE as JUDGE_PROMPT, RESULT_SCHEMA as GRADE_SCHEMA, judge_settings, number, POINTS_TOLERANCE, same_points
from baseline_multimodal_harness import per_problem, rubrics

ANSWERING = ("per_problem", "whole_exam")


def preflight(root: Path, ids: list[str], answering: str = "per_problem", input_mode: str = "pages") -> list[dict]:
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
        snapshot = {"exam_id": value, "solution_path": str(path.resolve()), "rubrics": judged,
                    "solution_sha256": common.digest(path),
                    "preparation_provenance_sha256": common.digest(provenance_path),
                    "exam_render": record, "max_points": float(maximum)}
        if answering == "per_problem":
            try:
                per_problem.load_map(folder, data["answers"], input_mode)
            except OSError:
                raise ValueError(f"Missing page map; run prepare_from_dataset.py or use --whole-exam-answers: {value}") from None
            snapshot["problem_pages_sha256"] = common.digest(per_problem.map_path(folder))
        snapshots.append(snapshot)
    if not snapshots:
        raise ValueError("Benchmark manifest contains no exams")
    return snapshots


from baseline_multimodal_harness.recovery import RECOVERY_POLICY, run_with_recovery

JUDGE_DEFAULTS = {"glm_reasoning_effort": JUDGE_EFFORT["glm"], "deepseek_reasoning_effort": JUDGE_EFFORT["deepseek"],
                  "gpt_oss_reasoning_effort": JUDGE_EFFORT["gpt_oss"],
                  "max_tokens": 65536, "timeout": 180, "max_seconds": 880, "split": True, "workers": 4}
NOT_FINGERPRINTED = {"workers"}  # parallelism does not change grades; resume may use another value


def update_score(summary: dict) -> None:
    # The judges this batch was graded with (older batches, and runs imported from them, had two).
    judges = list(summary.get("fingerprint", {}).get("judges") or JUDGES)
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
        for judge in judges} if full and completed and all("per_judge_percentage" in e for e in completed) else None
    # Judge-free MC baseline: exact-match MC points over the exams that have MC items, and how often
    # each judge awards exactly the exact-match points. Exams graded before this existed are skipped.
    with_mc = [e for e in completed if e.get("mc_exact_match")]
    items = sum(e["mc_exact_match"]["items"] for e in with_mc)
    awarded = sum(Decimal(str(e["mc_exact_match"]["awarded_points"])) for e in with_mc)
    maximum = sum(Decimal(str(e["mc_exact_match"]["max_points"])) for e in with_mc)
    summary["mc_exact_match"] = {
        "exams": len(with_mc), "items": items, "awarded_points": float(awarded), "max_points": float(maximum),
        "percentage": float(awarded / maximum * 100) if maximum else None,
        "per_judge": {judge: {
            "mc_awarded_points": sum(e["mc_exact_match"]["per_judge"][judge]["mc_awarded_points"] for e in with_mc),
            "item_agreement_rate": sum(e["mc_exact_match"]["per_judge"][judge]["agreeing_items"] for e in with_mc) / items}
            for judge in judges} if items else {}}
    summary["benchmark_score_mc_exact_percent"] = float(
        sum(Decimal(str(e["percentage_mc_exact"])) for e in completed) / len(completed)) \
        if full and completed and all("percentage_mc_exact" in e for e in completed) else None
    # Per-problem answering: answer times, fallbacks to low effort, unanswered problems, and the
    # strict score (problems answered only at fallback effort counted as 0).
    records = [r for e in summary["exams"] for r in e.get("problem_records", [])]
    summary["answering"] = {**per_problem.timing_summary(records),
                            "fallback_rate": sum(bool(r.get("fallback")) for r in records) / len(records)} if records else None
    summary["benchmark_score_strict_percent"] = float(
        sum(Decimal(str(e["percentage_strict"])) for e in completed) / len(completed)) \
        if full and completed and all("percentage_strict" in e for e in completed) else None


def comparable(fingerprint: dict) -> dict:
    """The fingerprint without the retry waits, which only change how long a batch waits on rate limits."""
    policy = {k: v for k, v in fingerprint.get("recovery_policy", {}).items() if k != "transient_waits"}
    return {**fingerprint, "recovery_policy": policy}


def strict_percentage(report: dict, fallback_ids: list[str], maximum: Decimal) -> float:
    """Exam percentage with the parts answered only at fallback effort counted as 0 (mean over judges)."""
    if not fallback_ids:
        return report["percentage"]
    ids, removed = set(fallback_ids), Decimal(0)
    for judge in report["per_judge"].values():
        grades = json.loads(Path(judge["evaluation_path"]).read_text(encoding="utf-8"))["grades"]
        removed += sum((number(g["awarded_points"]) for g in grades if g["rubric_item"] in ids), Decimal(0))
    return report["percentage"] - float(removed / len(report["per_judge"]) / maximum * 100)


def benchmark(manifest: Path, *, model: str, settings: Settings = Settings(), root: Path = ROOT,
              dry_run: bool = False, resume: Path | None = None, grading_settings: dict | None = None,
              answering: str = "per_problem", answer_workers: int = 4, input_mode: str = "pages",
              effort_fallback: bool = True, exam_workers: int = 1, run_set: str | None = None) -> dict:
    if answering not in ANSWERING or answer_workers < 1 or input_mode not in per_problem.INPUT_MODES:
        raise ValueError("Invalid answering mode, input mode or worker count")
    if answering == "whole_exam" and input_mode != "pages":
        raise ValueError("Whole-exam answering reads page images only")
    require_known(model) if input_mode == "text" else require_multimodal(model)
    judge = {**JUDGE_DEFAULTS, **(grading_settings or {})}
    if set(judge) != set(JUDGE_DEFAULTS) or judge["glm_reasoning_effort"] not in {"low", "high", "max"} \
            or judge["gpt_oss_reasoning_effort"] not in {"low", "medium", "high"}:
        raise ValueError("Invalid judge settings")
    if any(not number(judge[k]) > 0 for k in ("max_tokens", "timeout", "max_seconds", "workers")):
        raise ValueError("Judge token/time budgets must be positive")
    ids = common.read_manifest(manifest)
    snapshots = preflight(root, ids, answering, input_mode)
    whole = answering == "whole_exam"
    fingerprint = {"mode": "scored_multimodal_batch_v6_three_judges", "answering": answering, "model": model,
                   **({"input": input_mode} if input_mode != "pages" else {}),  # page batches keep their v5 fingerprint
                   "recovery_policy": RECOVERY_POLICY if whole else per_problem.POLICY,
                   **({"excluded_pages": per_problem.POLICY["excluded_pages"]} if whole else {}),  # in POLICY otherwise
                   **({} if whole else {"fallback_settings": (lambda s: s and s.record(model))(
                       lower_effort(model, settings) if effort_fallback else None)}),
                   "settings": settings.record(model), "manifest_ids": ids,
                   "prompt_sha256": common.object_hash(PROMPT if whole else per_problem.prompt_template(input_mode)),
                   "schema_sha256": common.object_hash(ANSWER_SCHEMA), "exams": snapshots,
                   "judges": {m: judge_settings(m, **{k: v for k, v in judge.items() if k not in {"split", *NOT_FINGERPRINTED}}).record(m) for m in JUDGES},
                   "grading_settings": {k: v for k, v in judge.items() if k not in NOT_FINGERPRINTED},
                   "judge_prompt_sha256": common.object_hash(JUDGE_PROMPT),
                   "grade_schema_sha256": common.object_hash(GRADE_SCHEMA)}
    if resume:
        summary = json.loads((resume / "summary.json").read_text(encoding="utf-8"))
        if comparable(summary["fingerprint"]) != comparable(fingerprint):
            raise ValueError("Cannot resume: model, inputs, generation/grading settings, prompt, or schema changed")
        if summary["fingerprint"] != fingerprint:  # only retry waits differ: they cannot change a score
            summary.setdefault("fingerprint_updates", []).append(
                {"utc": common.run_id(), "field": "recovery_policy.transient_waits",
                 "from": summary["fingerprint"]["recovery_policy"].get("transient_waits"),
                 "to": fingerprint["recovery_policy"].get("transient_waits")})
            summary["fingerprint"] = fingerprint
        out = resume
    else:
        out = model_root(root, model, input_mode, run_set) / "batches" / common.run_id()
        summary = {"batch_id": out.name, "status": "running", "model": model, "fingerprint": fingerprint,
                   "exams": [{"exam_id": value, "status": "pending", "attempts": []} for value in ids]}
    update_score(summary)
    if dry_run:
        for snapshot in snapshots:
            folder = root / "data/items" / snapshot["exam_id"]
            requests = (f"{snapshot['exam_render']['page_count']} ordered exam PNGs" if whole else
                        f"{len(json.loads(per_problem.map_path(folder).read_text(encoding='utf-8'))['problems'])} problem requests")
            print(f"{snapshot['exam_id']}: {requests} -> {model}; "
                  f"grade / {snapshot['max_points']:g} points with {', '.join(JUDGES)}")
        print("Local preflight passed; live model availability will be checked before inference.")
        print(json.dumps({"fingerprint": fingerprint, "prompt": PROMPT if whole else per_problem.prompt_template(input_mode)},
                         indent=2, ensure_ascii=False))
        return summary
    if model not in available_models(include_text_only=input_mode == "text"):
        raise ValueError(f"Model is not currently available: {model}")
    out.mkdir(parents=True, exist_ok=True)
    summary["status"] = "running"
    common.save_json(out / "summary.json", summary)
    print(f"Batch folder: {out}", flush=True)
    # Exams run `exam_workers` at a time. Each works on its own copy of its summary entry and
    # publishes it under a lock, so the summary is never written while another exam changes it.
    lock = threading.Lock()

    def publish(position: int, entry: dict) -> None:
        with lock:
            summary["exams"][position] = copy.deepcopy(entry)
            update_score(summary)
            common.save_json(out / "summary.json", summary)

    def process(position: int) -> None:
        index, snapshot = position + 1, snapshots[position]
        entry = copy.deepcopy(summary["exams"][position])
        value = snapshot["exam_id"]
        folder = root / "data/items" / value
        print(f"Exam {value} — {index}/{len(ids)}", flush=True)
        try:
            if preflight(root, [value], answering, input_mode)[0] != snapshot:
                raise ValueError(f"Inputs changed after preflight: {value}")
            if entry.get("answers_path"):
                result = Path(entry["answers_path"])
                validate_answers(json.loads(result.read_text(encoding="utf-8")), exam_id=value)
                provenance = json.loads(result.with_name("provenance.json").read_text(encoding="utf-8"))
                if common.digest(result) != entry["answers_sha256"] or provenance["status"] != "completed":
                    raise ValueError("Saved answer hash/status mismatch")
                print("  Reusing validated answers", flush=True)
            elif not whole:
                run_dir = Path(entry.get("answer_dir") or exam_runs(root, model, value, input_mode, run_set) / common.run_id())
                entry.update(answer_dir=str(run_dir.resolve()), status="answering")
                publish(position, entry)
                references = json.loads(Path(snapshot["solution_path"]).read_text(encoding="utf-8"))["answers"]
                result = per_problem.answer_exam(folder, references, run_dir, model=model, settings=settings,
                                                 workers=answer_workers, mode=input_mode, effort_fallback=effort_fallback)
                answered = json.loads(result.with_name("provenance.json").read_text(encoding="utf-8"))
                entry.update(answers_path=str(result.resolve()), answers_sha256=common.digest(result),
                             failed_problems=answered["failed_problems"],
                             unanswered_question_ids=answered["unanswered_question_ids"],
                             fallback_problems=answered["fallback_problems"],
                             fallback_question_ids=answered["fallback_question_ids"],
                             answering=answered["timing"], answer_wall_seconds=answered["wall_seconds"],
                             problem_records=[{k: r.get(k) for k in ("problem_id", "status", "effort", "answer_seconds",
                                                                      "total_seconds", "attempt_count")}
                                              | {"fallback": bool(r.get("fallback"))} for r in answered["problems"]])
            else:
                def record_attempt(attempt):
                    entry['attempts'].append(str(attempt.resolve()))
                    entry['status'] = 'answering'
                    publish(position, entry)
                result = run_with_recovery(
                    lambda attempt, prompt: run_pngs(folder, per_problem.model_pages(value, exam_pages(folder)), attempt,
                                                     model=model, settings=settings, prompt=prompt),
                    lambda: exam_runs(root, model, value, run_set=run_set) / common.run_id(),
                    references=json.loads(Path(snapshot['solution_path']).read_text(encoding='utf-8'))['answers'],
                    record_attempt=record_attempt,
                    read_json=lambda path: json.loads(path.read_text(encoding='utf-8')),
                    write_json=common.save_json, base_prompt=PROMPT)
                entry.update(answers_path=str(result.resolve()), answers_sha256=common.digest(result))
            if preflight(root, [value], answering, input_mode)[0] != snapshot:
                raise ValueError("Inputs changed during inference")
            grading_dir = result.parent / "grades"
            evaluation_file = grading_dir / "evaluation.json"
            if entry["status"] == "completed":
                if common.digest(evaluation_file) != entry["evaluation_sha256"]:
                    raise ValueError("Saved evaluation hash mismatch")
                report = json.loads(evaluation_file.read_text(encoding="utf-8"))
            else:
                entry["status"] = "grading"
                publish(position, entry)
                report = grade_exam(result, Path(snapshot["solution_path"]), grading_dir, **judge)
            awarded, maximum = number(report["total_awarded_points"]), number(report["total_max_points"])
            if report.get("scope") != "full_exam" or not same_points(maximum, number(snapshot["max_points"])) \
                    or awarded > maximum + POINTS_TOLERANCE:
                raise ValueError("Evaluation must cover the entire exam with valid points")
            if preflight(root, [value], answering, input_mode)[0] != snapshot:
                raise ValueError("Prepared solutions changed during grading")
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
            common.save_json(result.parent / "exam_result.json", {**entry, "model": model, "batch_id": summary["batch_id"]})
            print(f"  {awarded:g} / {maximum:g} points = {percentage:.2f}%", flush=True)
        except KeyboardInterrupt:
            entry["status"] = "interrupted"
            summary["status"] = "interrupted"
            publish(position, entry)
            raise
        except Exception as exc:
            entry.update(status="failed", error_type=type(exc).__name__)
            print(f"  Failed: {type(exc).__name__}; continuing", flush=True)
        finally:
            publish(position, entry)

    with ThreadPoolExecutor(max(1, min(exam_workers, len(snapshots)))) as pool:
        list(pool.map(process, range(len(snapshots))))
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
        exact = summary["mc_exact_match"]
        if exact["items"]:
            print(f"  MC exact match (judge-free): {exact['awarded_points']:g} / {exact['max_points']:g} points "
                  f"({exact['percentage']:.2f}%) on {exact['items']} items in {exact['exams']} exams")
            for judge, row in exact["per_judge"].items():
                print(f"    {judge}: {row['mc_awarded_points']:g} MC points, {row['item_agreement_rate']:.1%} of items agree")
        if summary["benchmark_score_mc_exact_percent"] is not None:
            print(f"  Score with MC by exact match: {summary['benchmark_score_mc_exact_percent']:.2f}%")
        if summary["benchmark_score_strict_percent"] is not None:
            print(f"  Strict score (fallback-effort problems as 0): {summary['benchmark_score_strict_percent']:.2f}%")
    else:
        print("Benchmark incomplete: no final score until all exams have been graded.")
    if summary["answering"]:
        a = summary["answering"]
        print(f"Answering: {a['answered']}/{a['problems']} problems answered, {a['fallback']} fell back to low effort "
              f"({a['fallback_rate']:.1%}, {a['fallback_answered']} answered there), {a['unanswered']} unanswered; "
              f"seconds per answered problem: median {a['answer_seconds_median'] or 0:.0f}, "
              f"p90 {a['answer_seconds_p90'] or 0:.0f}, max {a['answer_seconds_max'] or 0:.0f}")
    print(f"Batch {summary['status']}; summary: {out / 'summary.json'}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-file", type=Path, default=ROOT / "data/prepared_solutions/benchmark_exams.txt")
    parser.add_argument("--model")
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--whole-exam-answers", action="store_true",
                        help="Answer each exam in one request with all pages (original baseline) instead of per problem")
    parser.add_argument("--answer-workers", type=int, default=4, help="Problems answered in parallel (default 4)")
    parser.add_argument("--exam-workers", type=int, default=1,
                        help="Exams processed at the same time (default 1); does not change scores")
    parser.add_argument("--output-set", metavar="NAME",
                        help="Write runs and the batch summary under data/benchmark_sets/NAME/ (same layout) instead of "
                             "data/mulidmodal_hanress_benchmark/, e.g. validation_set_v1")
    parser.add_argument("--no-effort-fallback", action="store_true",
                        help="Do not retry a problem at reasoning effort low after a time or token limit")
    parser.add_argument("--input", choices=["pages", "text"], default="pages",
                        help="What each problem request shows: page images or the transcribed text")
    parser.add_argument("--judge-reasoning-effort", choices=["low", "high", "max"], default=JUDGE_EFFORT["glm"],
                        help="GLM 5.3 judge (default low; high/max exceed the ~900 s limit on a whole exam)")
    parser.add_argument("--judge-deepseek-reasoning-effort", type=effort_arg, default=JUDGE_EFFORT["deepseek"],
                        help="DeepSeek judge (default max): low/high/xhigh/max or an integer 1-100")
    parser.add_argument("--judge-gpt-oss-reasoning-effort", choices=["low", "medium", "high"],
                        default=JUDGE_EFFORT["gpt_oss"], help="gpt-oss-120b judge (default high)")
    parser.add_argument("--judge-whole-exam", action="store_true",
                        help="One judge request per exam instead of one per problem")
    parser.add_argument("--judge-workers", type=int, default=4,
                        help="Parallel problem requests per judge; the three judges run in parallel (default 4, i.e. up to 12 requests)")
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
                       answering="whole_exam" if args.whole_exam_answers else "per_problem",
                       answer_workers=args.answer_workers, input_mode=args.input,
                       effort_fallback=not args.no_effort_fallback,
                       exam_workers=args.exam_workers, run_set=args.output_set,
                       grading_settings={"glm_reasoning_effort": args.judge_reasoning_effort,
                                         "deepseek_reasoning_effort": args.judge_deepseek_reasoning_effort,
                                         "gpt_oss_reasoning_effort": args.judge_gpt_oss_reasoning_effort,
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
