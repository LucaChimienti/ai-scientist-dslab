"""Derive per-model partial-credit rubrics from published transcriptions (text only).

Usage:
  python src/baseline_multimodal_harness/derive_rubrics.py --dry-run
  python -u src/baseline_multimodal_harness/derive_rubrics.py --exams PhysikI/wq2npp8i
  python -u src/baseline_multimodal_harness/derive_rubrics.py            # whole benchmark list

Each model (default: DeepSeek V4.1 Flash 1017, GLM 5.3 and Kimi K3.1 Pro) writes its own rubric to
data/prepared_solutions/<course>/<stem>/rubrics/<model>/answers.json. Matching rubrics are
reused; exams without derivation targets are copied without an API call. A failed or invalid
derivation is not published and is flagged in human_review.json beside that model's rubric.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swissai import ROOT
from baseline_multimodal_harness import batch_common as common
from baseline_multimodal_harness.models import (RUBRIC_MODELS, MODEL_KINDS, STUDY_JUDGE_SETTINGS, Settings,
                                                 available_models, effort_arg)
from baseline_multimodal_harness import rubrics
from baseline_multimodal_harness.eval import TRANSIENT_WAITS, transient
from baseline_multimodal_harness.text_llm import stream_json, time_limited
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from jsonschema import ValidationError

DEFAULT_SETTINGS = dict(max_tokens=65536, temperature=0.0, timeout=180, max_seconds=1800)
# Invalid content (steps not summing to the maximum, targets out of order, ...) is sent back with
# the validation error for a corrected answer, at most this many times. Measured 2026-11-07 on the
# 86 dataset exams: GLM 5.3 returned invalid content for ~10 % of exams on the first attempt.
CORRECTIONS = 2


def derivation_key(transcription_sha: str, model: str, settings: Settings) -> str:
    return common.object_hash({"transcription_sha256": transcription_sha, "model": model,
                               "request_options": settings.request_options(model), "prompt": rubrics.DERIVE_PROMPT,
                               "schema": rubrics.RUBRIC_SCHEMA, "fallback": str(rubrics.FALLBACK_FRACTION)})


def is_current(path: Path, transcription: Path, key: str, exam: str) -> bool:
    try:
        rubrics.load_rubric(path, transcription, exam_id=exam)
        provenance = json.loads(path.with_name("provenance.json").read_text(encoding="utf-8"))
        # a rubric published after a fallback still answers the originally requested settings
        return key in (provenance["derivation_key"], provenance.get("requested_derivation_key"))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def publish(folder: Path, rubric: dict, provenance: dict) -> None:
    target = folder / "answers.json"
    if target.exists():
        archive = folder / "published_history" / common.run_id()
        common.atomic_write(archive / "answers.json", target.read_text(encoding="utf-8"))
        if (folder / "provenance.json").exists():
            common.atomic_write(archive / "provenance.json", (folder / "provenance.json").read_text(encoding="utf-8"))
    common.save_json(target, rubric)
    common.save_json(folder / "provenance.json", {**provenance, "rubric_sha256": common.digest(target)})
    (folder / "human_review.json").unlink(missing_ok=True)


def derive(exam: str, model: str, settings: Settings, *, root: Path = ROOT, force: bool = False,
           dry_run: bool = False, fallback_effort: str | None = None, corrections: int = CORRECTIONS) -> dict:
    """Derive one model's rubric; on a time-limit failure retry once at fallback_effort (if given)."""
    transcription_path = common.prepared_path(root, exam)
    transcription = json.loads(transcription_path.read_text(encoding="utf-8"))
    common.validate_prepared(transcription, exam_id=exam)
    sha = common.digest(transcription_path)
    folder = rubrics.rubric_dir(transcription_path, model)
    key = derivation_key(sha, model, settings)
    todo = rubrics.targets(transcription)
    entry = {"exam_id": exam, "model": model, "targets": [t["question_id"] for t in todo]}
    if dry_run:
        print(f"  {model}: {len(todo)} targets {entry['targets']}")
        return {**entry, "status": "dry_run"}
    if not force and is_current(folder / "answers.json", transcription_path, key, exam):
        print(f"  {model}: reusing matching rubric", flush=True)
        return {**entry, "status": "cached"}
    provenance = {"exam_id": exam, "model": model, "settings": settings.record(model), "derivation_key": key,
                  "transcription_path": str(transcription_path.resolve()), "transcription_sha256": sha,
                  "targets": todo}
    if not todo:
        rubric = rubrics.validate_rubric(rubrics.merge(transcription, {"items": []}), transcription, exam_id=exam)
        publish(folder, rubric, {**provenance, "status": "no_derivation_needed"})
        print(f"  {model}: no targets; official rubric copied", flush=True)
        return {**entry, "status": "no_derivation_needed"}
    requested = settings
    feedback: list[dict] = []
    waits = list(TRANSIENT_WAITS)  # 2026-11-20 judge study: HTTP 429 under load flagged good derivations
    # Without an effort fallback (judge-study models), a time limit or dropped stream is retried once with
    # the same settings, as grading does (eval.TIME_LIMIT_RETRIES).
    time_retries = 0 if fallback_effort else 1
    while True:
        attempt = folder / "runs" / common.run_id()
        entry["attempt"] = str(attempt)
        print(f"  {model}: deriving {len(todo)} items ({settings.record(model)['effective_reasoning']})", flush=True)
        request = rubrics.build_request(transcription, model, settings.request_options(model))
        request["messages"] += feedback
        try:
            rubric = stream_json(request, attempt,
                                 lambda value: rubrics.validate_rubric(rubrics.merge(transcription, value), transcription, exam_id=exam),
                                 timeout=settings.timeout, max_seconds=settings.max_seconds)
            break
        except Exception as exc:
            # rate limit / server error: wait and resend, not an attempt (time limits keep the fallback below)
            if transient(exc) and not time_limited(exc) and waits:
                wait = round(waits.pop(0) * random.uniform(0.75, 1.25))
                print(f"  {model}: {type(exc).__name__}; retrying in {wait} s", flush=True)
                time.sleep(wait)
                continue
            if time_retries and time_limited(exc):
                time_retries -= 1
                print(f"  {model}: {type(exc).__name__}; retrying once with the same settings", flush=True)
                continue
            if fallback_effort and settings is requested and time_limited(exc):  # one retry (same effort allowed)
                print(f"  {model}: {type(exc).__name__} at {settings.reasoning_effort}; retrying at {fallback_effort}", flush=True)
                entry["fallback_from"] = {"effort": settings.reasoning_effort, "error_type": type(exc).__name__,
                                          "attempt": str(attempt)}
                settings = replace(settings, reasoning_effort=fallback_effort)
                feedback = []
                continue
            invalid = isinstance(exc, (ValueError, ValidationError)) and not time_limited(exc)
            if invalid and len(feedback) < 2 * corrections:
                print(f"  {model}: invalid derivation ({type(exc).__name__}); asking for a correction", flush=True)
                response = attempt / "response.txt"
                feedback += [{"role": "assistant", "content": response.read_text(encoding="utf-8") if response.exists() else ""},
                             {"role": "user", "content": f"Your output is invalid: {exc}\nReturn the complete corrected "
                              "JSON object for all targets, in the given order, with each target's question_id "
                              "copied exactly and step points summing exactly to its max_points."}]
                entry["corrections"] = len(feedback) // 2
                continue
            failure = exc
            rubric = None
            break
    if rubric is None:
        exc = failure
        reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        common.save_json(folder / "human_review.json", {
            "exam_id": exam, "stage": "rubric_derivation", "model": model, "reason": reason,
            "attempt": str(attempt), "flagged_utc": common.run_id(),
            "action": "Inspect the attempt, then rerun derive_rubrics.py; delete this file once resolved."})
        print(f"  {model}: failed ({type(exc).__name__}); flagged for human review", flush=True)
        return {**entry, "status": "failed", "error_type": type(exc).__name__, "human_review_required": True}
    if common.digest(transcription_path) != sha:
        raise ValueError("Transcription changed during derivation")
    if settings is not requested:
        provenance.update(settings=settings.record(model), derivation_key=derivation_key(sha, model, settings),
                          requested_derivation_key=key, requested_settings=requested.record(model),
                          fallback_from=entry["fallback_from"])
    publish(folder, rubric, {**provenance, "status": "completed", "run_path": str(attempt.resolve()),
                             "corrections": entry.get("corrections", 0)})
    return {**entry, "status": "derived_after_fallback" if settings is not requested else "derived",
            "effective_reasoning": settings.record(model)["effective_reasoning"]}


def rubric_settings(model: str, *, glm_effort: str = "high", glm_fallback: str = "low",
                    deepseek_effort: str = "50", deepseek_fallback: str = "5", gpt_oss_effort: str = "high",
                    gpt_oss_fallback: str = "low", max_tokens: int = 65536,
                    timeout: float = 180, max_seconds: float = 880) -> tuple[Settings, str | None]:
    """Step-2 settings and fallback effort per model (shared with prepare_benchmark.py)."""
    if model in STUDY_JUDGE_SETTINGS:  # judge study: the same settings as for grading, no effort fallback
        return Settings(max_tokens=max_tokens, timeout=timeout, max_seconds=max_seconds,
                        **{"temperature": 0.0, **STUDY_JUDGE_SETTINGS[model]}), None
    if MODEL_KINDS[model] == "deepseek_effort":
        # temperature 1.0 / top_p 0.95 as the model card recommends (temperature 0 looped)
        sampling = dict(reasoning_effort=effort_arg(deepseek_effort), temperature=1.0, top_p=0.95)
        fallback = None if deepseek_fallback == "none" else effort_arg(deepseek_fallback)
    elif MODEL_KINDS[model] == "openai_effort":
        sampling = dict(reasoning_effort=gpt_oss_effort, temperature=0.0)
        fallback = None if gpt_oss_fallback == "none" else gpt_oss_fallback
    else:
        sampling = dict(reasoning_effort=glm_effort, temperature=0.0)
        fallback = None if glm_fallback == "none" else glm_fallback
    return Settings(max_tokens=max_tokens, timeout=timeout, max_seconds=max_seconds, **sampling), fallback


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exams", nargs="+", metavar="COURSE/EXAM")
    p.add_argument("--benchmark-file", type=Path, default=ROOT / "data/prepared_solutions/benchmark_exams.txt")
    p.add_argument("--models", nargs="+", default=list(RUBRIC_MODELS), choices=sorted(MODEL_KINDS))
    p.add_argument("--glm-reasoning-effort", choices=["low", "high", "max"], default="high",
                   help="Default high (took ~800 s for 16 items; larger exams may time out, see fallback)")
    p.add_argument("--glm-fallback-effort", choices=["low", "high", "none"], default="low",
                   help="Retry GLM 5.3 once at this effort if the request hits the time limit or the "
                        "connection drops (default low; 'none' disables)")
    p.add_argument("--deepseek-reasoning-effort", type=effort_arg, default="50",
                   help="low/high/xhigh/max or an integer 1-100 (default 50)")
    p.add_argument("--deepseek-fallback-effort", default="5",
                   help="Retry DeepSeek once at this effort if the request hits the time limit or the "
                        "connection drops (default 5; 'none' disables)")
    p.add_argument("--gpt-oss-reasoning-effort", choices=["low", "medium", "high"], default="high")
    p.add_argument("--gpt-oss-fallback-effort", choices=["low", "medium", "none"], default="low",
                   help="gpt-oss-120b effort for one retry after a time limit")
    p.add_argument("--max-tokens", type=int, default=DEFAULT_SETTINGS["max_tokens"])
    p.add_argument("--timeout", type=float, default=DEFAULT_SETTINGS["timeout"])
    p.add_argument("--max-seconds", type=float, default=880, help="The endpoint ends requests at ~900 s")
    p.add_argument("--workers", type=int, default=1, help="Parallel (exam, model) derivations (default 1)")
    p.add_argument("--corrections", type=int, default=CORRECTIONS,
                   help=f"Correction rounds after invalid output (default {CORRECTIONS}; 5 used once for gpt-oss on a 22-target exam)")
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="List targets only; no API calls or writes")
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be at least 1")
    ids = common.unique_ids(args.exams) if args.exams else common.read_manifest(args.benchmark_file)
    if not args.dry_run:
        live = set(available_models(include_text_only=True))
        missing = [m for m in args.models if m not in live]
        if missing:
            raise SystemExit(f"Models not currently available: {missing}")
    def run(exam: str, model: str) -> dict:
        settings, fallback = rubric_settings(
            model, glm_effort=args.glm_reasoning_effort, glm_fallback=args.glm_fallback_effort,
            deepseek_effort=args.deepseek_reasoning_effort, deepseek_fallback=args.deepseek_fallback_effort,
            gpt_oss_effort=args.gpt_oss_reasoning_effort, gpt_oss_fallback=args.gpt_oss_fallback_effort,
            max_tokens=args.max_tokens, timeout=args.timeout, max_seconds=args.max_seconds)
        try:
            return derive(exam, model, settings, force=args.force, dry_run=args.dry_run, fallback_effort=fallback,
                          corrections=args.corrections)
        except (OSError, ValueError, KeyError) as exc:
            print(f"  {exam} {model}: cannot derive ({exc})", flush=True)
            return {"exam_id": exam, "model": model, "status": "failed", "error": str(exc)}

    jobs = [(exam, model) for exam in ids for model in args.models]
    if args.workers == 1:
        results = []
        for index, exam in enumerate(ids, 1):
            print(f"Exam {exam} — {index}/{len(ids)}", flush=True)
            results.extend(run(exam, model) for model in args.models)
    else:  # each (exam, model) writes only its own rubric folder
        with ThreadPoolExecutor(args.workers) as pool:
            results = list(pool.map(lambda job: run(*job), jobs))
        for r in results:
            print(f"{r['exam_id']} {r['model']}: {r['status']}", flush=True)
    failed = [r for r in results if r["status"] == "failed"]
    if not args.dry_run:
        out = ROOT / "data/prepared_solutions/rubric_batches" / common.run_id() / "summary.json"
        common.save_json(out, {"models": args.models, "results": results,
                               "human_review": [f"{r['exam_id']} ({r['model']})" for r in failed]})
        print(f"Summary: {out}")
    if failed:
        print("Needs human review: " + ", ".join(f"{r['exam_id']} ({r['model']})" for r in failed))
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
