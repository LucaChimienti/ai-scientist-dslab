"""Prepare benchmark exams end to end: transcription, then per-model partial-credit rubrics.

Edit EXAMS below (or pass --exams) and run:
  python -u src/baseline_multimodal_harness/prepare_benchmark.py
  python src/baseline_multimodal_harness/prepare_benchmark.py --dry-run

Step 1  prepare_solutions.prepare_batch: GLM 5.3 Flash (high, temperature 0) transcribes each
        exam + official solution into data/prepared_solutions/<course>/<stem>/answers.json.
Step 2  derive_rubrics.derive, only for exams whose transcription succeeded (or was reused):
        DeepSeek V4.1 Flash 1017 (effort 50, retried once at 5) and GLM 5.3 (high, retried once
        at low) each derive the missing per-step partial credit into rubrics/<model>/.
Matching transcriptions and rubrics are reused without API calls. Failures are flagged in
human_review.json (beside the transcription or the rubric) and do not stop the other exams.
A summary of all processed exams is printed and saved under
data/prepared_solutions/benchmark_runs/<run_id>/summary.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swissai import ROOT
from baseline_multimodal_harness import batch_common as common
from baseline_multimodal_harness import rubrics
from baseline_multimodal_harness.derive_rubrics import derive, rubric_settings
from baseline_multimodal_harness.models import RUBRIC_MODELS, TRANSCRIPTION_MODEL, Settings, available_models
from baseline_multimodal_harness.prepare_solutions import prepare_batch

# Exams to prepare (Course/stem, separated by spaces).
EXAMS = "PhysikI/f93frali PhysikII/q69nbn6t PhysikIII/a65v9b86"

TRANSCRIBED = {"prepared", "cached", "dataset"}


def short(model: str) -> str:
    return model.rsplit("/", 1)[-1]


def run(ids: list[str], *, dry_run: bool = False, force: bool = False) -> dict:
    print(f"Step 1: transcription with {TRANSCRIPTION_MODEL} ({len(ids)} exams)", flush=True)
    transcription = prepare_batch(ids, model=TRANSCRIPTION_MODEL, settings=Settings(), force=force, dry_run=dry_run)
    status = {e["exam_id"]: e for e in transcription["exams"]}
    ready = [e for e in ids if status[e]["status"] in TRANSCRIBED or dry_run]
    print(f"\nStep 2: partial-credit rubrics for {len(ready)} exam(s) with {', '.join(map(short, RUBRIC_MODELS))}",
          flush=True)
    if ready and not dry_run:
        live = set(available_models(include_text_only=True))
        missing = [m for m in RUBRIC_MODELS if m not in live]
        if missing:
            raise SystemExit(f"Rubric models not currently available: {missing}")
    derived: dict[str, dict] = {}
    for index, exam in enumerate(ready, 1):
        print(f"Exam {exam} — {index}/{len(ready)}", flush=True)
        derived[exam] = {}
        for model in RUBRIC_MODELS:
            settings, fallback = rubric_settings(model)
            try:
                derived[exam][model] = derive(exam, model, settings, force=force, dry_run=dry_run,
                                              fallback_effort=fallback)
            except (OSError, ValueError, KeyError) as exc:
                print(f"  {model}: cannot derive ({exc})", flush=True)
                derived[exam][model] = {"status": "failed", "error": str(exc)}
    return summarize(ids, status, derived, transcription, dry_run)


def summarize(ids: list[str], status: dict, derived: dict, transcription: dict, dry_run: bool) -> dict:
    rows = []
    for exam in ids:
        t = status[exam]
        row = {"exam_id": exam, "transcription": t["status"]}
        path = common.prepared_path(ROOT, exam)
        if t["status"] in TRANSCRIBED and path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            row.update(items=len(data["answers"]), max_points=sum(a["max_points"] for a in data["answers"]),
                       derivation_targets=len(rubrics.targets(data)))
        if t.get("human_review_required"):
            row["transcription_review"] = t.get("error") or t.get("error_type")
        row["rubrics"] = {}
        for model, r in derived.get(exam, {}).items():
            row["rubrics"][model] = {k: r[k] for k in ("status", "effective_reasoning", "fallback_from", "error_type", "error")
                                     if k in r}
        complete = t["status"] in TRANSCRIBED and all(
            r.get("status") in {"cached", "derived", "derived_after_fallback", "no_derivation_needed"}
            for r in derived.get(exam, {}).values()) and len(derived.get(exam, {})) == len(RUBRIC_MODELS)
        row["ready_for_benchmark"] = complete
        rows.append(row)
    summary = {"run_id": common.run_id(), "dry_run": dry_run, "transcription_model": TRANSCRIPTION_MODEL,
               "rubric_models": list(RUBRIC_MODELS), "transcription_batch": transcription.get("batch_id"),
               "exams": rows, "ready": [r["exam_id"] for r in rows if r["ready_for_benchmark"]],
               "needs_human_review": [r["exam_id"] for r in rows if not r["ready_for_benchmark"]]}
    print_summary(summary)
    if not dry_run:
        out = ROOT / "data/prepared_solutions/benchmark_runs" / summary["run_id"] / "summary.json"
        common.save_json(out, summary)
        print(f"Summary saved: {out}")
    return summary


def print_summary(summary: dict) -> None:
    print("\n" + "=" * 100 + "\nSummary" + (" (dry run)" if summary["dry_run"] else ""))
    print(f"{'exam':22s} {'transcription':15s} {'items':>5s} {'points':>6s} {'targets':>7s}  rubrics")
    for r in summary["exams"]:
        rub = "; ".join(f"{short(m)}: {v.get('status')}" + (f" ({v['effective_reasoning']})" if v.get("effective_reasoning") else "")
                        for m, v in r["rubrics"].items()) or "-"
        print(f"{r['exam_id']:22s} {r['transcription']:15s} {str(r.get('items', '-')):>5s} "
              f"{str(r.get('max_points', '-')):>6s} {str(r.get('derivation_targets', '-')):>7s}  {rub}")
    print(f"\nReady for the benchmark ({len(summary['ready'])}): {' '.join(summary['ready']) or '-'}")
    if summary["needs_human_review"]:
        print(f"Not ready / human review ({len(summary['needs_human_review'])}): {' '.join(summary['needs_human_review'])}"
              "\n  see human_review.json beside the transcription or rubric")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exams", nargs="+", metavar="COURSE/EXAM", help="Override the EXAMS variable")
    p.add_argument("--force", action="store_true", help="Redo transcriptions and rubrics even if they match")
    p.add_argument("--dry-run", action="store_true", help="Local checks only; no API calls or writes")
    args = p.parse_args()
    ids = common.unique_ids(args.exams or EXAMS.split())
    summary = run(ids, dry_run=args.dry_run, force=args.force)
    return 0 if args.dry_run or not summary["needs_human_review"] else 1


if __name__ == "__main__":
    sys.exit(main())
