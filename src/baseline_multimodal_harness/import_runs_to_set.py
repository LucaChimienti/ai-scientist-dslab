"""Copy finished benchmark runs of a subset of exams into a named run set (no API calls).

Usage:
  python src/baseline_multimodal_harness/import_runs_to_set.py \
      --benchmark-file data/prepared_solutions/validation_set_v1.txt --set validation_set_v1 \
      --batch data/mulidmodal_hanress_benchmark/<model>/batches/<batch_id>/summary.json [...] [--dry-run]

For every source batch summary: each exam of --benchmark-file must be completed there. Its run folder
(answers, per-problem outputs, grades) is copied unchanged to
data/benchmark_sets/<set>/<model>[__text]/<course>/<exam>/<run_id>/, the same layout run_benchmark.py
--output-set writes. The answer and evaluation hashes are checked on the copies. A batch summary
scored over these exams only is written to <model>/batches/imported_<source batch_id>/summary.json
(source recorded in "imported_from"). The source folder is only read. Imported runs keep the judges
they were graded with (the fingerprint records them), so a score is comparable only with runs graded
by the same judges.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swissai import ROOT
from baseline_multimodal_harness import batch_common as common
from baseline_multimodal_harness.output_paths import exam_runs, model_root
from baseline_multimodal_harness.run_benchmark import update_score


def rewrite(value, old: str, new: str):
    """Replace the run-folder prefix in every string of a JSON value."""
    if isinstance(value, dict):
        return {k: rewrite(v, old, new) for k, v in value.items()}
    if isinstance(value, list):
        return [rewrite(v, old, new) for v in value]
    if isinstance(value, str) and (value == old or value.startswith((old + "/", old + os.sep))):  # os.sep: Windows
        return new + value[len(old):]
    return value


def import_batch(source: Path, ids: list[str], run_set: str, *, root: Path = ROOT, dry_run: bool = False) -> dict:
    summary = json.loads(source.read_text(encoding="utf-8"))
    model, fingerprint = summary["model"], summary["fingerprint"]
    input_mode = fingerprint.get("input", "pages")
    entries = {e["exam_id"]: e for e in summary["exams"]}
    missing = [i for i in ids if i not in entries or entries[i]["status"] != "completed"]
    if missing:
        raise ValueError(f"{source}: exams not completed in this batch: {missing}")
    out = model_root(root, model, input_mode, run_set) / "batches" / f"imported_{summary['batch_id']}"
    if out.exists():
        raise ValueError(f"Already imported: {out}")
    plan = []
    for value in ids:
        old = Path(entries[value]["answer_dir"]).resolve()
        new = exam_runs(root, model, value, input_mode, run_set) / old.name
        if new.exists():
            raise ValueError(f"Target run folder exists: {new}")
        plan.append((value, old, new))
    if dry_run:
        for value, old, new in plan:
            print(f"  {value}: {old} -> {new}")
        return {}
    exams, created = [], []
    try:
        for value, old, new in plan:
            shutil.copytree(old, new)
            created.append(new)
            entry = rewrite(copy.deepcopy(entries[value]), str(old), str(new.resolve()))
            for key, path in (("answers_sha256", "answers_path"), ("evaluation_sha256", "evaluation_path")):
                target = Path(entry[path])
                if not target.is_relative_to(new.resolve()):
                    raise ValueError(f"{value}: {path} is not inside the copied run folder: {target}")
                if common.digest(target) != entry[key]:
                    raise ValueError(f"Hash mismatch after copy: {target}")
            result = new / "exam_result.json"
            if result.exists():  # the run's own record: paths only, not hashed anywhere
                common.save_json(result, rewrite(json.loads(result.read_text(encoding="utf-8")), str(old), str(new.resolve())))
            exams.append(entry)
    except BaseException:
        for folder in created:  # leave no half-imported set behind
            shutil.rmtree(folder, ignore_errors=True)
        raise
    imported = copy.deepcopy(summary)
    imported.update(batch_id=out.name, status="completed", exams=exams,
                    imported_from={"summary": str(source.resolve()), "batch_id": summary["batch_id"],
                                   "utc": datetime.now(timezone.utc).isoformat()})
    snapshots = {s["exam_id"]: s for s in fingerprint.get("exams", [])}
    imported["fingerprint"].update(manifest_ids=list(ids), exams=[snapshots[i] for i in ids if i in snapshots])
    update_score(imported)
    common.save_json(out / "summary.json", imported)
    return imported


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--benchmark-file", type=Path, required=True)
    p.add_argument("--set", required=True, help="Run set name, e.g. validation_set_v1")
    p.add_argument("--batch", type=Path, nargs="+", required=True, help="Source batch summary.json files")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    ids = common.read_manifest(args.benchmark_file)
    for source in args.batch:
        print(f"{source}:")
        result = import_batch(source, ids, args.set, dry_run=args.dry_run)
        if result:
            print(f"  {result['scored_exam_count']}/{result['exam_count']} exams, "
                  f"score {result['benchmark_score_percent']:.2f}% -> "
                  f"{model_root(ROOT, result['model'], result['fingerprint'].get('input', 'pages'), args.set)}"
                  f"/batches/{result['batch_id']}/summary.json")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(f"Import failed: {type(exc).__name__}: {exc}")
