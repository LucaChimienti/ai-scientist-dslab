"""Zip the frozen benchmark inputs so a teammate grades against byte-identical files.

Usage:
  python src/baseline_multimodal_harness/export_benchmark.py            # -> data/benchmark_export.zip

Contains, for every exam in data/prepared_solutions/benchmark_exams.txt: the reference
(answers.json + provenance.json), each judge's rubric (rubrics/<judge>/answers.json + provenance.json)
and the rendered exam pages (data/items/<course>/<stem>/pages/exam_pNN.png + exam_render.json)
with the per-problem page map (data/items/<course>/<stem>/problem_pages.json),
at their repository paths. Unzip at the repository root. Attempt folders (runs/, raw model
output) are left out. Refuses to export an exam whose rubrics are missing, flagged or stale.
The archive holds official solutions: share it privately only, never in a public place.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import zipfile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swissai import ROOT
from baseline_multimodal_harness import batch_common as common
from baseline_multimodal_harness import rubrics
from baseline_multimodal_harness.baseline_png_harness import exam_pages
from baseline_multimodal_harness.models import RUBRIC_MODELS


def exam_files(root: Path, value: str) -> list[Path]:
    reference = common.prepared_path(root, value)
    common.validate_prepared(json.loads(reference.read_text(encoding="utf-8")), exam_id=value)
    files = [reference, reference.with_name("provenance.json")]
    for model in RUBRIC_MODELS:
        rubric = rubrics.rubric_path(reference, model)
        if (rubric.parent / "human_review.json").exists():
            raise ValueError(f"{value}: rubric of {model} is flagged for human review")
        rubrics.load_rubric(rubric, reference, exam_id=value)
        files += [rubric, rubric.with_name("provenance.json")]
    folder = root / "data/items" / value
    common.verify_render(folder, "exam")
    files += [*exam_pages(folder, "exam"), folder / "pages/exam_render.json"]
    if (folder / "problem_pages.json").exists():  # page map for per-problem answering
        files.append(folder / "problem_pages.json")
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark-file", type=Path, default=ROOT / "data/prepared_solutions/benchmark_exams.txt")
    parser.add_argument("--out", type=Path, default=ROOT / "data/benchmark_export.zip")
    args = parser.parse_args()
    ids = common.read_manifest(args.benchmark_file)
    files = [args.benchmark_file]
    for value in ids:
        files += exam_files(ROOT, value)
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.resolve().relative_to(ROOT.resolve()).as_posix())
    print(f"{len(ids)} exams, {len(files)} files, {args.out.stat().st_size / 2**20:.0f} MB: {args.out}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as exc:
        raise SystemExit(f"Export failed: {exc}")
