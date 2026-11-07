"""Publish dataset release exams as prepared solutions (step 1 from the dataset instead of transcription).

Usage:
  python -u src/baseline_multimodal_harness/prepare_from_dataset.py --dry-run
  python -u src/baseline_multimodal_harness/prepare_from_dataset.py                       # every eligible exam
  python -u src/baseline_multimodal_harness/prepare_from_dataset.py --exams PhysikI/f93frali

Reads data/dataset/v1/exams/<course>/<stem>.json (built by src/build_dataset.py) and writes, per exam:
  data/prepared_solutions/<course>/<stem>/answers.json   the official reference in the harness format
  data/prepared_solutions/<course>/<stem>/provenance.json
  data/items/<course>/<stem>/pages/exam_pNN.png          exam pages rendered from data/raw/vmp (image harnesses)
and appends the exam to data/prepared_solutions/benchmark_exams.txt.

Exams with a selection_rule (students answer only a subset of the problems) are skipped: the exam
percentage divides by every item. Rubric steps: only `given` steps (points printed in the official
solution) are kept. Parts whose points were split by the transcribing model (`generated`, or the
generated rest of a `mixed` part) get a grading note and become derivation targets of
derive_rubrics.py, so each judge grades with partial credit it derived itself. Parts worth at most
one point without given steps are scored 0 or full marks. No API calls.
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
from baseline_multimodal_harness import batch_common as common
from baseline_multimodal_harness.mc_policy import mc_labels

ADAPTER_VERSION = "d1"
DEFAULT_DATASET = ROOT / "data/dataset/v1"
NOTE_GENERATED = ("No official point marks for this part in the solution; partial credit is derived "
                  "separately by each judge.")
NOTE_MIXED = ("Only some steps carry official point marks in the solution; the remaining points are "
              "derived separately by each judge.")


def number(value: float) -> int | float:
    return int(value) if float(value).is_integer() else value


def question_text(problem: dict, part: dict) -> str:
    """The part as a student reads it: problem heading, shared context, question, MC options."""
    heading = f"Problem {problem['problem_id']}" + (f": {problem['title']}" if problem.get("title") else "")
    blocks = [heading, problem.get("context") or "", part["question"]]
    if part.get("options"):
        blocks.append("\n".join(f"({key.lower()}) {text}" for key, text in part["options"].items()))
    return "\n\n".join(b.strip() for b in blocks if b and b.strip())


def reference_entry(problem: dict, part: dict, earlier: set[str]) -> dict:
    entry = {"question_id": part["part_id"], "problem_id": problem["problem_id"], "type": part["type"],
             "question": question_text(problem, part), "max_points": number(part["points"]),
             "partial_credit": [], "grading_notes": "",
             "dependencies": [d for d in part.get("depends_on", []) if d in earlier]}
    if part["type"] == "multiple_choice":
        labels = mc_labels(part["gold_answer"].get("value"))
        if labels is None:
            raise ValueError(f"{part['part_id']}: MC gold answer is not a list of option labels")
        entry["answer"] = labels
        return entry
    entry["answer"] = part["reference_solution"]
    given = [s for s in part["rubric"] if s.get("source") == "given"]
    entry["partial_credit"] = [{"description": s["description"], "points": number(s["points"])} for s in given]
    if given and sum(Decimal(str(s["points"])) for s in given) != Decimal(str(part["points"])):
        entry["grading_notes"] = NOTE_MIXED
    elif not given and part["points"] > 1:
        entry["grading_notes"] = NOTE_GENERATED
    return entry


def reference(exam: dict) -> dict:
    answers, earlier = [], set()
    for problem in exam["problems"]:
        for part in problem["parts"]:
            answers.append(reference_entry(problem, part, earlier))
            earlier.add(part["part_id"])
    return {"exam_grading_rules": "", "printed_total_points": number(exam["total_points"]),
            "grading_notes": exam.get("transcription_notes") or "", "answers": answers}


def dataset_exams(dataset: Path) -> list[str]:
    return sorted(f"{p.parent.name}/{p.stem}" for p in (dataset / "exams").glob("*/*.json"))


def publish(value: str, dataset: Path, *, root: Path = ROOT, dpi: int = 130, dry_run: bool = False) -> dict:
    source = dataset / "exams" / f"{common.exam_id(value)}.json"
    exam = json.loads(source.read_text(encoding="utf-8"))
    entry = {"exam_id": value}
    if exam.get("selection_rule"):
        return {**entry, "status": "skipped", "reason": "selection_rule"}
    data = reference(exam)
    common.validate_prepared(data, exam_id=value)
    pdf = common.source_paths(root, value)["exam"]
    if common.digest(pdf) != exam["release"]["source_pdf_sha256"]["exam_pdf"]:
        raise ValueError(f"{pdf} differs from the PDF the dataset was built from")
    entry.update(parts=len(data["answers"]), derivation_targets=sum(bool(a["grading_notes"]) for a in data["answers"]))
    if dry_run:
        return {**entry, "status": "would_publish"}
    render = common.render_pdf(pdf, root / "data/items" / value, "exam", dpi)
    destination = common.prepared_path(root, value)
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    unchanged = destination.exists() and destination.read_text(encoding="utf-8") == text
    if destination.exists() and not unchanged:
        archive = destination.parent / "published_history" / common.run_id()
        common.atomic_write(archive / "answers.json", destination.read_text(encoding="utf-8"))
        if destination.with_name("provenance.json").exists():
            common.atomic_write(archive / "provenance.json", destination.with_name("provenance.json").read_text(encoding="utf-8"))
    if not unchanged:
        common.atomic_write(destination, text)
    common.save_json(destination.with_name("provenance.json"), {
        "exam_id": value, "status": "completed", "source": "dataset", "adapter_version": ADAPTER_VERSION,
        "dataset_version": exam["release"]["dataset_version"], "dataset_exam_path": str(source.resolve()),
        "dataset_exam_sha256": common.digest(source), "renders": {"exam": render},
        "answers_sha256": common.digest(destination), "published_utc": datetime.now(timezone.utc).isoformat()})
    destination.with_name("human_review.json").unlink(missing_ok=True)
    common.append_manifest(destination.parent.parent.parent / "benchmark_exams.txt", value)
    return {**entry, "status": "unchanged" if unchanged else "published"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--exams", nargs="+", metavar="COURSE/EXAM", help="Default: every exam in the release")
    parser.add_argument("--dpi", type=int, default=130, help="Exam page rendering (the dataset used 130)")
    parser.add_argument("--dry-run", action="store_true", help="Convert and validate only; no writes")
    args = parser.parse_args()
    ids = common.unique_ids(args.exams) if args.exams else dataset_exams(args.dataset)
    results = []
    for value in ids:
        try:
            result = publish(value, args.dataset, dpi=args.dpi, dry_run=args.dry_run)
        except (ValueError, OSError, KeyError) as exc:
            result = {"exam_id": value, "status": "failed", "error": str(exc)}
        results.append(result)
        detail = result.get("reason") or result.get("error") or \
            f"{result['parts']} parts, {result['derivation_targets']} derivation targets"
        print(f"{value}: {result['status']} ({detail})", flush=True)
    counts = {s: sum(r["status"] == s for r in results) for s in dict.fromkeys(r["status"] for r in results)}
    print(f"{len(results)} exams: {counts}")
    if not args.dry_run:
        summary = ROOT / "data/prepared_solutions/batches" / f"dataset_{common.run_id()}" / "summary.json"
        common.save_json(summary, {"dataset": str(args.dataset.resolve()), "adapter_version": ADAPTER_VERSION,
                                   "counts": counts, "exams": results})
        print(f"Summary: {summary}")
    return int(any(r["status"] == "failed" for r in results))


if __name__ == "__main__":
    sys.exit(main())
