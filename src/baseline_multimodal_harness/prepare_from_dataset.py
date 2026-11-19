"""Publish dataset release exams as prepared solutions (step 1 from the dataset instead of transcription).

Usage:
  python -u src/baseline_multimodal_harness/prepare_from_dataset.py --dry-run
  python -u src/baseline_multimodal_harness/prepare_from_dataset.py                       # every eligible exam
  python -u src/baseline_multimodal_harness/prepare_from_dataset.py --exams PhysikI/f93frali
  python -u src/baseline_multimodal_harness/prepare_from_dataset.py --dataset data/dataset/v2 --benchmark-file data/prepared_solutions/benchmark_v2.txt

Reads data/dataset/v1/exams/<course>/<stem>.json (built by src/build_dataset.py) and writes, per exam:
  data/prepared_solutions/<course>/<stem>/answers.json   the official reference in the harness format
  data/prepared_solutions/<course>/<stem>/provenance.json
  data/items/<course>/<stem>/pages/exam_pNN.png          exam pages rendered from data/raw/vmp (image harnesses)
  data/items/<course>/<stem>/problem_pages.json          question-only page map for per-problem answering
and appends the exam to data/prepared_solutions/benchmark_exams.txt (or the --benchmark-file list).

Exams with a selection_rule (students answer only a subset of the problems) are skipped: the exam
percentage divides by every item. Rubric steps: only `given` steps (points printed in the official
solution) are kept. Parts whose points were split by the transcribing model (`generated`, or the
generated rest of a `mixed` part) get a grading note and become derivation targets of
derive_rubrics.py, so each judge grades with partial credit it derived itself. Parts worth at most
one point without given steps are scored 0 or full marks. No API calls.

The page map lists, per problem, the exam pages a per-problem request shows (cover page, the page of
the problem's heading through the page where the next problem starts, and the figure pages the
dataset records) with the part IDs, types and points, and the problem as transcribed (title,
context, each part's question and options, figure pages) for the text input. It also carries the
problem's figure descriptions: the "[FIGURE: ...]" lines the vision model wrote into the exam
transcript between this problem's heading and the next one (map m3), where the structured items
dropped them, plus lines on the problem's recorded figure pages that lie in no problem's section
(before the first heading). m4 took every line of those figure pages; in dataset v2 all 138 lines it
added sat in another problem's section and described that problem's figure, so m5 skips them.
Figures the vision model did not describe stay undescribed (known transcription gap; the page modes
show them). It holds no solution content: only the dataset
fields and exam-transcript lines a student sees. Headings are located as the dataset build located
them: the cached table of contents (toc_exam.json) searched in the page-marked exam transcript
(exam.md) of data/dataset/work/<course>/<stem>/. A problem whose heading is not found is shown every
page.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
import re
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swissai import ROOT
from baseline_multimodal_harness import batch_common as common
from baseline_multimodal_harness.mc_policy import mc_labels

ADAPTER_VERSION = "d6"  # d2: adds the problem page map; d3: the map carries the problem text; d4: figure descriptions
# d5: also from the problem's figure pages; d6: not from another problem's section (m4 attached wrong figures)
PAGE_MAP_VERSION = "m5"
DEFAULT_DATASET = ROOT / "data/dataset/v1"
DEFAULT_WORK = ROOT / "data/dataset/work"
PAGE_MARK = re.compile(r"<!-- page (\d+) -->")
FIGURE_MARK = "[FIGURE:"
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


def heading_offsets(md: str, toc: list[dict]) -> dict[str, int]:
    """Offset of each problem heading in the transcript; same search order as transcribe_exam.split_problems."""
    from transcribe_exam import find_heading_by_words
    found = {}
    for entry in toc:
        heading = entry["heading"].strip()
        index = md.find(heading)
        if index < 0:
            core = re.sub(r"^[#*\s]+", "", heading)[:25]
            index = md.find(core) if core else -1
        if index < 0:
            index = find_heading_by_words(md, heading)
        if index >= 0:
            found[entry["problem_id"]] = index
    return found


def figure_descriptions(span: str, problem: dict) -> list[str]:
    """The "[FIGURE: ...]" lines of a problem's transcript span that its structured text does not already hold."""
    shown = " ".join([problem.get("context") or ""] + [part["question"] + " " + " ".join(map(str, (part.get("options") or {}).values()))
                                                      for part in problem["parts"]])
    flat = lambda text: " ".join(text.split())
    found = []
    for line in span.splitlines():
        start = line.find(FIGURE_MARK)
        end = line.rfind("]")
        if start < 0 or end < start:
            continue
        text = line[start:end + 1].strip()
        if flat(text) not in flat(shown) and text not in found:
            found.append(text)
    return found


def problem_pages(exam: dict, work: Path, page_count: int) -> dict:
    """Question-only page map: per problem its pages, part IDs, types, points, text and figure descriptions."""
    offsets, marks, md = {}, [], ""
    if (work / "exam.md").exists() and (work / "toc_exam.json").exists():
        md = (work / "exam.md").read_text(encoding="utf-8")
        marks = [(m.start(), int(m.group(1))) for m in PAGE_MARK.finditer(md)]
        if marks and marks[-1][1] != page_count:
            raise ValueError(f"Transcript has {marks[-1][1]} pages, the rendered exam {page_count}")
        offsets = heading_offsets(md, json.loads((work / "toc_exam.json").read_text(encoding="utf-8"))["problems"])
    page_at = lambda offset: max([page for start, page in marks if start <= offset], default=1)
    ends = [start for start, _ in marks[1:]] + [len(md)]
    page_bounds = {page: (start, end) for (start, page), end in zip(marks, ends)}
    starts = sorted(offsets.values())
    spans = {pid: (o, min([s for s in starts if s > o], default=len(md))) for pid, o in offsets.items()}
    claimed = {p["problem_id"]: {*p.get("figure_pages", []), *(q for part in p["parts"] for q in part.get("figure_pages", []))}
               for p in exam["problems"]}

    def page_lines(page: int, pid: str) -> str:
        """A figure page's lines outside every other problem's heading span (m5)."""
        start, end = page_bounds.get(page, (0, 0))
        kept, at = [], start
        for line in md[start:end].splitlines(keepends=True):
            if next((q for q, (a, b) in spans.items() if a <= at < b), None) in (None, pid):
                kept.append(line)
            at += len(line)
        return "".join(kept)

    problems = []
    for problem in exam["problems"]:
        offset = offsets.get(problem["problem_id"])
        if offset is None:
            pages, source, span = set(range(1, page_count + 1)), "all_pages", ""
        else:
            later = [s for s in starts if s > offset]
            pages = set(range(page_at(offset), (page_at(later[0]) if later else page_count) + 1)) | {1}
            source, span = "heading", md[offset:later[0] if later else len(md)]
        figures = claimed[problem["problem_id"]]
        pages |= {p for p in figures if 1 <= p <= page_count}
        problems.append({"problem_id": problem["problem_id"], "title": problem.get("title") or "",
                         "pages": sorted(pages), "pages_source": source,
                         "figure_pages": sorted(p for p in figures if 1 <= p <= page_count),
                         "context": problem.get("context") or "",
                         "figure_descriptions": figure_descriptions(
                             "\n".join([span] + [page_lines(p, problem["problem_id"]) for p in sorted(figures)]), problem),
                         "parts": [{"question_id": part["part_id"], "type": part["type"], "max_points": number(part["points"]),
                                    "question": part["question"],
                                    "options": {k.lower(): v for k, v in (part.get("options") or {}).items()}}
                                   for part in problem["parts"]]})
    return {"exam_id": exam["exam_id"], "map_version": PAGE_MAP_VERSION, "page_count": page_count, "problems": problems}


def dataset_exams(dataset: Path) -> list[str]:
    return sorted(f"{p.parent.name}/{p.stem}" for p in (dataset / "exams").glob("*/*.json"))


def publish(value: str, dataset: Path, *, root: Path = ROOT, dpi: int = 130, dry_run: bool = False,
            work: Path = DEFAULT_WORK, benchmark_file: Path | None = None) -> dict:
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
    page_map = problem_pages(exam, work / common.exam_id(value), render["page_count"])
    map_path = root / "data/items" / value / "problem_pages.json"
    common.save_json(map_path, page_map)
    entry["pages_by_heading"] = sum(p["pages_source"] == "heading" for p in page_map["problems"])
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
        "problem_pages": {"path": str(map_path.resolve()), "sha256": common.digest(map_path),
                          "map_version": PAGE_MAP_VERSION},
        "answers_sha256": common.digest(destination), "published_utc": datetime.now(timezone.utc).isoformat()})
    destination.with_name("human_review.json").unlink(missing_ok=True)
    common.append_manifest(benchmark_file or destination.parent.parent.parent / "benchmark_exams.txt", value)
    return {**entry, "status": "unchanged" if unchanged else "published"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK, help="Dataset build folder (page-marked transcripts)")
    parser.add_argument("--exams", nargs="+", metavar="COURSE/EXAM", help="Default: every exam in the release")
    parser.add_argument("--dpi", type=int, default=130, help="Exam page rendering (the dataset used 130)")
    parser.add_argument("--dry-run", action="store_true", help="Convert and validate only; no writes")
    parser.add_argument("--benchmark-file", type=Path, default=None,
                        help="Exam list to append to (default data/prepared_solutions/benchmark_exams.txt, the v1 list)")
    args = parser.parse_args()
    ids = common.unique_ids(args.exams) if args.exams else dataset_exams(args.dataset)
    results = []
    for value in ids:
        try:
            result = publish(value, args.dataset, dpi=args.dpi, dry_run=args.dry_run, work=args.work,
                             benchmark_file=args.benchmark_file)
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
