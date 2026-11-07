"""Answer an exam one problem per request, from page images, transcribed text, or text plus figures.

The page map data/items/<course>/<stem>/problem_pages.json (written by prepare_from_dataset.py)
holds question-side data only: problem titles, page numbers, part IDs, types and points, and the
problem as transcribed in the dataset (context, questions, options, figure pages). Input modes:
  pages         cover page + the problem's pages as images (multimodal models)
  text          the transcribed problem only, no images (any model, text-only included)
  text_figures  the transcribed problem + the exam pages holding its figures (multimodal models)
All modes share the answer instructions, the JSON answer format and the checks, so their scores
differ only by input. Each problem is a separate run_pngs request, several at a time, and must
answer exactly the listed IDs with the listed types, so answers carry the dataset's IDs. Rate
limits and server errors are retried after waits; timeouts, transport and format failures get up
to MAX_ATTEMPTS attempts. A problem that still fails is left unanswered (the judges award 0 for its
parts) and recorded in provenance.json.

Output of one exam run: problems/<problem>/<attempt>/ (as run_pngs writes it), the merged
answers.json and provenance.json. Completed problems in the same run folder are reused on resume.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time

from jsonschema import ValidationError

from baseline_multimodal_harness import batch_common as common
from baseline_multimodal_harness.baseline_png_harness import exam_pages, run_pngs, validate_answers, write_json
from baseline_multimodal_harness.models import Settings
from baseline_multimodal_harness.recovery import retryable_api_error

INPUT_MODES = ("pages", "text", "text_figures")
INTRO = {
    "pages": """Answer Problem {problem} of the physics exam shown in the attached page images.
The images are the exam's cover page and the pages of this problem, in original page order; they
may also show parts of neighbouring problems, which you must not answer. Read the text, equations,
diagrams, and answer options directly from the images.""",
    "text": """Answer Problem {problem} of a physics exam, transcribed below.
Figures are not shown; where the text contains a bracketed figure description, rely on it and on
the problem text, make the most reasonable assumption if something is missing, and still answer.""",
    "text_figures": """Answer Problem {problem} of a physics exam, transcribed below. The exam pages that
contain this problem's figures are attached as images in page order; they may also show other
problems, which you must not answer. If no image is attached, the problem has no figure.""",
}
INSTRUCTIONS = r"""Return one JSON object with an "answers" array containing exactly these entries, in this order,
with each question_id and type copied exactly:
{parts}

Each entry has:
- "question_id" and "type" as listed above.
- "answer": for multiple choice, ONLY the selected option label in lowercase,
  as printed ("a", "b", "iii", etc.), with no explanation; if the question asks
  for every correct option, give all selected labels comma-separated ("a,c").
  For free response, provide the answer in the exam's language, including the
  derivation or justification requested, final expressions and units. Express
  mathematics using LaTeX strings with backslashes properly escaped for JSON.
  For a requested sketch, describe its geometry, axes, labels, and essential
  features precisely in words.

Do not include grades, rubrics, or copied questions.
Return valid JSON only, without Markdown fences or commentary.
"""
RETRY_NOTE = """
Your previous reply could not be used. Return exactly the listed entries, each question_id once
with its listed type, as one valid JSON object. Double every LaTeX backslash inside JSON strings.
"""
MAX_ATTEMPTS = 3
TRANSIENT_WAITS = (30, 60, 120, 240)  # seconds, for HTTP 429 and 5xx; not counted as attempts
POLICY = {"version": 1, "max_attempts": MAX_ATTEMPTS, "transient_waits": list(TRANSIENT_WAITS),
          "failed_problem": "left unanswered; the judges award 0 for its parts"}


def prompt_template(mode: str = "pages") -> str:
    """Fixed text of a mode's prompt (fingerprinted by run_benchmark)."""
    return INTRO[mode] + ("\n\n{problem_text}" if mode != "pages" else "") + "\n\n" + INSTRUCTIONS


def map_path(folder: Path) -> Path:
    return folder / "problem_pages.json"


def load_map(folder: Path, references: list[dict], mode: str = "pages") -> dict:
    """The page map, checked against the reference's IDs and types; only those two fields are compared."""
    data = json.loads(map_path(folder).read_text(encoding="utf-8"))
    parts = [(p["question_id"], p["type"]) for problem in data["problems"] for p in problem["parts"]]
    if parts != [(r["question_id"], r["type"]) for r in references]:
        raise ValueError("Page map parts differ from the prepared reference")
    count = len(exam_pages(folder))
    if data["page_count"] != count or any(not problem["pages"] or not all(1 <= n <= count for n in problem["pages"])
                                          for problem in data["problems"]):
        raise ValueError("Page map does not fit the rendered exam pages")
    if mode != "pages" and any("question" not in p for problem in data["problems"] for p in problem["parts"]):
        raise ValueError("Page map has no problem text; rerun prepare_from_dataset.py")
    return data


def problem_text(problem: dict) -> str:
    """The problem as a student reads it, from the dataset transcription."""
    points = sum(p["max_points"] for p in problem["parts"])
    lines = [f"Problem {problem['problem_id']}" + (f": {problem['title']}" if problem.get("title") else "")
             + f" ({points:g} points)", ""]
    if problem.get("context", "").strip():
        lines += [problem["context"].strip(), ""]
    for part in problem["parts"]:
        lines.append(f"Part [{part['question_id']}] ({part['max_points']:g} points):")
        lines.append(part["question"].strip())
        lines += [f"  ({key}) {text}" for key, text in (part.get("options") or {}).items()]
        lines.append("")
    return "\n".join(lines).strip()


def problem_prompt(problem: dict, mode: str = "pages") -> str:
    title = f" ({problem['title']})" if problem.get("title") else ""
    parts = "\n".join(f'- "{p["question_id"]}": {p["type"]}, {p["max_points"]:g} points' for p in problem["parts"])
    text = prompt_template(mode).replace("{problem}", problem["problem_id"] + title).replace("{parts}", parts)
    return text.replace("{problem_text}", problem_text(problem)) if mode != "pages" else text


def problem_validator(problem: dict):
    expected = sorted((p["question_id"], p["type"]) for p in problem["parts"])
    def validate(value, *, exam_id: str = "") -> None:
        validate_answers(value, exam_id=exam_id)
        if sorted((a["question_id"], a["type"]) for a in value["answers"]) != expected:
            raise ValueError("Answers must cover exactly the listed question IDs with the listed types")
    return validate


def completed_attempt(base: Path, validate) -> Path | None:
    for path in sorted(base.glob("*/answers.json")):
        try:
            if json.loads(path.with_name("provenance.json").read_text(encoding="utf-8"))["status"] == "completed":
                validate(json.loads(path.read_text(encoding="utf-8")))
                return path
        except (OSError, KeyError, ValueError, ValidationError):
            continue
    return None


def answer_problem(folder: Path, problem: dict, base: Path, *, model: str, settings: Settings,
                   mode: str = "pages") -> dict:
    """One problem's answers, or a failure record; reuses a completed attempt in `base`."""
    validate = problem_validator(problem)
    previous = completed_attempt(base, validate)
    if previous:
        return {"status": "completed", "reused": True, "attempts": [str(previous.parent)],
                "answers": json.loads(previous.read_text(encoding="utf-8"))["answers"]}
    pages = exam_pages(folder)
    shown = {"pages": problem["pages"], "text": [], "text_figures": problem.get("figure_pages", [])}[mode]
    chosen = [pages[n - 1] for n in shown]
    labels = [f"Exam page {n}/{len(pages)}" for n in shown]
    prompt, waits, failures, attempts = problem_prompt(problem, mode), list(TRANSIENT_WAITS), 0, []
    while True:
        attempt = base / common.run_id()
        attempts.append(str(attempt))
        try:
            result = run_pngs(folder, chosen, attempt, model=model, settings=settings, validator=validate,
                              prompt=prompt + (RETRY_NOTE if failures else ""), page_labels=labels,
                              require_pages=mode == "pages")
            return {"status": "completed", "attempts": attempts,
                    "answers": json.loads(result.read_text(encoding="utf-8"))["answers"]}
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if status is not None and (status == 429 or status >= 500) and waits:
                wait = waits.pop(0)
                print(f"  Problem {problem['problem_id']}: HTTP {status}; retrying in {wait} s", flush=True)
                time.sleep(wait)
                continue
            failures += 1
            if failures >= MAX_ATTEMPTS or not (isinstance(exc, (ValueError, ValidationError)) or retryable_api_error(exc)):
                print(f"  Problem {problem['problem_id']}: failed ({type(exc).__name__}); left unanswered", flush=True)
                return {"status": "failed", "error_type": type(exc).__name__, "attempts": attempts}
            print(f"  Problem {problem['problem_id']}: {type(exc).__name__}; attempt {failures + 1}/{MAX_ATTEMPTS}", flush=True)


def answer_exam(folder: Path, references: list[dict], run_dir: Path, *, model: str, settings: Settings,
                workers: int = 4, mode: str = "pages") -> Path:
    """Answer every problem (`workers` at a time) and merge into run_dir/answers.json."""
    if mode not in INPUT_MODES:
        raise ValueError(f"Unknown input mode: {mode}")
    page_map = load_map(folder, references, mode)
    names = [re.sub(r"[^\w.-]+", "_", p["problem_id"]) for p in page_map["problems"]]
    if len(set(names)) != len(names):
        raise ValueError("Problem IDs collide as folder names")
    settings.request_options(model)
    run_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    def one(item):
        problem, name = item
        shown = {"pages": problem["pages"], "text": [], "text_figures": problem.get("figure_pages", [])}[mode]
        print(f"  Problem {problem['problem_id']}: {len(problem['parts'])} parts, pages {shown}", flush=True)
        return answer_problem(folder, problem, run_dir / "problems" / name, model=model, settings=settings, mode=mode)
    with ThreadPoolExecutor(max(1, min(workers, len(names)))) as pool:
        results = list(pool.map(one, zip(page_map["problems"], names)))
    answers = [a for r in results if r["status"] == "completed" for a in r["answers"]]
    failed = [p for p, r in zip(page_map["problems"], results) if r["status"] != "completed"]
    provenance = {"run_id": run_dir.name, "mode": "per_problem", "input": mode, "requested_model": model,
                  "settings": settings.record(model), "policy": POLICY, "started_utc": started,
                  "finished_utc": datetime.now(timezone.utc).isoformat(),
                  "page_map_sha256": common.digest(map_path(folder)),
                  "problems": [{"problem_id": p["problem_id"], "pages": p["pages"],
                                **{k: v for k, v in r.items() if k != "answers"}}
                               for p, r in zip(page_map["problems"], results)],
                  "failed_problems": [p["problem_id"] for p in failed],
                  "unanswered_question_ids": [part["question_id"] for p in failed for part in p["parts"]],
                  "answer_count": len(answers)}
    if not answers:
        write_json(run_dir / "provenance.json", {**provenance, "status": "failed"})
        raise ValueError("No problem was answered")
    value = {"answers": answers}
    validate_answers(value)
    write_json(run_dir / "answers.json", value)
    write_json(run_dir / "provenance.json", {**provenance, "status": "completed"})
    print(f"Saved {len(answers)} answers from {len(results) - len(failed)}/{len(results)} problems: "
          f"{run_dir / 'answers.json'}", flush=True)
    return run_dir / "answers.json"
