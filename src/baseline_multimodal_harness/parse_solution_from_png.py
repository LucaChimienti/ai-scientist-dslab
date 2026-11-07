"""Extract official answers from ordered exam + solution PNGs (batch default: GLM 5.3 Flash, high).

Usage:
  python src/baseline_multimodal_harness/parse_solution_from_png.py --dry-run
  python -u src/baseline_multimodal_harness/parse_solution_from_png.py --exam-dir data/items/PhysikI/wq2npp8i

Reads all exam PNGs followed by all solution PNGs; never reads model-generated answers.
Writes answers.json with question text, official answers, maximum points and partial-credit steps under
<exam-dir>/solutions_<model-name>/<UTC run id>/, together with streamed raw
output, reasoning, the prompt, image hashes, settings, and token usage.
Defaults: high reasoning, 65536 output tokens, no automatic retries.
Extraction is model-generated and requires review before use as a gold key.
"""
from __future__ import annotations

import sys
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

from jsonschema import Draft202012Validator

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from baseline_multimodal_harness.baseline_png_harness import ANSWER_SCHEMA, exam_pages, main as run_png_harness

from baseline_multimodal_harness.scoring_rules import is_binary_one_point

SOLUTION_SCHEMA = deepcopy(ANSWER_SCHEMA)
SOLUTION_SCHEMA["properties"]["grading_notes"] = {"type": "string"}
SOLUTION_SCHEMA["properties"]["exam_grading_rules"] = {"type": "string"}
SOLUTION_SCHEMA["properties"]["printed_total_points"] = {"type": ["number", "null"], "minimum": 0}
_entry = SOLUTION_SCHEMA["properties"]["answers"]["items"]
_entry["required"] += ["question", "max_points", "partial_credit", "grading_notes"]
_entry["properties"].update({
    "question": {"type": ["string", "null"], "minLength": 1},
    "max_points": {"type": ["number", "null"], "minimum": 0},
    "partial_credit": {
        "type": "array",
        "items": {
            "type": "object", "additionalProperties": False,
            "required": ["description", "points"],
            "properties": {
                "description": {"type": "string", "minLength": 1},
                "points": {"type": ["number", "null"], "minimum": 0},
            },
        },
    },
    "grading_notes": {"type": "string"},
    "dependencies": {"type": "array", "uniqueItems": True, "items": {"type": "string", "minLength": 1}},
    # Optional; set by prepare_from_dataset.py. Groups items into problems for per-problem grading
    # (otherwise the leading number of question_id is used).
    "problem_id": {"type": "string", "minLength": 1},
})
_entry["allOf"][0]["then"]["properties"]["partial_credit"] = {"maxItems": 0}

PROMPT = r"""Extract the official answers to every question and sub-question from
the attached physics EXAM and official SOLUTION page images. Two explicitly
labelled document groups are supplied: all EXAM pages in original order, followed
by all SOLUTION pages in original order. Page numbering restarts for each group.
Match questions across documents by their printed identifiers, not page numbers.
Use the EXAM as the primary source for complete question text, shared context,
figures, answer options, and printed maximum points. Use the SOLUTION as the
source for official answers and partial-credit rules. Fill missing question text
or maxima in the solution sheet from the exam. If only one document explicitly
supplies a maximum, use it. If explicit maxima conflict, prefer the exam's printed
sub-question maximum and record both values and their sources in grading_notes.
Never invent a per-question allocation from an overall exam/problem total.
Do not treat unmarked exam options or blank answer boxes as official answers.
This is transcription of the supplied official solution, not an attempt to solve
the exam independently. Read the text, equations, diagrams, and marked choices
directly from the images. Do not correct, replace, or invent official answers.

Return one JSON object with an "answers" array, in exam order. Each entry has:
- "question_id": the printed hierarchical identifier plus sub-question letter,
  e.g. "1.2c" or "3b". Use separate entries for separately labelled sub-questions.
- "type": "multiple_choice" or "free_response".
- "question": faithfully transcribe the complete original sub-question text
  in its original language, including all requested tasks, conditions, units,
  and hints. Include the shared problem statement/setup and definitions needed
  to understand this sub-question independently; repeat that context in each
  affected entry. Preserve variable case and mathematics as properly escaped
  LaTeX. For multiple choice, include every labelled answer option. Keep
  question wording separate from the official worked solution in "answer".
  Preserve references to figures; add a clearly labelled [FIGURE: description]
  of the relevant diagram visible in the supplied images, including labels,
  axes, and geometry, so the text-only evaluator has its visual context.
  Do not reconstruct a missing question from its answer. If question text is
  absent or illegible, use null and explain the limitation in grading_notes.
- "answer": for multiple choice, ONLY the official option label in lowercase,
  as printed ("a", "b", "iii", etc.), with no explanation; if several options
  are officially correct, all of them comma-separated ("a,c"). Identify it from
  explicit answer markings, the official answer grid, or bold option formatting;
  do not choose an option by solving the question yourself. For free response,
  faithfully transcribe the official worked solution for that sub-question in
  its original language, preserving derivations, final expressions, units,
  signs, and variable case. Express mathematics using LaTeX strings with
  backslashes properly escaped for JSON. For a solution sketch, describe the
  actual geometry, axes, labels, and essential features shown in words.
- "max_points": the maximum points printed for THIS sub-question, as a JSON
  number (e.g. 1, 2, 0.5). Do not assign the whole problem's points to every part.
  Check BOTH documents before marking it missing. If absent or illegible in
  both documents, use null and explain in grading_notes.
- "partial_credit": for free response, an ordered array of the official
  scoring steps, each with "description" (what earns credit, including the
  relevant formula or result) and "points" (a JSON number). Read the grading
  marks beside the official solution steps, including red/bold marks and
  fractional points: 1/2 becomes 0.5. Distinguish grading marks from equation
  numbers, sub-question labels, and physical quantities. Preserve the official
  allocation; do not invent, redistribute, or infer points for unmarked steps.
  If an explicit scoring criterion has no readable allocation, use null for
  its points and explain in grading_notes. If no partial-credit breakdown is
  supplied, use an empty array and explain that it is not supplied. Exception:
  for a one-point item with no printed partial-credit rules or ambiguity, use
  an empty array and empty grading_notes; the benchmark scores it 0 or 1.
  Preserve any explicit fractional-credit rules even for one-point items. For
  multiple choice, always use an empty array.
- "grading_notes": a string recording missing/ambiguous allocations, official
  alternative-credit rules, caps, or inconsistencies; otherwise "". Do not
  count alternative methods as cumulative extra credit. If the extracted
  partial-credit points do not sum to max_points, report the discrepancy here
  rather than changing the official marks to force agreement.
- "dependencies": the question_ids of EARLIER entries whose result this
  sub-question explicitly uses (e.g. "using your result from (a)", "mit dem
  Ergebnis aus b)"), in exam order; [] otherwise. Do not infer dependencies
  from topic similarity alone.

Also return these top-level fields next to "answers":
- "exam_grading_rules": exam-wide marking rules printed in either document,
  faithfully transcribed in the original language: follow-through / Folgefehler
  policy, multiple-choice rules (e.g. several correct options, penalties for
  wrong marks), rules on units, rounding or alternative methods. "" if none are
  printed. Do not invent rules and do not put transcription remarks here.
- "printed_total_points": the total maximum points printed on the exam, as a
  JSON number, or null if no total is printed. If it differs from the sum of
  the sub-question maxima, explain the discrepancy in top-level grading_notes.
- "grading_notes": top-level remarks about the transcription itself (sources,
  conflicts between documents, limitations); "" if none.

These are available points and official partial-credit rules, not grades
awarded to a student or model. Example shape (illustrative only):
{"exam_grading_rules":"","printed_total_points":2,"grading_notes":"",
"answers":[{"question_id":"2a","type":"free_response",
"question":"Original setup and complete sub-question...",
"answer":"Official worked solution...","max_points":2,
"partial_credit":[{"description":"Correct setup","points":0.5},
{"description":"Derivation and final result","points":1.5}],"grading_notes":"",
"dependencies":[]}]}

Keep each answer attached to its original question identifier, including when
the solution continues on another page. Copy free-response solution text fully;
do not abbreviate with ellipses or fill in absent derivations. Mark illegible
free-response passages as [illegible] rather than guessing.
Include each actual sub-question once. Cover sheets and repeated answer-grid
labels are not additional questions. Put point marks in the dedicated grading
fields rather than embedding them in answer text. Put the original question
statement only in "question". Do not include model-generated alternative solutions.
JSON escaping: inside JSON strings write every LaTeX backslash doubled (\\frac,
\\nu, \\theta, \\left), because a single backslash before f, n, t, b or r is
silently read as a control character. Apply this mechanically while writing the
output; do not plan, list or check the escaping command by command in your reasoning.
Return valid JSON only, without Markdown fences or commentary.
"""


def validate_solutions(value: dict, *, exam_id: str = "") -> None:
    Draft202012Validator(SOLUTION_SCHEMA).validate(value)
    ids = [a["question_id"].strip() for a in value["answers"]]
    if any(not i for i in ids) or len(ids) != len(set(ids)):
        raise ValueError("Question IDs must be nonempty and unique")
    for answer in value["answers"]:
        if not answer["answer"].strip():
            raise ValueError("Answers must not be blank")
        if isinstance(answer["question"], str) and not answer["question"].strip():
            raise ValueError("Question text must not be blank; use null with grading_notes if unavailable")
        steps = answer["partial_credit"]
        if any(not step["description"].strip() for step in steps):
            raise ValueError("Partial-credit descriptions must not be blank")
        missing = (answer["question"] is None or answer["max_points"] is None or
                   (answer["type"] == "free_response" and not steps and not is_binary_one_point(answer)) or
                   any(step["points"] is None for step in steps))
        mismatch = False
        if steps and answer["max_points"] is not None and all(s["points"] is not None for s in steps):
            total = sum((Decimal(str(s["points"])) for s in steps), Decimal(0))
            mismatch = total != Decimal(str(answer["max_points"]))
        if (missing or mismatch) and not answer["grading_notes"].strip():
            raise ValueError(f"{answer['question_id']}: missing/inconsistent points need grading_notes")
    earlier = set()
    for answer in value["answers"]:
        unknown = [d for d in answer.get("dependencies", []) if d not in earlier]
        if unknown:
            raise ValueError(f"{answer['question_id']}: dependencies must name earlier question IDs, not {unknown}")
        earlier.add(answer["question_id"])
    total = value.get("printed_total_points")
    maxima = [a["max_points"] for a in value["answers"]]
    if total is not None and None not in maxima and Decimal(str(total)) != sum((Decimal(str(m)) for m in maxima), Decimal(0)) \
            and not value.get("grading_notes", "").strip():
        raise ValueError("printed_total_points differs from the sum of maxima; explain it in top-level grading_notes")


def solution_inputs(exam_dir: Path) -> tuple[list[Path], list[str]]:
    """All exam pages, then all official solution pages, with document-local labels."""
    pages, labels = [], []
    for prefix in ("exam", "solution"):
        group = exam_pages(exam_dir, prefix)
        pages.extend(group)
        labels.extend(f"{prefix.upper()} page {index}/{len(group)}" for index in range(1, len(group) + 1))
    return pages, labels


def main() -> int:
    return run_png_harness(page_prefix="solution", prompt=PROMPT,
                           output_prefix="solutions", description=__doc__,
                           answer_schema=SOLUTION_SCHEMA, validator=validate_solutions, include_exam=True)


if __name__ == "__main__":
    sys.exit(main())
