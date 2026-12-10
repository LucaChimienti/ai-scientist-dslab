"""A baseline answer followed by a fresh calculation-and-revision pass."""
import json

from meta_harness.api import CallError, parse_json


META = {
    "name": "c004_verify_revise",
    "parent": "c000_baseline",
    "rationale": "A second independent check targets the common unsupported assertions, arithmetic slips, wrong quantities, and otherwise completed but damaged equations.",
    "helpers": [],
    "settings": {"default": {}},
}


INTRO = """Answer Problem {problem} of a physics exam, transcribed below.
Figures are not shown; where the text contains a bracketed figure description, rely on it and on
the problem text, make the most reasonable assumption if something is missing, and still answer."""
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


def part_list(ctx) -> str:
    return "\n".join(
        f'- "{p["question_id"]}": {p["type"]}, {p["max_points"]:g} points'
        for p in ctx.parts
    )


def initial_prompt(ctx) -> str:
    title = f' ({ctx.problem["title"]})' if ctx.problem.get("title") else ""
    intro = INTRO.replace("{problem}", ctx.problem_id + title)
    instructions = INSTRUCTIONS.replace("{parts}", part_list(ctx))
    return intro + "\n\n" + ctx.problem_text() + "\n\n" + instructions


def revision_prompt(ctx, value: dict, error: str = "") -> str:
    repair = f"\nThe previous revision was unusable: {error}\nBe concise and repair the response format." if error else ""
    return f"""Independently check and, where needed, correct the proposed solution to this problem.
Recalculate important steps instead of trusting their conclusions. Ensure that every
answer addresses its own part and uses that part's definitions. For requested proofs
or derivations, include substantive intermediate equations rather than an assertion.
Check signs, factors, special cases, units, and cross-references. Keep correct work;
replace wrong, contradictory, empty, or unfinished work. Multiple-choice answers
remain labels only. Do not invent information absent from the transcription, but
make a reasonable assumption when visual material is unavailable.

PROBLEM:
{ctx.problem_text()}

PROPOSED ANSWER OBJECT:
{json.dumps(value, ensure_ascii=False)}

Return the complete revised answer as one JSON object with an "answers" array
containing exactly these entries in this order:
{part_list(ctx)}

Copy the identifiers and types exactly. Use finished answers in the examination
language and JSON-escaped LaTeX. Return no Markdown or commentary.{repair}"""


def initial_answer(ctx) -> dict:
    prompt = initial_prompt(ctx)
    error = ""
    for attempt in range(3):
        try:
            reply = ctx.call(
                prompt + error, (), json_mode=True, label=f"answer_{attempt + 1}",
            )
            if not reply.complete:
                raise ValueError(f"Incomplete response: finish_reason={reply.finish_reason!r}")
            value = parse_json(reply.text)
            ctx.validate(value)
            return value
        except (CallError, ValueError) as exc:
            error = f"""

The previous response was unusable ({exc}). Return all listed entries once, as one
complete valid JSON object, with escaped LaTeX and no extra commentary.
"""
    raise ValueError("No valid initial answer.")


def answer_problem(ctx) -> dict:
    original = initial_answer(ctx)
    candidate = original
    error = ""
    for attempt in range(2):
        try:
            reply = ctx.call(
                revision_prompt(ctx, candidate, error), (), json_mode=True,
                max_tokens=14000, label=f"verify_{attempt + 1}",
            )
            if not reply.complete:
                raise ValueError(f"Revision was cut off: finish_reason={reply.finish_reason!r}")
            value = parse_json(reply.text)
            ctx.validate(value)
            return value
        except (CallError, ValueError) as exc:
            error = str(exc)
    return original
