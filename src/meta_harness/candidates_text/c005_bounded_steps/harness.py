"""One bounded request with explicit, non-speculative derivation requirements."""
from meta_harness.api import CallError, parse_json


META = {
    "name": "c005_bounded_steps",
    "parent": "c000_baseline",
    "rationale": "Explicit intermediate-step and completeness rules plus a token bound target assertion-only responses, mid-sentence endings, and speculative loops without extra calls.",
    "helpers": [],
    "settings": {"default": {"max_tokens": 10000}},
}


INTRO = """Answer Problem {problem} of a physics exam from its transcription.
Use every relevant verbal figure description together with the given text. If a
needed visual detail is not described, state the most reasonable assumption and
continue with a definite answer."""
INSTRUCTIONS = r"""Answer all listed parts in order. Keep distinct tasks and their definitions separate,
even when they appear under the same problem heading. Budget your work according
to each part's points so that every answer is complete.

For each free response, write a self-contained answer in the exam's language:
- identify the relevant governing principle and show the important intermediate
  equations or tests whenever a derivation, proof, calculation, or justification
  is requested; do not merely restate a requested formula or assert the conclusion;
- carry calculations through to explicit final expressions, including requested
  numerical values, signs, directions, and units;
- when only a result is requested, respect that instruction and omit unnecessary
  derivation; for a sketch, describe axes, geometry, labels, and crucial features;
- be concise and decisive. Do not cycle through alternative guesses, discuss why
  the task seems impossible, or leave an unfinished sentence or equation.

For multiple choice, check the option against the problem, but put ONLY its selected
lowercase label in "answer" (for example "a" or "iii"). If every correct option was
requested, give all selected labels comma-separated with no explanation.

Return one JSON object with an "answers" array containing exactly these entries,
in this order, copying each question_id and type exactly:
{parts}

Each entry has exactly "question_id", "type", and "answer". Express mathematics
with LaTeX strings whose backslashes are properly escaped for JSON. Do not include
copied questions, commentary, or Markdown fences; return valid JSON only.
"""
RETRY_NOTE = r"""
The previous response was unusable. Return every requested part as a complete,
concise answer in one valid JSON object. Repair missing or unfinished entries,
exact identifiers, JSON quoting, and doubled LaTeX backslashes. Do not spend the
response on deliberation or copied problem text.
"""
MAX_ATTEMPTS = 3


def problem_prompt(ctx) -> str:
    title = f' ({ctx.problem["title"]})' if ctx.problem.get("title") else ""
    parts = "\n".join(
        f'- "{p["question_id"]}": {p["type"]}, {p["max_points"]:g} points'
        for p in ctx.parts
    )
    return (INTRO.replace("{problem}", ctx.problem_id + title) + "\n\n" +
            ctx.problem_text() + "\n\n" + INSTRUCTIONS.replace("{parts}", parts))


def answer_problem(ctx) -> dict:
    prompt = problem_prompt(ctx)
    failures = 0
    while True:
        try:
            reply = ctx.call(
                prompt + (RETRY_NOTE if failures else ""), (), json_mode=True,
                label=f"answer_{failures + 1}",
            )
            if not reply.complete:
                raise ValueError(f"Incomplete response: finish_reason={reply.finish_reason!r}")
            value = parse_json(reply.text)
            ctx.validate(value)
            return value
        except (CallError, ValueError):
            failures += 1
            if failures >= MAX_ATTEMPTS:
                raise
