"""Test lower-temperature decoding with the baseline's single-request structure."""
from meta_harness.api import CallError, parse_json

META = {
    "name": "c001_low_temperature",
    "parent": "c000_baseline",
    "rationale": "Both targets produce garbled prose, malformed formulas, and inconsistent choices at temperature 1.0; test whether lower-temperature decoding improves coherence without changing the task.",
    "helpers": [],
    "settings": {"default": {"temperature": 0.2}},
}

INTRO = """Answer Problem {problem} of the physics exam shown in the attached page images.
The images are the exam's opening pages (cover, instructions and any formula sheet, up to the
first problem) and the pages of this problem, in original page order; they may also show parts of
other problems, which you must not answer. Read the text, equations, diagrams, and answer options
directly from the images."""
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


def problem_prompt(problem):
    title = f" ({problem['title']})" if problem.get("title") else ""
    parts = "\n".join(f'- "{p["question_id"]}": {p["type"]}, {p["max_points"]:g} points'
                      for p in problem["parts"])
    return (INTRO + "\n\n" + INSTRUCTIONS).replace("{problem}", problem["problem_id"] + title).replace("{parts}", parts)


def answer_problem(ctx):
    prompt = problem_prompt(ctx.problem)
    failures = 0
    while True:
        try:
            reply = ctx.call(prompt + (RETRY_NOTE if failures else ""), ctx.problem_pages,
                             json_mode=True, label=f"answer_{failures + 1}")
            if not reply.complete:
                raise ValueError(f"Incomplete response: finish_reason={reply.finish_reason!r}")
            value = parse_json(reply.text)
            ctx.validate(value)
            return value
        except (CallError, ValueError):
            failures += 1
            if failures >= MAX_ATTEMPTS:
                raise
