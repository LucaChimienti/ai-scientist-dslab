"""c000: a copy of the baseline per-problem harness (baseline_multimodal_harness/per_problem.py, pages input).

Same prompt text, same images (the front matter and the problem's pages, labelled "Exam page n/N"),
same JSON request, the same check, and up to 3 attempts (the later ones with the fixed retry note).
A time or token limit is retried once at effort low when the model has an effort control; Apertus
and Gemma have none. For them, the setup rule in api.py applies instead: a thinking request that hits a
time limit is resent once to the non-thinking version. If that also fails, it counts as a failed attempt.
Copy this folder to start a new candidate; never edit an evaluated candidate.
"""
from meta_harness.api import CallError, lower_effort, parse_json

META = {
    "name": "c000_baseline",
    "parent": None,
    "rationale": "Reference: the baseline per-problem page-image harness, unchanged.",
    "helpers": [],
    # The targets run with thinking on, as in the benchmark v2 page batches. A time limit is resent once
    # to the non-thinking version by the client (api.THINKING_FALLBACK), not by this harness.
    "settings": {
        "CSCS-Inference/google/gemma-4-31B-it": {"thinking": "on"},
        "CSCS-Inference/swiss-ai/Apertus-v1.5-70B-thinking": {"thinking": "on"},
    },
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


def problem_prompt(problem: dict) -> str:
    title = f" ({problem['title']})" if problem.get("title") else ""
    parts = "\n".join(f'- "{p["question_id"]}": {p["type"]}, {p["max_points"]:g} points' for p in problem["parts"])
    return (INTRO + "\n\n" + INSTRUCTIONS).replace("{problem}", problem["problem_id"] + title).replace("{parts}", parts)


def answer_problem(ctx) -> dict:
    prompt = problem_prompt(ctx.problem)
    fallback = lower_effort(ctx.target, ctx.settings)
    settings, fell_back, failures = ctx.settings, False, 0
    while True:
        try:
            reply = ctx.call(prompt + (RETRY_NOTE if failures else ""), ctx.problem_pages,
                             settings=settings, json_mode=True, label=f"answer_{failures + 1}")
            if not reply.complete:
                raise ValueError(f"Incomplete response: finish_reason={reply.finish_reason!r}")
            value = parse_json(reply.text)
            ctx.validate(value)
            return value
        except (CallError, ValueError) as exc:
            limited = "TimeLimit" == type(exc).__name__ or "finish_reason='length'" in str(exc)
            if fallback and limited and not fell_back:
                settings, fell_back = fallback, True
                continue
            failures += 1
            if failures >= MAX_ATTEMPTS:
                raise
