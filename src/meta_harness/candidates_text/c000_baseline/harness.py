"""c000 (text search): a copy of the baseline per-problem harness on the text input
(baseline_multimodal_harness/per_problem.py, mode "text"), the text counterpart of candidates/c000_baseline.

Same prompt text as the benchmark's text mode (the problem as transcribed, with its figure descriptions),
no images, the same JSON request, the same check, and up to 3 attempts (the later ones with the fixed
retry note). A time or token limit is retried once at effort low when the model has an effort control;
Apertus, Mistral and Gemma have none. A unit test checks that the prompt equals
per_problem.problem_prompt(problem, "text"). Copy this folder to start a new candidate; never edit an
evaluated candidate.
"""
from meta_harness.api import CallError, lower_effort, parse_json

META = {
    "name": "c000_baseline",
    "parent": None,
    "rationale": "Reference: the baseline per-problem text harness, unchanged.",
    "helpers": [],
    # One setting for all models; the setup (api.SETUP_DEFAULTS / SETUP_FIXED) sets temperature 1.0 and thinking.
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
RETRY_NOTE = """
Your previous reply could not be used. Return exactly the listed entries, each question_id once
with its listed type, as one valid JSON object. Double every LaTeX backslash inside JSON strings.
"""
MAX_ATTEMPTS = 3


def problem_prompt(problem: dict, text: str) -> str:
    title = f" ({problem['title']})" if problem.get("title") else ""
    parts = "\n".join(f'- "{p["question_id"]}": {p["type"]}, {p["max_points"]:g} points' for p in problem["parts"])
    template = INTRO + "\n\n{problem_text}" + "\n\n" + INSTRUCTIONS
    filled = template.replace("{problem}", problem["problem_id"] + title).replace("{parts}", parts)
    return filled.replace("{problem_text}", text)


def answer_problem(ctx) -> dict:
    prompt = problem_prompt(ctx.problem, ctx.problem_text())
    fallback = lower_effort(ctx.target, ctx.settings)
    settings, fell_back, failures = ctx.settings, False, 0
    while True:
        try:
            reply = ctx.call(prompt + (RETRY_NOTE if failures else ""), (),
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
