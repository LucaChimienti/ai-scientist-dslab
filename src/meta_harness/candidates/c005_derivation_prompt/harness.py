"""Strengthen derivation, answer-completeness, and printed-label instructions only."""
from meta_harness.api import CallError, parse_json

META = {
    "name": "c005_derivation_prompt",
    "parent": "c000_baseline",
    "rationale": "Grades on both targets repeatedly cite bare assertions, unrelated general theory, missing intermediate steps, undefined symbols, and invented option labels; test a more explicit solution contract while retaining the baseline request structure.",
    "helpers": [],
    "settings": {"default": {}},
}

INTRO = """Answer Problem {problem} of the physics exam shown in the attached page images.
Read the relevant text, equations, diagrams, and every answer option directly from the images.
The pages can contain neighboring problems: solve only the requested problem and subparts."""
INSTRUCTIONS = r"""Return one JSON object with an "answers" array containing exactly these entries, in this order,
with question_id and type copied exactly:
{parts}

For every free-response entry, write a short but complete solution in the exam's language:
1. State what is to be found and introduce the symbols you use.
2. Start from the relevant physical law or given relation and show the important intermediate steps.
3. End with the requested explicit expression or numerical result, with units when applicable.
Answer the actual subquestion rather than giving generic theory, and never merely restate a target
formula. Define substituted values and check dimensions, signs, and limiting cases briefly. If a
sketch is requested, describe its axes, labels, shape, and important features precisely in words.

For multiple choice, inspect the options printed for that exact subpart. Return only their exact
lowercase labels, including labels such as w/f when those are printed. Never invent a,b,c labels,
option numbers, or formulas as labels. For multiple selections use comma-separated labels without
spaces. Do not add explanations to multiple-choice answers.

Give a definite best answer to every listed part; do not use placeholders or copied questions.
Use coherent prose and properly escaped LaTeX inside JSON strings. Return valid JSON only, without
Markdown fences or commentary.
"""
RETRY_NOTE = """
The previous reply was incomplete or did not follow the answer schema. Return exactly all listed
entries once, with the listed question_id and type, as valid JSON. Keep every derivation readable,
use only printed option labels, and double every LaTeX backslash inside JSON strings.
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
