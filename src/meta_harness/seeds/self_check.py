"""Seed: solve, critique, revise. A first answer with the baseline prompt; the model then checks it part by
part (re-derivation, units, limiting cases, arithmetic, whether the question is answered); a last request
writes corrected answers. Falls back to the first answer when the revision is unusable."""
import json

CRITIQUE = """You are checking a proposed solution to a physics exam problem.

{problem}

Proposed answers (JSON):
{answers}

Check every part carefully: re-derive the key steps, check units and dimensions, limiting and special
cases, signs, arithmetic, and whether the answer gives what the question asks for (expression, number
with unit, choice). For each part, say whether it is correct; if not, explain precisely what is wrong and
what the correct result is. Be concise."""

REVISE = """Here is a physics exam problem, a proposed solution and a review of it.

{problem}

Proposed answers (JSON):
{answers}

Review:
{review}

Write the final answers. Fix the parts the review shows to be wrong (verify the review's claims
yourself; it can be mistaken), keep the correct parts.

{format}"""


def first_answer(model, tools):
    prompt = tools.default_prompt()
    for _ in range(3):
        try:
            answers = tools.parse_json(model.chat(prompt, json=True))
        except Exception:
            continue
        if tools.validate(answers) is None:
            return answers
    raise ValueError("no valid first answer")


def solve(problem, model, tools):
    answers = first_answer(model, tools)
    shown = json.dumps(answers, ensure_ascii=False, indent=1)
    try:
        review = model.chat(CRITIQUE.format(problem=tools.problem_text(), answers=shown))
        revised = tools.parse_json(model.chat(REVISE.format(problem=tools.problem_text(), answers=shown,
                                                            review=review, format=tools.answer_format()), json=True))
    except Exception:
        return answers
    return revised if tools.validate(revised) is None else answers
