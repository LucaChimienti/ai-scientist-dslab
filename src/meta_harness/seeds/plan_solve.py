"""Seed: plan, then solve. The model first writes a plan (principles, given and unknown quantities,
equations and steps per part, no final results); the answer request then includes that plan."""

PLAN = """Read this physics exam problem and write a plan for solving it. Do not compute final results yet.

{problem}

For each part: name the physical principles and laws that apply, the given and unknown quantities, the
equations to use and the order of the steps, and any results from earlier parts that it needs. Note
traps (signs, units, approximations, what exactly is asked)."""


def solve(problem, model, tools):
    try:
        plan = model.chat(PLAN.format(problem=tools.problem_text()))
    except Exception:
        plan = ""
    prompt = tools.default_prompt()
    if plan.strip():
        prompt += "\n\nA plan written for this problem (follow it where it is right):\n" + plan.strip()
    for _ in range(3):
        try:
            answers = tools.parse_json(model.chat(prompt, json=True))
        except Exception:
            continue
        if tools.validate(answers) is None:
            return answers
    raise ValueError("no valid answers")
