"""Seed: computation with a Python tool. The model writes a sympy/numpy script for the problem's
derivations and numbers; it runs in the sandbox (one fix if it fails); the answer request then shows the
script and its output as material to check, not as the truth."""
import re

SCRIPT = """Write one self-contained Python script that works out this physics exam problem with sympy
(and numpy if useful): set up the equations, solve them symbolically where the answer is an expression,
substitute numbers where a numerical value is asked, and print every result labelled with its part ID.
Multiple-choice parts can be checked by computing the quantity the options differ in.

{problem}

Reply with the script only, in one ```python code block."""

FIX = """The script failed. Error output:
{error}

Reply with the corrected complete script only, in one ```python code block."""


def code_block(text):
    match = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return match.group(1) if match else text


def solve(problem, model, tools):
    material = ""
    try:
        ask = SCRIPT.format(problem=tools.problem_text())
        reply = model.chat(ask)
        result = tools.python(code_block(reply))
        if not result["ok"]:
            reply = model.chat([{"role": "user", "content": ask}, {"role": "assistant", "content": reply},
                                {"role": "user", "content": FIX.format(error=result["stderr"][-3000:])}])
            result = tools.python(code_block(reply))
        if result["ok"] and result["stdout"].strip():
            material = ("\n\nA Python script written for this problem and its output (it may contain mistakes; "
                        "check its results against your own reasoning and keep the derivation in your answers):\n"
                        "```python\n" + code_block(reply).strip() + "\n```\nOutput:\n" + result["stdout"].strip())
    except Exception:
        material = ""
    prompt = tools.default_prompt() + material
    for _ in range(3):
        try:
            answers = tools.parse_json(model.chat(prompt, json=True))
        except Exception:
            continue
        if tools.validate(answers) is None:
            return answers
    raise ValueError("no valid answers")
