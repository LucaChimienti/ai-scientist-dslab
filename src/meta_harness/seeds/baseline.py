"""Seed: the baseline. One request with today's text-mode prompt in JSON mode; up to 3 attempts, the
later ones with the retry note (as per_problem.py does)."""

RETRY_NOTE = """
Your previous reply could not be used. Return exactly the listed entries, each question_id once
with its listed type, as one valid JSON object. Double every LaTeX backslash inside JSON strings.
"""


def solve(problem, model, tools):
    prompt = tools.default_prompt()
    reason = "no attempt"
    for attempt in range(3):
        try:
            text = model.chat(prompt + (RETRY_NOTE if attempt else ""), json=True)
            answers = tools.parse_json(text)
        except Exception as exc:  # a failed call or unreadable reply: try again
            reason = str(exc)[:200]
            continue
        reason = tools.validate(answers)
        if reason is None:
            return answers
    raise ValueError(f"no valid answers after 3 attempts ({reason})")
