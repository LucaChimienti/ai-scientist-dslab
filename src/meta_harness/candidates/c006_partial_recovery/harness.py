"""Recover valid subanswers and retry only unresolved entries with exact feedback."""
import re
from meta_harness.api import CallError, parse_json

META = {
    "name": "c006_partial_recovery",
    "parent": "c000_baseline",
    "rationale": "The baseline discards an entire problem when any entry is malformed: Mistral loses all eight parts of one screen problem despite mostly valid label output, and Apertus has a similar exact-ID failure; preserve valid entries, normalize harmless label spacing, and retry unresolved parts with the actual error and bad output.",
    "helpers": [],
    "settings": {"default": {}},
}

INTRO = """Answer Problem {problem} of the physics exam shown in the attached page images.
The images may also show parts of other problems, which you must not answer. Read all relevant text,
equations, diagrams, and answer options directly from the images."""
INSTRUCTIONS = r"""Return one JSON object with an "answers" array containing exactly these entries, in this order,
with each question_id and type copied exactly:
{parts}

Each entry has "question_id", "type", and "answer". For multiple choice, answer contains only the
printed lowercase option label; if every correct option is requested, give comma-separated labels
with no spaces. For free response, answer in the exam's language with the requested derivation or
justification, final expressions, and units. Describe requested sketches precisely in words. Escape
LaTeX backslashes correctly in JSON strings. Do not add placeholders, copied questions, Markdown,
or commentary.
"""
MAX_ATTEMPTS = 3


def base_prompt(ctx):
    title = f" ({ctx.problem['title']})" if ctx.problem.get("title") else ""
    parts = "\n".join(f'- "{p["question_id"]}": {p["type"]}, {p["max_points"]:g} points'
                      for p in ctx.parts)
    return (INTRO + "\n\n" + INSTRUCTIONS).replace("{problem}", ctx.problem_id + title).replace("{parts}", parts)


def normalize(ctx, value):
    if not isinstance(value, dict) or not isinstance(value.get("answers"), list):
        raise ValueError('The reply must contain an "answers" array.')
    entries = []
    for item in value["answers"]:
        if not isinstance(item, dict):
            continue
        answer = item.get("answer")
        if not isinstance(answer, str):
            continue
        answer = answer.strip()
        if item.get("type") == "multiple_choice":
            answer = re.sub(r"\s*,\s*", ",", answer.lower())
        entries.append({"question_id": item.get("question_id"), "type": item.get("type"), "answer": answer})
    return {"answers": entries}


def harvest(ctx, value, best):
    listed = {p["question_id"]: p["type"] for p in ctx.parts}
    for item in value["answers"]:
        qid, kind, answer = item["question_id"], item["type"], item["answer"]
        if qid in best or listed.get(qid) != kind or not answer:
            continue
        if kind == "multiple_choice" and not re.fullmatch(r"[a-z0-9]+(?:,[a-z0-9]+)*", answer):
            continue
        best[qid] = {"question_id": qid, "type": kind, "answer": answer}


def result(ctx, best):
    return {"answers": [best[p["question_id"]] for p in ctx.parts if p["question_id"] in best]}


def answer_problem(ctx):
    prompt = base_prompt(ctx)
    best, feedback = {}, ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if len(best) == len(ctx.parts):
            return result(ctx, best)
        reply = None
        try:
            reply = ctx.call(prompt + feedback, ctx.problem_pages, json_mode=True,
                             label=f"answer_{attempt}")
            if not reply.complete:
                raise ValueError(f"Incomplete response: finish_reason={reply.finish_reason!r}")
            value = normalize(ctx, parse_json(reply.text))
            try:
                ctx.validate(value)
            except ValueError as exc:
                error = str(exc)
            else:
                harvest(ctx, value, best)
                return result(ctx, best)
            harvest(ctx, value, best)
        except (CallError, ValueError) as exc:
            error = str(exc)

        unresolved = [p for p in ctx.parts if p["question_id"] not in best]
        needed = "\n".join(f'- "{p["question_id"]}": {p["type"]}' for p in unresolved)
        previous = reply.text[-5000:] if reply is not None and reply.text else "(no usable reply text)"
        feedback = f"""

The previous reply could not be fully used. Exact error: {error}
Previous output:
{previous}

For this retry only, return a valid JSON object with an "answers" array containing just these
unresolved entries, each once with its exact type:
{needed}
Do not repeat entries that were already accepted. For multiple choice use only printed labels;
correct the specific schema error instead of changing unrelated answers.
"""
    return result(ctx, best)
