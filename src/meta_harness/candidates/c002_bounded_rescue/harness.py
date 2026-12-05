"""Bound the initial generation and turn an unfinished draft into final answers."""
from meta_harness.api import CallError, parse_json

META = {
    "name": "c002_bounded_rescue",
    "parent": "c000_baseline",
    "rationale": "Apertus often spends the 300-second stream limit in unfinished reasoning and then falls back, while direct answers can also be truncated; cap the first attempt and rescue its draft with a short finalization call, which remains a normal retry on Mistral.",
    "helpers": [],
    "settings": {"default": {}},
}

INTRO = """Answer Problem {problem} of the physics exam shown in the attached page images.
The images may show parts of other problems, which you must not answer. Read the text, equations,
diagrams, and answer options directly from the images."""
INSTRUCTIONS = r"""Return one JSON object with an "answers" array containing exactly these entries, in this order,
with each question_id and type copied exactly:
{parts}

For multiple choice, answer with only the printed lowercase option label or comma-separated labels.
For free response, answer in the exam's language with the requested derivation or justification,
final expressions, and units. Describe any requested sketch precisely in words. Escape LaTeX
backslashes correctly in JSON strings. Return valid JSON only, without Markdown fences.
"""
FINALIZE = r"""Finish Problem {problem} now. The previous attempt was incomplete or unusable.
Use the draft below where it is reliable, but do not copy its uncertainties, repetitions, or analysis.
Commit to the best answer for every requested part. Do not restart the task or write more analysis.

{parts}

Return one valid JSON object with an "answers" array in exactly that order. Each item has
"question_id", "type", and "answer". Multiple-choice answers contain only printed lowercase
labels, comma-separated with no spaces for multiple selections. Free-response answers contain a
coherent derivation and final result in the exam's language. No Markdown fences or commentary.

Draft:
{draft}
"""


def part_text(ctx):
    return "\n".join(f'- "{p["question_id"]}": {p["type"]}, {p["max_points"]:g} points'
                     for p in ctx.parts)


def prompt(ctx):
    title = f" ({ctx.problem['title']})" if ctx.problem.get("title") else ""
    return (INTRO + "\n\n" + INSTRUCTIONS).replace("{problem}", ctx.problem_id + title).replace(
        "{parts}", part_text(ctx))


def partial(ctx, text):
    try:
        value = parse_json(text)
    except (ValueError, TypeError):
        return {"answers": []}
    if not isinstance(value, dict) or not isinstance(value.get("answers"), list):
        return {"answers": []}
    listed = {p["question_id"]: p["type"] for p in ctx.parts}
    order = [p["question_id"] for p in ctx.parts]
    kept, seen = [], set()
    for item in value["answers"]:
        if not isinstance(item, dict):
            continue
        qid = item.get("question_id")
        answer = item.get("answer")
        if qid in seen or listed.get(qid) != item.get("type") or not isinstance(answer, str):
            continue
        kept.append({"question_id": qid, "type": item["type"], "answer": answer})
        seen.add(qid)
    kept.sort(key=lambda item: order.index(item["question_id"]))
    return {"answers": kept}


def answer_problem(ctx):
    original = prompt(ctx)
    best = {"answers": []}
    reply = None
    issue = "The stream ended before a complete answer arrived."
    try:
        reply = ctx.call(original, ctx.problem_pages, json_mode=True, max_tokens=12000,
                         label="bounded_answer")
        if reply.complete:
            try:
                value = parse_json(reply.text)
                ctx.validate(value)
                return value
            except ValueError as exc:
                issue = str(exc)
                best = partial(ctx, reply.text)
        else:
            issue = f"Generation stopped with finish reason {reply.finish_reason!r}."
            best = partial(ctx, reply.text)
    except (CallError, ValueError) as exc:
        issue = str(exc)

    draft = ""
    if reply is not None:
        draft = (reply.text + "\n\n" + reply.reasoning).strip()[-50000:]
    title = f" ({ctx.problem['title']})" if ctx.problem.get("title") else ""
    if draft:
        retry = FINALIZE.replace("{problem}", ctx.problem_id + title).replace(
            "{parts}", part_text(ctx)).replace("{draft}", draft)
        retry += "\nThe specific output problem was: " + issue
        images = []
    else:
        retry = original + "\nFinalize promptly and return the requested JSON now."
        images = ctx.problem_pages
    try:
        rescued = ctx.call(retry, images, json_mode=True, thinking="off", max_tokens=6000,
                           label="finalize_draft")
        candidate = partial(ctx, rescued.text)
        try:
            value = parse_json(rescued.text)
            ctx.validate(value)
            return value
        except ValueError:
            if len(candidate["answers"]) >= len(best["answers"]):
                return candidate
    except (CallError, ValueError):
        pass
    return best
