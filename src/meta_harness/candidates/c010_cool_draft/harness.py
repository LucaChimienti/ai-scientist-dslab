"""Separate visible-page problem solving from strict JSON serialization."""
from meta_harness.api import CallError, parse_json

META = {
    "name": "c010_cool_draft",
    "parent": "c003_draft_then_json",
    "rationale": "Low temperature improved both targets with the baseline, while c003 still shows garbled language, repetitive OCR debates and unstable choices at temperature 1.0; isolate temperature 0.2 on the stronger draft-and-serialize structure without any other change.",
    "helpers": [],
    "settings": {"default": {"temperature": 0.2}},
}

DRAFT = r"""Answer Problem {problem} from the attached exam page images.
Locate this problem and only its requested parts; ignore neighboring problems. Read the printed
equations, figures, and option labels carefully. Work in the exam's language.

Requested parts:
{parts}

First write a concise solution in plain text with a separate heading [question_id] for each part.
For free response, identify the requested quantity, show the important equations and intermediate
steps, and end with a definite result including units where applicable. For multiple choice, check
the options and finish with the exact printed lowercase label(s), not an option's numerical position.
Describe requested sketches in words. Give a best answer to every part instead of repeatedly
re-reading or restarting. Do not output JSON in this step and do not copy the whole question.
"""
FORMAT = r"""Convert the draft solution for Problem {problem} into the required answer object.
Use the draft's work, correcting obvious algebra, notation, or transcription slips when possible.
Do not omit a part and do not add unrelated material.

Required entries, in this order:
{parts}

Return one valid JSON object with an "answers" array. Every entry has exactly "question_id",
"type", and "answer". For multiple choice, answer contains only the exact printed lowercase
label(s), comma-separated without spaces if several are requested. For free response, answer
contains the coherent derivation and final result from the draft in the exam's language. Use
properly escaped LaTeX in JSON strings. Describe sketches in words. No Markdown or commentary.

Draft solution:
{draft}
"""


def part_text(ctx):
    return "\n".join(f'- "{p["question_id"]}": {p["type"]}, {p["max_points"]:g} points'
                     for p in ctx.parts)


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
        qid, answer = item.get("question_id"), item.get("answer")
        if qid in seen or listed.get(qid) != item.get("type") or not isinstance(answer, str):
            continue
        kept.append({"question_id": qid, "type": item["type"], "answer": answer})
        seen.add(qid)
    kept.sort(key=lambda item: order.index(item["question_id"]))
    return {"answers": kept}


def answer_problem(ctx):
    title = f" ({ctx.problem['title']})" if ctx.problem.get("title") else ""
    solve_prompt = DRAFT.replace("{problem}", ctx.problem_id + title).replace("{parts}", part_text(ctx))
    try:
        draft_reply = ctx.call(solve_prompt, ctx.problem_pages, max_tokens=12000, label="solve_draft")
    except CallError:
        try:
            draft_reply = ctx.call(solve_prompt, ctx.problem_pages, thinking="off", max_tokens=6000,
                                   label="solve_draft_retry")
        except CallError:
            return {"answers": []}
    if draft_reply.text.strip() and draft_reply.complete:
        draft = draft_reply.text
    else:
        draft = (draft_reply.text + "\n\nUnfinished working notes:\n" + draft_reply.reasoning).strip()
    if not draft:
        return {"answers": []}

    format_prompt = FORMAT.replace("{problem}", ctx.problem_id + title).replace(
        "{parts}", part_text(ctx)).replace("{draft}", draft[-60000:])
    reply = None
    try:
        reply = ctx.call(format_prompt, (), json_mode=True, thinking="off", max_tokens=8192,
                         label="serialize_answer")
        value = parse_json(reply.text)
        try:
            ctx.validate(value)
            return value
        except ValueError:
            return partial(ctx, reply.text)
    except (CallError, ValueError):
        return partial(ctx, reply.text if reply is not None else "")
