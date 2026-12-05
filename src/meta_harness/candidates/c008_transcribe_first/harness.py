"""Read and map the printed problem before using that reading to solve it."""
from meta_harness.api import CallError, parse_json

META = {
    "name": "c008_transcribe_first",
    "parent": "c003_draft_then_json",
    "rationale": "c003 traces on both targets solve neighboring tasks, invent option content, and misread defining equations while reasoning; add a dedicated page transcription and ID-to-statement mapping, then solve against that reading with the pages available for verification.",
    "helpers": [],
    "settings": {"default": {}},
}

READ = r"""Read Problem {problem} in the attached exam page images, but do not solve it yet.
Locate its actual printed statement and ignore instructions, formula sheets, and neighboring problems.
Produce a precise reading in the exam's language with a heading [question_id] for each requested entry:
{parts}

Under each heading transcribe the complete corresponding question, every given equation, number and
unit, and every answer option with its exact printed label. The identifiers above are answer metadata:
if they are not printed literally, map them to the printed statements in order; do not assume that an
entire list of statements is one answer when several identifiers are listed. Describe figures, axes,
labels and relevant geometry. Mark genuinely unreadable details [unclear] instead of inventing them.
Do not derive, choose options, comment on difficulty, or output JSON. Finish the reading promptly.
"""
DRAFT = r"""Answer Problem {problem} using the reading below and the attached exam page images.
The reading is a working aid, not an answer key: consult the images to verify doubtful equations,
figures and option labels, but do not restart the full transcription. Ignore neighboring problems.
Work in the exam's language.

Requested parts:
{parts}

Write a concise solution in plain text with a separate heading [question_id] for each part. For free
response, identify the requested quantity, show important equations and intermediate steps, and end
with a definite result including units where applicable. For multiple choice, check the options and
finish with the exact printed lowercase label(s), not an option's contents or numerical position.
Describe requested sketches in words. Give a best answer to every part instead of repeatedly
re-reading or restarting. Do not output JSON in this step and do not copy the whole question.

Reading of the problem:
{reading}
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
        if not answer.strip():
            continue
        kept.append({"question_id": qid, "type": item["type"], "answer": answer})
        seen.add(qid)
    kept.sort(key=lambda item: order.index(item["question_id"]))
    return {"answers": kept}


def answer_problem(ctx):
    title = f" ({ctx.problem['title']})" if ctx.problem.get("title") else ""
    read_prompt = READ.replace("{problem}", ctx.problem_id + title).replace("{parts}", part_text(ctx))
    try:
        read_reply = ctx.call(read_prompt, ctx.problem_pages, max_tokens=6000, label="read_problem")
        if read_reply.complete and read_reply.text.strip():
            reading = read_reply.text
        else:
            reading = (read_reply.text + "\n\nUnfinished reading notes:\n" + read_reply.reasoning).strip()
    except CallError:
        reading = "No separate reading was available; read the attached pages directly."

    solve_prompt = DRAFT.replace("{problem}", ctx.problem_id + title).replace(
        "{parts}", part_text(ctx)).replace("{reading}", reading[-60000:])
    try:
        draft_reply = ctx.call(solve_prompt, ctx.problem_pages, max_tokens=12000, label="solve_from_reading")
    except CallError:
        try:
            draft_reply = ctx.call(solve_prompt, ctx.problem_pages, thinking="off", max_tokens=6000,
                                   label="solve_from_reading_retry")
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
