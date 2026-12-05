"""Keep c003's strong draft, then re-ask only answers that could not be used."""
import json
import re
from meta_harness.api import BudgetExceeded, CallError, parse_json

META = {
    "name": "c007_targeted_recovery",
    "parent": "c003_draft_then_json",
    "rationale": "The best Apertus draft-and-serialize run still leaves 52 parts missing and Mistral loses entire multiple-choice problems when serialization emits option contents instead of labels; preserve the draft answers and spend focused page-aware calls only on missing or malformed parts.",
    "helpers": [],
    "settings": {"default": {}},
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
RECOVER = r"""Answer only subpart {qid} of Problem {problem} from the attached exam pages.
Locate that exact subpart and read all setup, equations, figures, and options it depends on.
Ignore other problems and do not solve other subparts. Work in the exam's language.
This subpart has type {kind} and is worth {points:g} points.

{earlier}
{output_rule}
Finalize promptly without repeatedly restarting or transcribing the whole problem.
"""
MC_RULE = """Return only the exact printed lowercase option label. If several correct labels are explicitly
requested, return them comma-separated with no spaces. Never substitute option contents or numbers."""
FR_RULE = """Return a self-contained solution for this subpart, including the important derivation or
justification, requested intermediate quantities, final expressions, and units. Use readable LaTeX.
For a requested sketch, describe its geometry, axes, labels, and essential features precisely. Do not
add a question identifier, JSON markup, or commentary about the task."""


def part_text(ctx, parts=None):
    return "\n".join(f'- "{p["question_id"]}": {p["type"]}, {p["max_points"]:g} points'
                     for p in (ctx.parts if parts is None else parts))


def clean_text(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1]).strip()
    return text


def normalize_choice(text):
    text = clean_text(text).strip("\"'").lower().rstrip(".")
    text = re.sub(r"\s*,\s*", ",", text.strip())
    return text if re.fullmatch(r"[a-z0-9]+(?:,[a-z0-9]+)*", text) else None


def choice_from_text(text):
    """Recover a label only from an explicit final line or a label-led option line."""
    text = clean_text(text)
    direct = normalize_choice(text)
    if direct is not None:
        return direct
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in reversed(lines[-16:]):
        stripped = line.strip(" \t*_`~")
        match = re.match(
            r"(?i)^(?:final\s+answer|answer|antwort|correct\s+(?:option|answer)s?|selected\s+labels?)"
            r"(?:\s+(?:is|are))?\s*[:\-]\s*(.*)$", stripped)
        payload = match.group(1).strip() if match else stripped
        choice = normalize_choice(payload.strip(" \t*_`~"))
        if choice is not None and (match or len(stripped) <= 40):
            return choice
        led = re.match(r"^\(?([a-z0-9]+)\)\s+\S", payload, re.IGNORECASE)
        if led:
            return led.group(1).lower()
    return None


def partial(ctx, text, parts=None):
    try:
        value = parse_json(text)
    except (ValueError, TypeError):
        return {"answers": []}
    if not isinstance(value, dict) or not isinstance(value.get("answers"), list):
        return {"answers": []}
    parts = ctx.parts if parts is None else parts
    listed = {p["question_id"]: p["type"] for p in parts}
    order = [p["question_id"] for p in ctx.parts]
    kept, seen = [], set()
    for item in value["answers"]:
        if not isinstance(item, dict):
            continue
        qid, answer = item.get("question_id"), item.get("answer")
        if qid in seen or listed.get(qid) != item.get("type") or not isinstance(answer, str):
            continue
        answer = clean_text(answer)
        if item["type"] == "multiple_choice":
            answer = normalize_choice(answer)
        if not answer:
            continue
        kept.append({"question_id": qid, "type": item["type"], "answer": answer})
        seen.add(qid)
    kept.sort(key=lambda item: order.index(item["question_id"]))
    return {"answers": kept}


def ordered(entries, ctx):
    by_id = {entry["question_id"]: entry for entry in entries}
    return [{"question_id": p["question_id"], "type": p["type"],
             "answer": by_id[p["question_id"]]["answer"]}
            for p in ctx.parts if p["question_id"] in by_id]


def recover_part(ctx, part, current, remaining):
    qid, kind = part["question_id"], part["type"]
    title = f" ({ctx.problem['title']})" if ctx.problem.get("title") else ""
    earlier = ""
    if current:
        earlier = "Earlier answers for this same problem:\n" + json.dumps(
            current, ensure_ascii=False)[-30000:]
    prompt = RECOVER.replace("{qid}", qid).replace("{problem}", ctx.problem_id + title).replace(
        "{kind}", kind).replace("{points:g}", str(part["max_points"])).replace(
        "{earlier}", earlier).replace("{output_rule}", MC_RULE if kind == "multiple_choice" else FR_RULE)
    safe_qid = re.sub(r"[^a-zA-Z0-9]+", "_", qid)
    answer = None
    try:
        reply = ctx.call(prompt, ctx.problem_pages, max_tokens=4000,
                         label=f"recover_{safe_qid}")
        text = clean_text(reply.text)
        if reply.complete:
            answer = choice_from_text(text) if kind == "multiple_choice" else (text or None)
    except (CallError, BudgetExceeded):
        return None, True
    # Keep enough budget for one attempt at every still-unseen part.
    if answer is None and len(ctx.call_records()) + remaining < 24:
        try:
            retry = ctx.call(prompt + "\nReturn only the final answer now.", ctx.problem_pages,
                             thinking="off", max_tokens=2000,
                             label=f"recover_retry_{safe_qid}")
            text = clean_text(retry.text)
            answer = choice_from_text(text) if kind == "multiple_choice" else (text or None)
        except (CallError, BudgetExceeded):
            return None, True
    return answer, False


def answer_problem(ctx):
    title = f" ({ctx.problem['title']})" if ctx.problem.get("title") else ""
    solve_prompt = DRAFT.replace("{problem}", ctx.problem_id + title).replace("{parts}", part_text(ctx))
    draft = ""
    try:
        draft_reply = ctx.call(solve_prompt, ctx.problem_pages, max_tokens=12000, label="solve_draft")
        if draft_reply.text.strip() and draft_reply.complete:
            draft = draft_reply.text
        else:
            draft = (draft_reply.text + "\n\nUnfinished working notes:\n" + draft_reply.reasoning).strip()
    except CallError:
        try:
            retry = ctx.call(solve_prompt, ctx.problem_pages, thinking="off", max_tokens=6000,
                             label="solve_draft_retry")
            draft = retry.text.strip()
        except CallError:
            draft = ""

    current = []
    if draft:
        format_prompt = FORMAT.replace("{problem}", ctx.problem_id + title).replace(
            "{parts}", part_text(ctx)).replace("{draft}", draft[-60000:])
        try:
            reply = ctx.call(format_prompt, (), json_mode=True, thinking="off", max_tokens=8192,
                             label="serialize_answer")
            try:
                value = parse_json(reply.text)
                ctx.validate(value)
                return value
            except ValueError:
                current = partial(ctx, reply.text)["answers"]
        except (CallError, ValueError):
            current = []

    done = {entry["question_id"] for entry in current}
    missing = [part for part in ctx.parts if part["question_id"] not in done]
    for index, part in enumerate(missing):
        if len(ctx.call_records()) >= 24:
            break
        answer, stop = recover_part(ctx, part, ordered(current, ctx), len(missing) - index - 1)
        if answer is not None:
            current.append({"question_id": part["question_id"], "type": part["type"], "answer": answer})
            current = ordered(current, ctx)
        if stop and len(ctx.call_records()) >= 24:
            break
    return {"answers": ordered(current, ctx)}
