"""Solve and serialize small groups of related parts to bound cross-part interference."""
import json
import re
from meta_harness.api import BudgetExceeded, CallError, parse_json

META = {
    "name": "c025_anchored_cool_parts",
    "parent": "c023_single_cool_batches",
    "rationale": "Worst-exam traces on both targets solve a neighboring problem's statement even in one-part calls; require a short exact statement mapping under the requested problem heading and forbid importing topics from earlier answers before any physics is attempted.",
    "helpers": [],
    "settings": {"default": {"temperature": 0.2}},
}

DRAFT = r"""Answer only the following subparts of Problem {problem} from the attached exam page images:
{parts}

First locate the printed heading of Problem {problem}, then the exact requested subpart beneath it.
Other problems can occur on the same page. Their statements are forbidden as sources, even when the
same printed identifier also appears there. Read the setup, equations, figures and printed option labels.
Identifiers are answer metadata: if not printed literally, use statement order and printed hierarchy;
underscores denote nested levels and every character of a roman numeral matters.
Before any physics, write one short line `MAPPED <question_id>: <precise statement restatement>` for
each requested part. Verify that its topic and givens belong to Problem {problem}. Never switch items.
Earlier answers are only optional results for dependencies. Ignore any question text or foreign topic
embedded in them; do not let it redefine the current statement. Work in the exam's language.
{earlier}

After the short mapping, write a concise solution with a separate [question_id] heading per part.
For free response, identify the requested quantity and show important equations, intermediate steps,
final expressions and units. For multiple choice, check each option and end with its exact printed
lowercase label(s), comma-separated if several selections are explicitly requested, never option
contents or numerical positions. Describe requested sketches in words. Commit to an answer for each
listed part instead of repeatedly restarting. Do not output JSON or copy the whole question.
"""
FORMAT = r"""Convert this small draft batch for Problem {problem} into the required answer object.
Use the draft's work, correcting obvious algebra, notation, or transcription slips when possible.
Do not omit a listed part and do not add any other part.

Required entries, in this order:
{parts}

Return one valid JSON object with an "answers" array. Every entry has exactly "question_id",
"type", and "answer". Multiple-choice answers contain only exact printed lowercase labels,
comma-separated without spaces if several are requested. Free-response answers contain the coherent
derivation and final result from the draft in the exam's language. Use properly escaped LaTeX in JSON
strings and describe sketches in words. No Markdown or commentary.

Draft batch:
{draft}
"""


def part_text(parts):
    return "\n".join(f'- "{p["question_id"]}": {p["type"]}, {p["max_points"]:g} points'
                     for p in parts)


def normalize_label(text):
    return re.sub(r"\s*,\s*", ",", text.strip().lower())


def partial(ctx, text, parts):
    try:
        value = parse_json(text)
    except (ValueError, TypeError):
        return []
    if not isinstance(value, dict) or not isinstance(value.get("answers"), list):
        return []
    listed = {p["question_id"]: p["type"] for p in parts}
    order = [p["question_id"] for p in ctx.parts]
    kept, seen = [], set()
    for item in value["answers"]:
        if not isinstance(item, dict):
            continue
        qid, answer = item.get("question_id"), item.get("answer")
        if qid in seen or listed.get(qid) != item.get("type") or not isinstance(answer, str):
            continue
        answer = answer.strip()
        if item["type"] == "multiple_choice":
            answer = normalize_label(answer)
            if not re.fullmatch(r"[a-z0-9]+(?:,[a-z0-9]+)*", answer):
                continue
        if not answer:
            continue
        kept.append({"question_id": qid, "type": item["type"], "answer": answer})
        seen.add(qid)
    kept.sort(key=lambda item: order.index(item["question_id"]))
    return kept


def ordered(entries, ctx):
    by_id = {entry["question_id"]: entry for entry in entries}
    return [by_id[p["question_id"]] for p in ctx.parts if p["question_id"] in by_id]


def solve_batch(ctx, batch, batch_index, answers):
    title = f" ({ctx.problem['title']})" if ctx.problem.get("title") else ""
    earlier = ""
    if answers:
        earlier = "Earlier answers for this same problem:\n" + json.dumps(
            ordered(answers, ctx), ensure_ascii=False)[-30000:]
    prompt = DRAFT.replace("{problem}", ctx.problem_id + title).replace(
        "{parts}", part_text(batch)).replace("{earlier}", earlier)
    try:
        reply = ctx.call(prompt, ctx.problem_pages, max_tokens=6000,
                         label=f"draft_batch_{batch_index}")
    except CallError:
        if len(ctx.call_records()) >= 23:
            return ""
        try:
            reply = ctx.call(prompt, ctx.problem_pages, thinking="off", max_tokens=3000,
                             label=f"draft_batch_{batch_index}_retry")
        except CallError:
            return ""
    if reply.complete and reply.text.strip():
        return reply.text
    return (reply.text + "\n\nUnfinished working notes:\n" + reply.reasoning).strip()


def answer_problem(ctx):
    parts = ctx.parts
    # Normally one part and two calls per batch; enlarge only if needed to stay under the cap.
    size = max(1, (len(parts) + 10) // 11)
    batches = [parts[start:start + size] for start in range(0, len(parts), size)]
    answers = []
    title = f" ({ctx.problem['title']})" if ctx.problem.get("title") else ""
    for index, batch in enumerate(batches, 1):
        if len(ctx.call_records()) >= 23:
            break
        try:
            draft = solve_batch(ctx, batch, index, answers)
        except BudgetExceeded:
            break
        if not draft or len(ctx.call_records()) >= 24:
            continue
        prompt = FORMAT.replace("{problem}", ctx.problem_id + title).replace(
            "{parts}", part_text(batch)).replace("{draft}", draft[-40000:])
        try:
            reply = ctx.call(prompt, (), json_mode=True, thinking="off", max_tokens=4000,
                             label=f"serialize_batch_{index}")
            answers.extend(partial(ctx, reply.text, batch))
            answers = ordered(answers, ctx)
        except (CallError, ValueError, BudgetExceeded):
            continue
    return {"answers": ordered(answers, ctx)}
