"""Solve and serialize small groups of related parts to bound cross-part interference."""
import json
import re
from meta_harness.api import BudgetExceeded, CallError, parse_json

META = {
    "name": "c049_page_routed_batches",
    "parent": "c027_grounded_serializers",
    "rationale": "Multi-page problems repeat front matter, neighboring statements and appendices in every one-part call; both targets sometimes solve foreign material, while image tokens dominate cost. Add one non-solving page-routing call and use only the pages it identifies as containing this problem's setup, statements, figures and needed reference material, with an all-pages fallback.",
    "helpers": [],
    "settings": {"default": {"temperature": 0.2}},
}

DRAFT = r"""Answer only the following subparts of Problem {problem} from the attached exam page images:
{parts}

Locate the shared problem setup and each exact subpart. Read defining equations, figures and printed
option labels carefully; do not solve other subparts or neighboring problems. The identifiers are
answer metadata: if they are not printed literally, map them to separate printed statements in order.
Work in the exam's language. Earlier answers, if supplied, are context rather than text to repeat.
{earlier}

Write a concise plain-text solution with a separate [question_id] heading for every requested part.
For free response, identify the requested quantity and show important equations, intermediate steps,
final expressions and units. For multiple choice, check each option and end with its exact printed
lowercase label(s), comma-separated if several selections are explicitly requested, never option
contents or numerical positions. Describe requested sketches in words. Commit to an answer for each
listed part instead of repeatedly restarting. Do not output JSON or copy the whole question.
"""
FORMAT = r"""Convert this small draft batch for Problem {problem} into the required answer object.
The attached exam pages are authoritative. First verify that the draft solved the listed subpart under
this exact problem heading, not a statement with the same identifier elsewhere. Check its givens and
requested quantity against that statement. Discard clearly foreign-problem material, but preserve the
draft's valid derivation and final result instead of restarting or inventing a different solution.
For multiple choice, use the pages to translate any selected option contents into the exact printed
lowercase label(s); option prose and numerical positions are not labels.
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
ROUTE = r"""Locate Problem {problem} among the attached exam page images. Do not solve it.
Each image is captioned with its exam page number. Select every attached page needed for this exact
problem: its shared setup, all requested statements, figures and any reference material they require.
Exclude neighboring problems and irrelevant front matter or appendices. If a page contains both this
problem and another one, include it. When coverage is uncertain, include the page rather than dropping
needed information.

Requested entries:
{parts}

Return only one JSON object of the form {{"pages": [page_number, ...]}} using integer page numbers
from the image captions. Do not transcribe or answer the problem.
"""


def route_pages(ctx):
    available = ctx.problem_pages
    if len(available) <= 2:
        return available
    title = f" ({ctx.problem['title']})" if ctx.problem.get("title") else ""
    prompt = ROUTE.replace("{problem}", ctx.problem_id + title).replace(
        "{parts}", part_text(ctx.parts))
    try:
        reply = ctx.call(prompt, available, json_mode=True, thinking="off", max_tokens=1000,
                         label="route_problem_pages")
        value = parse_json(reply.text)
        selected = value.get("pages", []) if isinstance(value, dict) else []
        chosen = {number for number in selected if type(number) is int and number in available}
        routed = [number for number in available if number in chosen]
        return routed or available
    except (CallError, ValueError, TypeError):
        return available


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


def solve_batch(ctx, batch, batch_index, answers, pages):
    title = f" ({ctx.problem['title']})" if ctx.problem.get("title") else ""
    earlier = ""
    if answers:
        earlier = "Earlier answers for this same problem:\n" + json.dumps(
            ordered(answers, ctx), ensure_ascii=False)[-30000:]
    prompt = DRAFT.replace("{problem}", ctx.problem_id + title).replace(
        "{parts}", part_text(batch)).replace("{earlier}", earlier)
    try:
        reply = ctx.call(prompt, pages, max_tokens=6000,
                         label=f"draft_batch_{batch_index}")
    except CallError:
        if len(ctx.call_records()) >= 23:
            return ""
        try:
            reply = ctx.call(prompt, pages, thinking="off", max_tokens=3000,
                             label=f"draft_batch_{batch_index}_retry")
        except CallError:
            return ""
    if reply.complete and reply.text.strip():
        return reply.text
    return (reply.text + "\n\nUnfinished working notes:\n" + reply.reasoning).strip()


def answer_problem(ctx):
    parts = ctx.parts
    pages = route_pages(ctx)
    # Normally one part and two calls per batch; enlarge only if needed to stay under the cap.
    size = max(1, (len(parts) + 10) // 11)
    batches = [parts[start:start + size] for start in range(0, len(parts), size)]
    answers = []
    title = f" ({ctx.problem['title']})" if ctx.problem.get("title") else ""
    for index, batch in enumerate(batches, 1):
        if len(ctx.call_records()) >= 23:
            break
        try:
            draft = solve_batch(ctx, batch, index, answers, pages)
        except BudgetExceeded:
            break
        if not draft or len(ctx.call_records()) >= 24:
            continue
        prompt = FORMAT.replace("{problem}", ctx.problem_id + title).replace(
            "{parts}", part_text(batch)).replace("{draft}", draft[-40000:])
        try:
            reply = ctx.call(prompt, pages, json_mode=True, thinking="off", max_tokens=4000,
                             label=f"serialize_batch_{index}")
            answers.extend(partial(ctx, reply.text, batch))
            answers = ordered(answers, ctx)
        except (CallError, ValueError, BudgetExceeded):
            continue
    return {"answers": ordered(answers, ctx)}
