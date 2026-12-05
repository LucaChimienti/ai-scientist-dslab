"""Solve and serialize small groups of related parts to bound cross-part interference."""
import json
import re
from meta_harness.api import BudgetExceeded, CallError, parse_json

META = {
    "name": "c038_truth_table_groups",
    "parent": "c027_grounded_serializers",
    "rationale": "Consecutive numeric multiple-choice metadata IDs often denote rows of one printed statement list, but isolated calls return an aggregate a,b,c selection for every ID instead of one w/f decision; group only those sibling rows and give both stages an explicit one-row, one-binary-decision contract.",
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
listed part instead of repeatedly restarting.
{mapping}
Do not output JSON or copy the whole question.
"""
FORMAT = r"""Convert this small draft batch for Problem {problem} into the required answer object.
The attached exam pages are authoritative. First verify that the draft solved the listed subpart under
this exact problem heading, not a statement with the same identifier elsewhere. Check its givens and
requested quantity against that statement. Discard clearly foreign-problem material, but preserve the
draft's valid derivation and final result instead of restarting or inventing a different solution.
For multiple choice, use the pages to translate any selected option contents into the exact printed
lowercase label(s); option prose and numerical positions are not labels.
{mapping}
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


def numeric_stem(part):
    if part["type"] != "multiple_choice":
        return None
    match = re.fullmatch(r"(.+?)(\d+)", part["question_id"])
    return match.group(1) if match else None


def truth_table(batch):
    return len(batch) >= 2 and all(p["type"] == "multiple_choice" for p in batch) and \
        len({numeric_stem(p) for p in batch}) == 1 and numeric_stem(batch[0]) is not None


def mapping_instructions(batch, serializer=False):
    if not truth_table(batch):
        return ""
    if serializer:
        return """These required IDs are consecutive members of one shared statement list. Return exactly
one binary decision for each ID, in statement order: answer "w" when its own statement is selected or
true, and "f" when it is unselected or false. Never return an aggregate checkbox selection, statement,
option prose, numerical position, or letters such as a,b,c. Do not copy another row's decision."""
    return """These requested IDs are consecutive members of one shared printed statement list. Map the
first ID to the first statement, the second ID to the second statement, and so on. Evaluate each mapped
statement independently. Even if the page displays shared unlabeled checkboxes, do not return the set
of selected statements: end every part with exactly `ANSWER [question_id]: w` for true/selected or
`ANSWER [question_id]: f` for false/unselected. Never aggregate choices or use a,b,c positions."""


def make_batches(parts):
    size = max(1, (len(parts) + 10) // 11)
    if size > 1:
        return [parts[start:start + size] for start in range(0, len(parts), size)]
    batches, start = [], 0
    while start < len(parts):
        stem = numeric_stem(parts[start])
        end = start + 1
        if stem is not None:
            while end < len(parts) and numeric_stem(parts[end]) == stem:
                end += 1
        if end - start >= 2:
            batches.append(parts[start:end])
        else:
            batches.append(parts[start:start + 1])
            end = start + 1
        start = end
    return batches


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
        "{parts}", part_text(batch)).replace("{earlier}", earlier).replace(
        "{mapping}", mapping_instructions(batch))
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
    # Keep ordinary singleton batches, but solve one numeric statement family together.
    batches = make_batches(parts)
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
            "{parts}", part_text(batch)).replace("{draft}", draft[-40000:]).replace(
            "{mapping}", mapping_instructions(batch, serializer=True))
        try:
            reply = ctx.call(prompt, ctx.problem_pages, json_mode=True, thinking="off", max_tokens=4000,
                             label=f"serialize_batch_{index}")
            answers.extend(partial(ctx, reply.text, batch))
            answers = ordered(answers, ctx)
        except (CallError, ValueError, BudgetExceeded):
            continue
    return {"answers": ordered(answers, ctx)}
