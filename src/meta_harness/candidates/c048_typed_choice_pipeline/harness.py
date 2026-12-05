"""Solve and serialize small groups of related parts to bound cross-part interference."""
import json
import re
from meta_harness.api import BudgetExceeded, CallError, parse_json

META = {
    "name": "c048_typed_choice_pipeline",
    "parent": "c027_grounded_serializers",
    "rationale": "The two-stage free-response pipeline is strong, but multiple-choice drafts often contain a defensible selected option that the second serialization turns into invalid option prose or invented labels. Use the proven focused statement anchor and conservative final-label extraction for multiple choice only, with a bounded retry; retain c027 unchanged for free response and never branch on the target model.",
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
CHOICE = r"""Answer only subpart {qid} of Problem {problem} from the attached exam pages.
Locate that exact subpart and read all setup, equations, figures and options it depends on. Ignore other
problems and do not solve other subparts. Work in the exam's language. This subpart is worth {points:g}
points. Earlier answers, if supplied, are context rather than text to repeat.
{earlier}

Identifiers are answer metadata, not necessarily text printed on the page. Use statement order and the
printed hierarchy to map {qid}; underscores denote nested levels and every roman-numeral character
matters. Before deciding, quote or precisely restate only this one printed statement and check that it
is the requested item. Do not respond to a whole statement list when only one member is requested.

Read the actual response scheme rather than assuming consecutive letters. If options have no printed
labels, assign a,b,c,... in printed reading order. In at most three sentences, justify the decision for
this item, then finish on a separate line exactly:
ANSWER: <printed lowercase label or comma-separated labels with no spaces>
Select several labels only when several are permitted. Never substitute option contents or numerical
positions for labels. Finalize promptly without repeatedly restarting or transcribing the whole problem.
"""


def clean_text(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1]).strip()
    return text


def valid_choice(text):
    text = clean_text(text).strip(" \t\"'*_`~").lower().rstrip(".")
    text = normalize_label(text)
    return text if re.fullmatch(r"[a-z0-9]+(?:,[a-z0-9]+)*", text) else None


def extract_choice(text):
    """Accept only standalone labels or explicit final-answer lines."""
    direct = valid_choice(text)
    if direct is not None:
        return direct
    lines = [line.strip() for line in clean_text(text).splitlines() if line.strip()]
    for line in reversed(lines[-20:]):
        stripped = line.strip(" \t*_`~")
        match = re.match(
            r"(?i)^(?:answer|final\s+answer|antwort|correct\s+(?:option|answer)s?|selected\s+labels?)"
            r"(?:\s+(?:is|are))?\s*[:\-]\s*(.*)$", stripped)
        payload = match.group(1).strip() if match else stripped
        choice = valid_choice(payload)
        if choice is not None and (match or len(stripped) <= 40):
            return choice
        led = re.match(r"^\(?([a-z0-9]+)\)\s+\S", payload, re.IGNORECASE)
        if led:
            return led.group(1).lower()
    return None


def solve_choice(ctx, part, index, answers, future):
    title = f" ({ctx.problem['title']})" if ctx.problem.get("title") else ""
    earlier = ""
    if answers:
        earlier = "Earlier answers for this same problem:\n" + json.dumps(
            ordered(answers, ctx), ensure_ascii=False)[-30000:]
    qid = part["question_id"]
    prompt = CHOICE.replace("{qid}", qid).replace("{problem}", ctx.problem_id + title).replace(
        "{points:g}", str(part["max_points"])).replace("{earlier}", earlier)
    answer = None
    try:
        reply = ctx.call(prompt, ctx.problem_pages, max_tokens=4000, label=f"choice_{index}")
        if reply.complete:
            answer = extract_choice(reply.text)
    except (CallError, BudgetExceeded):
        pass
    if answer is None and len(ctx.call_records()) + 1 + future <= 24:
        try:
            retry = ctx.call(prompt + "\nReturn only the final response now.", ctx.problem_pages,
                             thinking="off", max_tokens=2000, label=f"choice_retry_{index}")
            answer = extract_choice(retry.text)
        except (CallError, BudgetExceeded):
            pass
    if answer is None:
        return []
    return [{"question_id": qid, "type": part["type"], "answer": answer}]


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
    size = max(1, (len(parts) + 10) // 11)
    raw_batches = [parts[start:start + size] for start in range(0, len(parts), size)]
    # Choices need only one direct response. Keep c027's grouping for runs of free response.
    batches = []
    for raw in raw_batches:
        free = []
        for part in raw:
            if part["type"] == "multiple_choice":
                if free:
                    batches.append(free)
                    free = []
                batches.append([part])
            else:
                free.append(part)
        if free:
            batches.append(free)

    def base_cost(batch):
        return 1 if batch[0]["type"] == "multiple_choice" else 2

    answers = []
    title = f" ({ctx.problem['title']})" if ctx.problem.get("title") else ""
    for index, batch in enumerate(batches, 1):
        future = sum(base_cost(later) for later in batches[index:])
        if len(ctx.call_records()) + base_cost(batch) > 24:
            break
        if batch[0]["type"] == "multiple_choice":
            answers.extend(solve_choice(ctx, batch[0], index, answers, future))
            answers = ordered(answers, ctx)
            continue
        try:
            draft = solve_batch(ctx, batch, index, answers)
        except BudgetExceeded:
            break
        if not draft or len(ctx.call_records()) >= 24:
            continue
        prompt = FORMAT.replace("{problem}", ctx.problem_id + title).replace(
            "{parts}", part_text(batch)).replace("{draft}", draft[-40000:])
        try:
            reply = ctx.call(prompt, ctx.problem_pages, json_mode=True, thinking="off", max_tokens=4000,
                             label=f"serialize_batch_{index}")
            answers.extend(partial(ctx, reply.text, batch))
            answers = ordered(answers, ctx)
        except (CallError, ValueError, BudgetExceeded):
            continue
    return {"answers": ordered(answers, ctx)}
