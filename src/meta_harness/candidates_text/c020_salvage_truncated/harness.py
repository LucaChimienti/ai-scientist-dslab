"""Focused plain-text answers with bounded recent dependency context."""
import json

from meta_harness.api import CallError, parse_json


META = {
    "name": "c020_salvage_truncated",
    "parent": "c012_compact_context",
    "rationale": "Substantive free-response outputs cut at the token limit are discarded after repeated runaway retries, leaving entire items missing; salvage complete-looking prefixes from truncated replies after the normal repair attempts so their valid work can earn partial credit.",
    "helpers": [],
    "settings": {"default": {}},
}


def prompt_for(ctx, part: dict, previous: list[dict], repair: str = "") -> str:
    qid = part["question_id"]
    if previous:
        excerpts = []
        for entry in previous[-2:]:
            text = entry["answer"]
            if len(text) > 2400:
                text = text[:700] + "\n[...]\n" + text[-1700:]
            excerpts.append(f'[{entry["question_id"]}]\n{text}')
        prior = "\n\n".join(excerpts)
        prior = f"""

Only the two latest earlier answers are supplied, as bounded optional context for
cross-references (long answers are excerpted at their beginning and end):
{prior}
Treat them as provisional. Independently check anything you use from them, and
use an earlier result only when the current part actually depends on it.
"""
    else:
        prior = ""
    if part["type"] == "multiple_choice":
        output = f"""Return one JSON object of the form
{{"answers": [{{"question_id": {json.dumps(qid)}, "type": {json.dumps(part["type"])}, "answer": "..."}}]}}
with exactly one array entry for [{qid}]. For this multiple-choice part, "answer"
must contain only the selected lowercase option label, or comma-separated labels
if several are requested. Return valid JSON only, without Markdown or commentary."""
    else:
        output = """Return the complete solution itself as ordinary text in the examination
language. Start immediately with the relevant governing principle or equations,
not with an announcement of what you will do. Show the requested intermediate
steps and justification, then state the final expression and any units. For a
sketch, describe axes, geometry, labels, and essential features precisely in words.
Use ordinary LaTeX with single backslashes; no JSON encoding is needed. Do not
wrap the answer in JSON, quotation marks, or Markdown fences. Do not stop after a
plan or introduction: carry out the solution and end with a complete statement."""
    return f"""Answer only part [{qid}] of this physics problem; it is worth {part["max_points"]:g} points.
The full transcription supplies shared definitions and context. Use the verbal
figure descriptions where relevant and state a reasonable assumption if visual
information is absent. Never refuse solely because a figure has no description.

{ctx.problem_text()}

Focus exclusively on the instruction labelled Part [{qid}]. Distinct parts under
one heading may concern different systems: do not transfer notation or quantities
between them unless the current part explicitly does so. Give a definite, complete
answer rather than a sequence of speculative alternatives.{prior}

{output}{repair}"""


def get_answer(value, part: dict):
    raw = value.get("answers") if isinstance(value, dict) else None
    if not isinstance(raw, list):
        return None
    for item in raw:
        if not isinstance(item, dict) or item.get("question_id") != part["question_id"]:
            continue
        answer = item.get("answer")
        if isinstance(answer, list):
            answer = ",".join(str(x).strip() for x in answer)
        if isinstance(answer, (int, float)) and not isinstance(answer, bool):
            answer = str(answer)
        if isinstance(answer, str) and answer.strip():
            return answer.strip()
    return None


def truncated_prefix(text: str) -> str:
    """Keep a bounded prefix ending at a paragraph break, not a cut-off formula."""
    prefix = text.strip()[:6000]
    boundary = prefix.rfind("\n\n")
    if boundary >= 200:
        prefix = prefix[:boundary]
    prefix = prefix.strip()
    return prefix if len(prefix) >= 200 else ""


def answer_problem(ctx) -> dict:
    answers = []
    for part in ctx.parts:
        qid = part["question_id"]
        is_mc = part["type"] == "multiple_choice"
        tokens = 384 if is_mc else max(1200, min(5200, 800 + int(part["max_points"] * 550)))
        repair = ""
        previous_output = ""
        partial = ""
        answered = False
        for attempt in range(2):
            if len(ctx.call_records()) >= 24:
                return {"answers": answers}
            note = repair
            if previous_output:
                note += f"\nThe unusable previous output was:\n{previous_output[-6000:]}"
            try:
                reply = ctx.call(
                    prompt_for(ctx, part, answers, note), (), json_mode=is_mc,
                    max_tokens=tokens, label=f"part_{qid}_{attempt + 1}",
                )
                previous_output = reply.text
                if not reply.complete:
                    if not is_mc:
                        partial = truncated_prefix(reply.text) or partial
                    raise ValueError(f"Response cut off at the token limit ({reply.finish_reason!r}).")
                if is_mc:
                    answer = get_answer(parse_json(reply.text), part)
                else:
                    answer = reply.text.strip()
                if not answer:
                    raise ValueError(f"No usable answer string for {qid}.")
                answers.append({"question_id": qid, "type": part["type"], "answer": answer})
                answered = True
                break
            except (CallError, ValueError) as exc:
                if is_mc:
                    repair = f"""

The preceding reply could not be used: {exc}
Return only a shorter but complete object for [{qid}].
"""
                else:
                    repair = f"""

The preceding reply could not be used: {exc}
Return only a shorter but complete solution for [{qid}] as ordinary text. Do not
repeat the task, stop after a plan, or end in mid-sentence.
"""
        if not answered and partial:
            answers.append({"question_id": qid, "type": part["type"], "answer": partial})
    result = {"answers": answers}
    if len(answers) == len(ctx.parts):
        try:
            ctx.validate(result)
        except ValueError:
            pass
    return result
