"""The focused plain-text harness with substantially shorter instructions."""
import json

from meta_harness.api import CallError, parse_json


META = {
    "name": "c024_short_instructions",
    "parent": "c012_compact_context",
    "rationale": "Long repetitive task instructions compete with decisive givens and the requested quantity on weaker solvers; retain the proven part structure and bounded context but compress the boilerplate to a short output contract.",
    "helpers": [],
    "settings": {"default": {}},
}


def prompt_for(ctx, part: dict, previous: list[dict], repair: str = "") -> str:
    qid = part["question_id"]
    excerpts = []
    for entry in previous[-2:]:
        text = entry["answer"]
        if len(text) > 2400:
            text = text[:700] + "\n[...]\n" + text[-1700:]
        excerpts.append(f'[{entry["question_id"]}]\n{text}')
    prior = ""
    if excerpts:
        prior = ("\n\nProvisional earlier work (verify it and ignore it when irrelevant):\n"
                 + "\n\n".join(excerpts))
    if part["type"] == "multiple_choice":
        output = f"""Return only valid JSON, without commentary:
{{"answers": [{{"question_id": {json.dumps(qid)}, "type": "multiple_choice", "answer": "..."}}]}}
The answer is the lowercase option label; use comma-separated labels only if multiple selections are requested."""
    else:
        output = """Write the complete answer in the question's language as plain text with ordinary LaTeX.
Use the governing equations, carry out the requested derivation and numerical substitutions,
and end with the result and units. Do not merely restate, plan, or defer the work.
For a sketch, specify its axes, curves or field lines, labels, and key features."""
    return f"""Solve only Part [{qid}] ({part["max_points"]:g} points) from this transcription.
Use its stated givens and any verbal figure description; do not answer a sibling part.
If a figure lacks a description, use a stated reasonable assumption rather than refusing.

{ctx.problem_text()}{prior}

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


def answer_problem(ctx) -> dict:
    answers = []
    for part in ctx.parts:
        qid = part["question_id"]
        is_mc = part["type"] == "multiple_choice"
        tokens = 384 if is_mc else max(1200, min(5200, 800 + int(part["max_points"] * 550)))
        repair = ""
        previous_output = ""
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
                    raise ValueError(f"Response cut off at the token limit ({reply.finish_reason!r}).")
                if is_mc:
                    answer = get_answer(parse_json(reply.text), part)
                else:
                    answer = reply.text.strip()
                if not answer:
                    raise ValueError(f"No usable answer string for {qid}.")
                answers.append({"question_id": qid, "type": part["type"], "answer": answer})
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
    result = {"answers": answers}
    if len(answers) == len(ctx.parts):
        try:
            ctx.validate(result)
        except ValueError:
            pass
    return result
