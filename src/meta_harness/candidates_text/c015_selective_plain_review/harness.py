"""Selective plain-text review of high-point focused derivations."""
import json

from meta_harness.api import CallError, parse_json


META = {
    "name": "c015_selective_plain_review",
    "parent": "c006_plain_parts",
    "rationale": "High-point derivations lose most credit through unsupported assertions and results violating original constraints, while blanket JSON revision damaged good short answers; add a conservative plain-text review only for parts worth at least eight points.",
    "helpers": [],
    "settings": {"default": {}},
}


def prompt_for(ctx, part: dict, previous: list[dict], repair: str = "") -> str:
    qid = part["question_id"]
    if previous:
        prior = "\n\n".join(
            f'[{entry["question_id"]}]\n{entry["answer"][:5000]}' for entry in previous
        )
        prior = f"""

Earlier answers are supplied only as optional context for cross-references:
{prior}
Treat them as provisional. Independently check anything you use from them.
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


def review_prompt(ctx, part: dict, answer: str) -> str:
    qid = part["question_id"]
    return f"""Review only the proposed answer to part [{qid}] against the original problem.
Redo the central derivation independently. Directly test the proposal against all
applicable givens, governing equations, initial and boundary conditions, matching
conditions, requested special cases, normalization, signs, and units. A missing
requested derivation or a result that contradicts one of these conditions is a
concrete error. Do not revise merely for style, brevity, an equivalent convention,
or a speculative alternative.

ORIGINAL PROBLEM:
{ctx.problem_text()}

PROPOSED ANSWER TO [{qid}]:
{answer}

If there is no concrete error, return exactly KEEP and nothing else. If you find a
concrete error, begin the first line with CORRECTED SOLUTION: and then return a full,
standalone corrected solution as ordinary text in the examination language. Include
all necessary intermediate steps, not a review or a patch fragment, and ensure that
the replacement itself passes the same checks. Use ordinary LaTeX without JSON."""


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


def correction(text: str):
    stripped = text.strip()
    if stripped.upper().startswith("KEEP"):
        return None
    marker = "CORRECTED SOLUTION:"
    if marker not in stripped:
        return None
    revised = stripped.split(marker, 1)[1].strip()
    return revised if len(revised) >= 80 else None


def answer_problem(ctx) -> dict:
    answers = []
    for index, part in enumerate(ctx.parts):
        qid = part["question_id"]
        is_mc = part["type"] == "multiple_choice"
        tokens = 384 if is_mc else max(1200, min(5200, 800 + int(part["max_points"] * 550)))
        remaining = len(ctx.parts) - index - 1
        repair = ""
        previous_output = ""
        for attempt in range(2):
            if len(ctx.call_records()) + remaining >= 24:
                break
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
                needs_review = not is_mc and part["max_points"] >= 8
                if needs_review and len(ctx.call_records()) + remaining < 24:
                    try:
                        checked = ctx.call(
                            review_prompt(ctx, part, answer), (), json_mode=False,
                            max_tokens=tokens, label=f"review_{qid}",
                        )
                        if checked.complete:
                            answer = correction(checked.text) or answer
                    except (CallError, ValueError):
                        pass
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
