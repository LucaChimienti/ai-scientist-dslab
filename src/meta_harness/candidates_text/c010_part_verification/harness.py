"""A focused independent verification pass for each free-response answer."""
import json

from meta_harness.api import CallError, parse_json


META = {
    "name": "c010_part_verification",
    "parent": "c002_part_by_part",
    "rationale": "Completed focused answers still earn no credit for wrong signs, factors, requested quantities, and asserted derivations; independently recheck each free response while retaining it whenever verification fails.",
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
    rules = (
        'For this multiple-choice part, "answer" must contain only the selected '
        'lowercase option label, or comma-separated labels if several are requested.'
        if part["type"] == "multiple_choice" else
        'For this free-response part, "answer" must be a complete solution in the '
        "examination language. Show the requested intermediate equations and "
        "justification, then state the final expression and any units. For a sketch, "
        "describe axes, geometry, labels, and essential features precisely in words."
    )
    return f"""Answer only part [{qid}] of this physics problem; it is worth {part["max_points"]:g} points.
The full transcription supplies shared definitions and context. Use the verbal
figure descriptions where relevant and state a reasonable assumption if visual
information is absent. Never refuse solely because a figure has no description.

{ctx.problem_text()}

Focus exclusively on the instruction labelled Part [{qid}]. Distinct parts under
one heading may concern different systems: do not transfer notation or quantities
between them unless the current part explicitly does so. Give a definite, complete
answer rather than a sequence of speculative alternatives.{prior}

Return one JSON object of the form
{{"answers": [{{"question_id": {json.dumps(qid)}, "type": {json.dumps(part["type"])}, "answer": "..."}}]}}
with exactly one array entry for [{qid}]. Use properly escaped LaTeX inside the JSON
answer string. {rules}
Return valid JSON only, without Markdown fences or commentary.{repair}"""


def verification_prompt(ctx, part: dict, answer: str) -> str:
    qid = part["question_id"]
    return f"""Independently verify and, only where needed, correct this solution to part
[{qid}] of the physics problem below. Redo the governing calculation or proof rather
than merely agreeing with the proposal. Check that it addresses the requested
quantity, uses this part's definitions and figure description, includes substantive
intermediate steps, and satisfies signs, factors, units, and stated constraints.
Keep the original result and wording when no concrete error is found. If there is
an error, replace it with a complete corrected solution in the examination language.
Do not introduce speculative alternatives or unrelated earlier-part notation.

PROBLEM:
{ctx.problem_text()}

PROPOSED SOLUTION FOR [{qid}]:
{answer}

Return one JSON object of the form
{{"answers": [{{"question_id": {json.dumps(qid)}, "type": {json.dumps(part["type"])}, "answer": "..."}}]}}
with exactly one array entry for [{qid}]. The answer string must contain the final
complete solution, with properly escaped LaTeX. Return valid JSON only, without
Markdown fences, a review, or commentary."""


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
                    prompt_for(ctx, part, answers, note), (), json_mode=True,
                    max_tokens=tokens, label=f"part_{qid}_{attempt + 1}",
                )
                previous_output = reply.text
                if not reply.complete:
                    raise ValueError(f"Response cut off at the token limit ({reply.finish_reason!r}).")
                answer = get_answer(parse_json(reply.text), part)
                if answer is None:
                    raise ValueError(f"No usable answer string for {qid}.")
                if not is_mc and len(ctx.call_records()) + remaining < 24:
                    try:
                        checked = ctx.call(
                            verification_prompt(ctx, part, answer), (), json_mode=True,
                            max_tokens=tokens, label=f"verify_{qid}",
                        )
                        if checked.complete:
                            revised = get_answer(parse_json(checked.text), part)
                            if revised is not None:
                                answer = revised
                    except (CallError, ValueError):
                        # Verification is optional: never sacrifice a usable initial answer.
                        pass
                answers.append({"question_id": qid, "type": part["type"], "answer": answer})
                break
            except (CallError, ValueError) as exc:
                repair = f"""

The preceding reply could not be used: {exc}
Return only a shorter but complete object for [{qid}]. Do not spend the response
on copied problem text or deliberation, and do not end in mid-sentence.
"""
    result = {"answers": answers}
    if len(answers) == len(ctx.parts):
        try:
            ctx.validate(result)
        except ValueError:
            pass
    return result
