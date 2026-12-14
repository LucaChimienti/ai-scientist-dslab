"""The focused per-part harness with less random answer sampling."""
import json

from meta_harness.api import CallError, parse_json


META = {
    "name": "c007_part_low_temp",
    "parent": "c002_part_by_part",
    "rationale": "Focused calls still contain sampled sign flips, contradictory choices, malformed equations, and repetitive output; test lower sampling variance without changing the successful request structure.",
    "helpers": [],
    "settings": {"default": {"temperature": 0.2}},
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
        if part["type"] == "multiple_choice":
            tokens = 384
        else:
            tokens = max(1200, min(5200, 800 + int(part["max_points"] * 550)))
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
                    prompt_for(ctx, part, answers, note), (), json_mode=True,
                    max_tokens=tokens, label=f"part_{qid}_{attempt + 1}",
                )
                previous_output = reply.text
                if not reply.complete:
                    raise ValueError(f"Response cut off at the token limit ({reply.finish_reason!r}).")
                value = parse_json(reply.text)
                answer = get_answer(value, part)
                if answer is None:
                    raise ValueError(f"No usable answer string for {qid}.")
                entry = {"question_id": qid, "type": part["type"], "answer": answer}
                answers.append(entry)
                break
            except (CallError, ValueError) as exc:
                repair = f"""

The preceding reply could not be used: {exc}
Return only a shorter but complete object for [{qid}]. Do not spend the response
on copied problem text or deliberation, and do not end in mid-sentence.
"""
        # A failed part does not prevent later independent parts from being answered.
    result = {"answers": answers}
    if len(answers) == len(ctx.parts):
        try:
            ctx.validate(result)
        except ValueError:
            # Preserve the other syntactically valid entries for the runner to keep.
            pass
    return result
