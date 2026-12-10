"""Focused plain-text answers with bounded recent dependency context."""
import json
import re

from meta_harness.api import CallError, parse_json


META = {
    "name": "c018_compact_mc_worked",
    "parent": "c012_compact_context",
    "rationale": "Direct multiple-choice JSON replies often guess from keywords and make avoidable high-variance errors; require concise option work followed by one strictly parsed final choice while leaving free response unchanged.",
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
        output = """Work out the choice before committing to it. In a concise solution, apply the
relevant definition or calculation to the question and test the plausible options;
do not merely guess from keywords. Determine from the wording whether one option
or every correct option is requested. Unless several selections are explicitly
requested, commit to exactly one best option and never hedge with multiple labels.

End with a separate final line containing exactly CHOICE: followed by the selected
lowercase label, for example CHOICE: b. If and only if several labels are requested,
separate them with commas. The response may contain ordinary text and LaTeX before
that line, but no JSON or Markdown fence. Do not add anything after the CHOICE line."""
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


def parse_choice(text: str):
    matches = re.findall(r"(?im)^[ \t]*CHOICE[ \t]*:[ \t]*([^\r\n]+)", text)
    for match in reversed(matches):
        value = match.strip().rstrip(".")
        if re.fullmatch(r"[A-Za-z0-9]+(?:\s*,\s*[A-Za-z0-9]+)*", value):
            return ",".join(label.strip().lower() for label in value.split(","))
    return None


def answer_problem(ctx) -> dict:
    answers = []
    for part in ctx.parts:
        qid = part["question_id"]
        is_mc = part["type"] == "multiple_choice"
        tokens = 1200 if is_mc else max(1200, min(5200, 800 + int(part["max_points"] * 550)))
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
                    prompt_for(ctx, part, answers, note), (), json_mode=False,
                    max_tokens=tokens, label=f"part_{qid}_{attempt + 1}",
                )
                previous_output = reply.text
                if not reply.complete:
                    raise ValueError(f"Response cut off at the token limit ({reply.finish_reason!r}).")
                if is_mc:
                    answer = parse_choice(reply.text)
                    if answer is None:
                        try:
                            answer = get_answer(parse_json(reply.text), part)
                        except ValueError:
                            answer = None
                else:
                    answer = reply.text.strip()
                if not answer:
                    raise ValueError(f"No usable final answer for {qid}.")
                answers.append({"question_id": qid, "type": part["type"], "answer": answer})
                break
            except (CallError, ValueError) as exc:
                if is_mc:
                    repair = f"""

The preceding reply could not be used: {exc}
Return a shorter check of the options and finish with exactly one final CHOICE: label
line. Do not return JSON or add text after that line.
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
