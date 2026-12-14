"""Focused answers with strict, option-aware multiple-choice validation and repair."""
import json
import re

from meta_harness.api import CallError, parse_json


META = {
    "name": "c027_validated_choices",
    "parent": "c012_compact_context",
    "rationale": "Complete JSON replies sometimes put an option's formula or prose in the answer field; the harness accepts it, the runner later drops that item, and the invalid text contaminates subsequent context. Validate choices against the current part's printed labels and use the existing retry to demand a canonical label.",
    "helpers": [],
    "settings": {"default": {}},
}


PART_HEADER = re.compile(r"(?m)^Part \[([^\]\n]+)\] \([^\n]*points\):\n")
OPTION = re.compile(r"(?m)^[ \t]*\(([A-Za-z0-9]+)\)[ \t]+")


def option_labels(text: str, qid: str) -> list[str]:
    matches = list(PART_HEADER.finditer(text))
    for index, match in enumerate(matches):
        if match.group(1) != qid:
            continue
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        chunk = text[match.start():end]
        return [label.lower() for label in OPTION.findall(chunk)]
    return []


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
        allowed = option_labels(ctx.problem_text(), qid)
        allowed_text = ", ".join(allowed) if allowed else "the printed labels"
        output = f"""Return one JSON object of the form
{{"answers": [{{"question_id": {json.dumps(qid)}, "type": {json.dumps(part["type"])}, "answer": "..."}}]}}
with exactly one array entry for [{qid}]. For this multiple-choice part, "answer"
must contain only the selected lowercase option label, or comma-separated labels
if several are requested. Never put an option's formula or prose in this field.
The only labels printed for this part are: {allowed_text}.
Return valid JSON only, without Markdown or commentary."""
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


def canonical_choice(answer, allowed: list[str]):
    if not isinstance(answer, str) or not allowed:
        return answer
    text = answer.strip().lower()
    direct = re.fullmatch(
        r"(?:option|choice|answer|antwort)?\s*\(?([a-z0-9]+)\)?\.?", text
    )
    if direct and direct.group(1) in allowed:
        return direct.group(1)
    tokens = [token.strip().strip("().") for token in text.split(",")]
    if tokens and all(token in allowed for token in tokens):
        return ",".join(dict.fromkeys(tokens))
    return None


def answer_problem(ctx) -> dict:
    answers = []
    for part in ctx.parts:
        qid = part["question_id"]
        is_mc = part["type"] == "multiple_choice"
        allowed = option_labels(ctx.problem_text(), qid) if is_mc else []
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
                    answer = canonical_choice(get_answer(parse_json(reply.text), part), allowed)
                    if not answer:
                        raise ValueError(
                            f"The answer was not a printed option label for {qid}; "
                            f"use only {', '.join(allowed) or 'the printed labels'}."
                        )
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
Return only a shorter but complete object for [{qid}]. Copy only the label, never
its formula, units, or prose. If several selections are requested, separate their
labels with commas; otherwise return exactly one label.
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
