"""Multiple-choice voting with rotated option positions; other parts are unchanged."""
import json
import re
from collections import Counter

from meta_harness.api import CallError, parse_json


META = {
    "name": "c025_permuted_mc_vote",
    "parent": "c012_compact_context",
    "rationale": "Direct multiple-choice samples fluctuate and sometimes collapse onto positional label patterns, so ordinary voting repeats the same bias; rotate option positions while keeping labels attached to their content and aggregate three responses.",
    "helpers": [],
    "settings": {"default": {}},
}


PART_HEADER = re.compile(r"(?m)^Part \[([^\]\n]+)\] \([^\n]*points\):\n")
OPTION_HEADER = re.compile(r"(?m)^[ \t]*\([A-Za-z0-9]+\)[ \t]+")


def rotated_options(text: str, qid: str, shift: int) -> str:
    """Rotate only the requested part's option blocks, preserving their labels."""
    if not shift:
        return text
    matches = list(PART_HEADER.finditer(text))
    for index, match in enumerate(matches):
        if match.group(1) != qid:
            continue
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        chunk = text[match.start():end]
        options = list(OPTION_HEADER.finditer(chunk))
        if len(options) < 2:
            return text
        blocks = []
        for option_index, option in enumerate(options):
            block_end = options[option_index + 1].start() if option_index + 1 < len(options) else len(chunk)
            blocks.append(chunk[option.start():block_end])
        amount = shift % len(blocks)
        rotated = blocks[amount:] + blocks[:amount]
        new_chunk = chunk[:options[0].start()] + "".join(rotated)
        return text[:match.start()] + new_chunk + text[end:]
    return text


def prompt_for(ctx, part: dict, previous: list[dict], repair: str = "", shift: int = 0) -> str:
    qid = part["question_id"]
    text = rotated_options(ctx.problem_text(), qid, shift) if part["type"] == "multiple_choice" else ctx.problem_text()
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

{text}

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


def vote_key(answer: str) -> str:
    return ",".join(label.strip().lower() for label in answer.split(","))


def answer_problem(ctx) -> dict:
    answers = []
    for index, part in enumerate(ctx.parts):
        qid = part["question_id"]
        is_mc = part["type"] == "multiple_choice"
        tokens = 384 if is_mc else max(1200, min(5200, 800 + int(part["max_points"] * 550)))
        remaining = len(ctx.parts) - index - 1
        attempts = 3 if is_mc else 2
        votes = []
        repair = ""
        previous_output = ""
        for attempt in range(attempts):
            if is_mc and len(ctx.call_records()) + remaining >= 24:
                break
            if not is_mc and len(ctx.call_records()) >= 24:
                return {"answers": answers}
            note = repair
            if previous_output:
                note += f"\nThe unusable previous output was:\n{previous_output[-6000:]}"
            try:
                reply = ctx.call(
                    prompt_for(ctx, part, answers, note, attempt if is_mc else 0), (), json_mode=is_mc,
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
                if is_mc:
                    votes.append(answer)
                    repair = ""
                    previous_output = ""
                    continue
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
        if is_mc and votes:
            counts = Counter(vote_key(vote) for vote in votes)
            selected = counts.most_common(1)[0][0]
            answer = next(vote for vote in votes if vote_key(vote) == selected)
            answers.append({"question_id": qid, "type": part["type"], "answer": answer})
    result = {"answers": answers}
    if len(answers) == len(ctx.parts):
        try:
            ctx.validate(result)
        except ValueError:
            pass
    return result
