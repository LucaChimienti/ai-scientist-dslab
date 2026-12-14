"""Separate mathematical work from strict answer-object formatting.

The first reply is allowed to be ordinary worked text.  A fresh request then turns
that work into the required object, with validation-aware format retries.
"""
import json

from meta_harness.api import CallError, parse_json


META = {
    "name": "c001_work_then_extract",
    "parent": "c000_baseline",
    "rationale": "Remove JSON constraints while reasoning: both targets assert results and mix tasks in one large reply; work first and extract separately.",
    "helpers": [],
    "settings": {"default": {}},
}


TYPE_RULES = r"""Each entry must contain exactly "question_id", "type", and "answer".
Copy each question_id and type exactly from the list. For multiple choice, the
answer is only the lowercase option label, or comma-separated lowercase labels
when several were requested. For free response, the answer is a complete finished
solution in the examination language, including every requested derivation,
justification, expression, and unit. Use JSON-escaped LaTeX for mathematics.
For a sketch, describe its axes, geometry, labels, and important features in words.
Return only the JSON object, with no Markdown fences or surrounding commentary.
"""


def part_list(ctx) -> str:
    return "\n".join(
        f'- "{p["question_id"]}": {p["type"]}, {p["max_points"]:g} points'
        for p in ctx.parts
    )


def solve_prompt(ctx) -> str:
    return f"""Solve Problem {ctx.problem_id} of a physics examination from this transcription.
Use the supplied verbal figure descriptions as evidence. If visual information is
not described, state a reasonable assumption and continue; do not refuse.

{ctx.problem_text()}

Treat every listed part as a separate task, even when several topics share a
problem heading. First identify the quantities applying to that part, then work
carefully. Show the intermediate equations for requested derivations rather than
merely restating the result. Do not carry a definition from an unrelated part into
the current one. Work proportionally to the available points and resist proposing
many speculative alternatives: commit to the best justified solution.

Write the worked answers in the examination language, under headings of the form
[question_id], in the requested order. Multiple-choice headings need only their
selected label or labels. Free-response headings should contain the complete
calculation and a clear final result. Make every answer complete. This is the
working stage, so do not write a JSON object yet."""


def format_prompt(ctx, work: str, error: str = "", bad: str = "") -> str:
    repair = ""
    if error:
        repair = f"""

The preceding formatting attempt failed for this reason: {error}
Its output was:
{bad[-10000:]}
Repair it rather than starting a new solution. Pay special attention to missing
entries, exact identifiers, complete JSON strings, and escaped backslashes.
"""
    return f"""Convert the worked solution below into the required final answer object.
Preserve valid calculations and conclusions; remove rejected scratch branches.
Do not reduce a worked free-response solution to a bare final number.

PROBLEM:
{ctx.problem_text()}

WORKED SOLUTION:
{work}

Return one JSON object with an "answers" array containing exactly these entries,
in this order and with no additional entries:
{part_list(ctx)}

{TYPE_RULES}{repair}"""


def valid_entries(value, ctx) -> list[dict]:
    """Keep only well-formed entries for actual question identifiers."""
    raw = value.get("answers", []) if isinstance(value, dict) else value
    if not isinstance(raw, list):
        return []
    found = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        qid = item.get("question_id")
        answer = item.get("answer")
        if isinstance(answer, list):
            answer = ",".join(str(x).strip() for x in answer)
        if isinstance(answer, (int, float)) and not isinstance(answer, bool):
            answer = str(answer)
        if isinstance(qid, str) and isinstance(answer, str) and answer.strip():
            found[qid] = answer.strip()
    result = []
    for part in ctx.parts:
        qid = part["question_id"]
        if qid in found:
            result.append({"question_id": qid, "type": part["type"], "answer": found[qid]})
    return result


def merged(found: dict, entries: list[dict]) -> None:
    for entry in entries:
        found[entry["question_id"]] = entry


def answer_problem(ctx) -> dict:
    work = ""
    last_error = "No worked solution was returned."
    for attempt in range(2):
        try:
            reply = ctx.call(
                solve_prompt(ctx), (), json_mode=False, max_tokens=12000,
                label=f"work_{attempt + 1}",
            )
            if reply.text.strip():
                work = reply.text
                break
            last_error = f"Empty working reply (finish_reason={reply.finish_reason!r})."
        except CallError as exc:
            last_error = str(exc)
    if not work:
        raise ValueError(last_error)

    found = {}
    error = ""
    bad = ""
    for attempt in range(3):
        try:
            reply = ctx.call(
                format_prompt(ctx, work, error, bad), (), json_mode=True,
                max_tokens=12000, label=f"extract_{attempt + 1}",
            )
            if not reply.complete:
                raise ValueError(f"Incomplete response: finish_reason={reply.finish_reason!r}")
            value = parse_json(reply.text)
            entries = valid_entries(value, ctx)
            merged(found, entries)
            ordered = [found[p["question_id"]] for p in ctx.parts
                       if p["question_id"] in found]
            if len(ordered) == len(ctx.parts):
                result = {"answers": ordered}
                ctx.validate(result)
                return result
            missing = [p["question_id"] for p in ctx.parts if p["question_id"] not in found]
            bad = reply.text
            error = "Missing valid entries for: " + ", ".join(missing)
        except (CallError, ValueError) as exc:
            error = str(exc)
            try:
                bad = reply.text
            except (NameError, UnboundLocalError):
                bad = ""
    return {"answers": [found[p["question_id"]] for p in ctx.parts
                        if p["question_id"] in found]}
