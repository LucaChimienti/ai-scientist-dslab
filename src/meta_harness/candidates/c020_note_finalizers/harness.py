"""Keep focused calls but make multiple-choice decisions recoverable from prose."""
import json
import re
from meta_harness.api import BudgetExceeded, CallError

META = {
    "name": "c020_note_finalizers",
    "parent": "c018_subpart_anchors",
    "rationale": "Focused calls frequently reach the token limit with no visible answer, then discard all completed reasoning and restart from the pages, which can return only a transcription; finalize the existing partial text and reasoning notes in one bounded no-thinking call instead.",
    "helpers": [],
    "settings": {"default": {}},
}

PROMPT = r"""Answer only subpart {qid} of Problem {problem} from the attached exam pages.
Locate that exact subpart and read all setup, equations, figures, and options it depends on.
Ignore other problems and do not solve other subparts. Work in the exam's language.
This subpart has type {kind} and is worth {points:g} points.

Identifiers are answer metadata, not necessarily text printed on the page. Use the statement order and
printed hierarchy to map the requested identifier: underscores denote nested parenthesized levels,
and every character of a roman numeral matters. Before solving, quote or precisely restate only the
one printed statement you mapped to {qid}, then check that it is indeed the requested item. Do not
switch to a neighboring item or solve an entire statement list when only one member is requested.

{earlier}
{output_rule}
Finalize promptly without repeatedly restarting or transcribing the whole problem.
"""
MC_RULE = """If this item is one statement within a printed list, evaluate only its own statement, not the
whole list as one question. Read the actual printed answer scheme rather than assuming that options
are consecutive letters. In at most three sentences, identify the correct option(s); do not transcribe
all option contents. Then finish on a separate line exactly of the form:
ANSWER: <printed lowercase label or comma-separated labels with no spaces>
Never substitute option contents or numerical positions for the printed labels."""
FR_RULE = """Return a self-contained solution for this subpart, including the important derivation or
justification, requested intermediate quantities, final expressions, and units. Use readable LaTeX.
For a requested sketch, describe its geometry, axes, labels, and essential features precisely. Do not
add a question identifier, JSON markup, or commentary about the task."""

FINALIZE = r"""Finish subpart {qid} of Problem {problem} using the existing working notes below.
The previous response was cut off before a usable final answer. Preserve its valid reading and work;
do not restart, transcribe the question again, or spend the response debating alternatives. If the
notes are incomplete or conflict, commit to the best answer supported by them.
This subpart has type {kind}. {output_rule}

Existing partial answer and working notes:
{working}

Return only the completed final answer now, not commentary about these instructions.
"""


def clean_text(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1]).strip()
    return text


def valid_choice(text):
    text = clean_text(text).strip(" \t\"'*_`~").lower().rstrip(".")
    text = re.sub(r"\s*,\s*", ",", text)
    return text if re.fullmatch(r"[a-z0-9]+(?:,[a-z0-9]+)*", text) else None


def extract_choice(text):
    """Accept a bare label or an explicit/standalone final label, never arbitrary words in prose."""
    text = clean_text(text)
    direct = valid_choice(text)
    if direct is not None:
        return direct
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in reversed(lines[-16:]):
        stripped = line.strip(" \t*_`~")
        match = re.match(
            r"(?i)^(?:answer|final\s+answer|antwort|correct\s+(?:option|answer)s?|selected\s+labels?)"
            r"(?:\s+(?:is|are))?\s*[:\-]\s*(.*)$", stripped)
        payload = match.group(1).strip() if match else stripped
        choice = valid_choice(payload)
        if choice is not None and (match or len(stripped) <= 40):
            return choice
        # A reply such as "c) <option text>" still explicitly identifies its label.
        led = re.match(r"^\(?([a-z0-9]+)\)\s+\S", payload, re.IGNORECASE)
        if led:
            return led.group(1).lower()
    return None


def answer_problem(ctx):
    answers = []
    title = f" ({ctx.problem['title']})" if ctx.problem.get("title") else ""
    for index, part in enumerate(ctx.parts, 1):
        if len(ctx.call_records()) >= 24:
            break
        qid, kind = part["question_id"], part["type"]
        earlier = ""
        if answers:
            earlier = "Earlier answers for this same problem:\n" + json.dumps(answers, ensure_ascii=False)
        rule = MC_RULE if kind == "multiple_choice" else FR_RULE
        prompt = PROMPT.replace("{qid}", qid).replace("{problem}", ctx.problem_id + title).replace(
            "{kind}", kind).replace("{points:g}", str(part["max_points"])).replace(
            "{earlier}", earlier).replace("{output_rule}", rule)
        safe_qid = re.sub(r"[^a-zA-Z0-9]+", "_", qid)
        answer = None
        working = ""
        try:
            reply = ctx.call(prompt, ctx.problem_pages, max_tokens=4000,
                             label=f"part_{index}_{safe_qid}")
            text = clean_text(reply.text)
            working = (reply.text + "\n\n" + reply.reasoning).strip()
            if kind == "multiple_choice":
                answer = extract_choice(text) if reply.complete else None
            elif text and reply.complete:
                answer = text
        except BudgetExceeded:
            break
        except CallError:
            pass
        if answer is None and len(ctx.call_records()) < 24:
            if working:
                final_prompt = FINALIZE.replace("{qid}", qid).replace(
                    "{problem}", ctx.problem_id + title).replace("{kind}", kind).replace(
                    "{output_rule}", rule).replace("{working}", working[-45000:])
                images = ()
            else:
                final_prompt = prompt + "\nReturn only the final answer now."
                images = ctx.problem_pages
            try:
                retry = ctx.call(final_prompt, images, thinking="off", max_tokens=3000,
                                 label=f"finalize_{index}_{safe_qid}")
                text = clean_text(retry.text)
                if kind == "multiple_choice":
                    answer = extract_choice(text)
                elif text:
                    answer = text
            except BudgetExceeded:
                break
            except CallError:
                pass
        if answer is not None:
            answers.append({"question_id": qid, "type": kind, "answer": answer})
    return {"answers": answers}
