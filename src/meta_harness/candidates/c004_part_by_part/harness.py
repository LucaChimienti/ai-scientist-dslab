"""Focus each request on one subpart while carrying earlier answers forward."""
import json
import re
from meta_harness.api import BudgetExceeded, CallError

META = {
    "name": "c004_part_by_part",
    "parent": "c000_baseline",
    "rationale": "Both targets lose track of subquestions in large multi-page, multi-part requests; test focused part-by-part solving with earlier answers as context and plain-text output to remove simultaneous JSON and cross-part interference.",
    "helpers": [],
    "settings": {"default": {}},
}

PROMPT = r"""Answer only subpart {qid} of Problem {problem} from the attached exam pages.
Locate that exact subpart and read all setup, equations, figures, and options it depends on.
Ignore other problems and do not solve other subparts. Work in the exam's language.
This subpart has type {kind} and is worth {points:g} points.

{earlier}
{output_rule}
Finalize promptly without repeatedly restarting or transcribing the whole problem.
"""
MC_RULE = """Return only the exact printed lowercase option label. If several correct labels are explicitly
requested, return them comma-separated with no spaces. Never substitute option contents or numbers."""
FR_RULE = """Return a self-contained solution for this subpart, including the important derivation or
justification, requested intermediate quantities, final expressions, and units. Use readable LaTeX.
For a requested sketch, describe its geometry, axes, labels, and essential features precisely. Do not
add a question identifier, JSON markup, or commentary about the task."""


def clean_text(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1]).strip()
    return text


def valid_choice(text):
    text = clean_text(text).strip("\"'").lower()
    text = re.sub(r"\s*,\s*", ",", text)
    return text if re.fullmatch(r"[a-z0-9]+(?:,[a-z0-9]+)*", text) else None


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
        try:
            reply = ctx.call(prompt, ctx.problem_pages, max_tokens=4000,
                             label=f"part_{index}_{safe_qid}")
            text = clean_text(reply.text)
            if kind == "multiple_choice":
                answer = valid_choice(text) if reply.complete else None
            elif text and reply.complete:
                answer = text
        except BudgetExceeded:
            break
        except CallError:
            pass
        if answer is None and len(ctx.call_records()) < 24:
            try:
                retry = ctx.call(prompt + "\nReturn only the final answer now.", ctx.problem_pages,
                                 thinking="off", max_tokens=2000,
                                 label=f"retry_{index}_{safe_qid}")
                text = clean_text(retry.text)
                if kind == "multiple_choice":
                    answer = valid_choice(text)
                elif text:
                    answer = text
            except BudgetExceeded:
                break
            except CallError:
                pass
        if answer is not None:
            answers.append({"question_id": qid, "type": kind, "answer": answer})
    return {"answers": answers}
