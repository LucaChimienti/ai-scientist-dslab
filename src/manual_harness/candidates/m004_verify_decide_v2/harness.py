"""v2 of m001_verify_decide after its step-2 screen (Mistral: 0 parts up, 2 down; Apertus: verifier unparsed).
Same post-stage (extract check sheets, tool checks, fresh-context verifier, keep-or-revise, guard), with:
- parsing: a bare JSON list is accepted wherever an object {"key": [...]} is asked for (Apertus);
- extraction: plain-ASCII SymPy only, the requested quantity only (no "x =", no equation "= 0"), and a
  "units" field: in natural units (c = 1, hbar = 1, ...) the units check is skipped; the harness also strips a
  left-hand side and normalizes unit superscripts, since tools.py stays unchanged (m001-m003 pin its hash);
- gate: a part is flagged only on a "wrong" verdict with a concrete issue, or a failed tool check;
  "suspect" no longer flags;
- decide: KEEP is the default; REVISE needs a quoted wrong step from the part's own answer and the corrected
  result; the guard reverts a revision without that quote, or a free-response revision shorter than half
  of the original answer."""
import json
import re
from meta_harness.api import MAX_CALLS_PER_PROBLEM, BudgetExceeded, CallError, parse_json
from manual_harness.tools import check_sheet, failures, regressions

META = {
    "name": "m004_verify_decide_v2",
    "parent": "m001_verify_decide",
    "source_run": "c027_grounded_serializers",
    "author": "manual",
    "rationale": "m001 on 2 Mistral exams changed 6 parts: 0 up, 2 down (-5.5 points). Its tool flags were "
                 "false alarms (natural units c = 1, an equation extracted as the result), its verifier flagged "
                 "correct answers on 'suspect', and the solver revised every flagged part (0 KEEP). Apertus "
                 "answered the verifier with a bare JSON list, which m001 could not parse. v2: stricter "
                 "extraction with a natural-units switch, flags only on 'wrong' or a failed tool check, KEEP by "
                 "default with a quoted error required to revise, and bare lists accepted.",
    "helpers": [],
    "settings": {"default": {"temperature": 0.2}},
}
# The three manual candidates share this file; only MODE and META differ.
MODE = {"tools": True, "verifier": True}

SHEET_SPEC = r"""For free-response parts whose final result is one formula or number, also give:
- "expr": only the requested quantity's value, in plain ASCII SymPy syntax, e.g. sqrt(2*g*h) or
  (G*M/omega**2)**(1/3): never LaTeX (no backslashes, no \frac), no left-hand side ("v = ..."), and not an
  equation such as an equation of motion set to zero; plain ASCII symbol names such as v0, omega, theta, r_S;
  "" if the result is not a single formula
- "units": "natural" if the problem or answer sets constants such as c = 1 or hbar = 1, otherwise "SI"
- "symbols": {name: SI unit} for every symbol in expr; write units with m, s, kg, g, K, A, mol, N, J, W, Pa, V,
  C, T, Hz, eV, ohm, F, H, rad, km, cm, mm, nm, min, h, L, bar, atm and * / ** (e.g. "m/s**2"); "1" if
  dimensionless
- "expected_unit": the unit the requested quantity must have ("1" if dimensionless)
- "values": {name: number} for the symbols whose numerical values are given, in the units stated under
  "symbols"; {} if none
- "claimed": the numerical final value the answer states, in expected_unit, or null"""

EXTRACT = r"""These are your answers to Problem {problem} of the attached exam. For every listed part, fill a check
sheet that restates the answer's own final result. Do not correct or re-solve anything in this step.

Parts:
{parts}

Answers:
{answers}

Return one JSON object {"sheets": [...]} with one entry per listed part, in this order, each with
- "question_id": the part's identifier
- "final": the answer's final result in one short line (for multiple choice: the chosen labels)
{spec}
No commentary.
"""

VERIFY = r"""Check the final results below for Problem {problem} of the attached exam pages. Someone else wrote them.
For each part, find its exact statement and givens on the pages and judge whether the final result answers
what is asked and is correct.
{tool_note}
Parts and final results:
{finals}

Rules:
- The verdict is "ok" unless you can name a concrete error: a misread given, the wrong requested quantity, a
  wrong sign, factor, unit or limit, a wrong option, or a failed automatic check.
- "evidence" says how you know: "tool" (a failed automatic check), "recomputation" (you recomputed the result
  and got something else; state your result in "issue") or "reading" (the statement or figure says otherwise;
  quote it in "issue").
- Never flag a part for missing explanation, notation or style.

You may reason first. End with one JSON object {"checks": [{"question_id": ..., "verdict": "ok" | "suspect" |
"wrong", "issue": "...", "evidence": "tool" | "recomputation" | "reading"}]} with one entry per listed part.
"""
TOOL_NOTE = r"""Automatic checks were run on each extracted formula (units, numerical recomputation, finiteness). A failed
check is strong evidence of an error; "n/a" means the check could not be run and is no evidence either way.
"""

DECIDE = r"""You answered Problem {problem} of the attached exam. A reviewer or an automatic check questioned some of
your answers. Reviewers and automatic checks are often wrong: an automatic check can misread units (for
example when the exam sets c = 1) or the extracted formula. KEEP is the default. For each part below,
re-read its statement on the pages and your own answer, then decide:
- KEEP unless you can point to the exact wrong step in your own answer: say in one or two sentences why
  the feedback does not apply;
- REVISE only if you find that wrong step: first write "ERROR:" followed by the wrong line quoted from your
  answer, then the complete corrected answer for that part (all important equations, intermediate steps and
  the final result with units, in the exam's language), at least as complete as the original.
For multiple choice, REVISE only if you can name the statement on the pages that rules out your choice,
and end with the exact printed lowercase label(s).

{items}

Write one section per part, headed [question_id], starting with the line "DECISION: KEEP" or
"DECISION: REVISE". Do not output JSON in this step.
"""

SERIALIZE = r"""Convert these decisions for Problem {problem} into the required JSON object. The attached exam pages are
authoritative for printed option labels. Do not change any decision or invent new content.

Required entries, in this order:
{parts}

Return one JSON object {"decisions": [...]} with one entry per listed part, each with
- "question_id"
- "decision": "keep" or "revise"
- "error_quote": for "revise", the wrong line quoted after "ERROR:"; "" for "keep"
- "answer": for "revise", the complete corrected answer (derivation and final result, in the exam's
  language; multiple choice: only the exact printed lowercase labels, comma-separated without spaces);
  "" for "keep"
For a free-response revision, also restate its new final result:
{spec}
Use properly escaped LaTeX in JSON strings. No Markdown or commentary.

Decisions:
{text}
"""

EVIDENCE = {"tool", "recomputation", "reading"}
VERDICTS = {"ok", "suspect", "wrong"}
SHEET_KEYS = ("expr", "units", "symbols", "expected_unit", "values", "claimed")


def part_line(part):
    return f'- "{part["question_id"]}": {part["type"]}, {part["max_points"]:g} points'


def problem_name(ctx):
    title = f" ({ctx.problem['title']})" if ctx.problem.get("title") else ""
    return ctx.problem_id + title


def calls_left(ctx):
    return MAX_CALLS_PER_PROBLEM - len(ctx.call_records())


def last_object(text, key):
    """The last JSON object in `text` that starts with {"key": ...}, or else the last bare JSON list of objects
    (returned as {key: list}); None if neither parses."""
    found = _last_keyed(text, key)
    if found is not None:
        return found
    starts = [m.start() for m in re.finditer(r'\[\s*\{', text or "")]
    for start in reversed(starts):
        end = (text or "").rfind("]")
        while end > start:
            try:
                value = parse_json(text[start:end + 1])
            except (ValueError, TypeError):
                end = text.rfind("]", start, end)
                continue
            if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
                return {key: value}
            break
    return None


def _last_keyed(text, key):
    """The last JSON object in `text` that starts with {"key": ...}; None if none parses."""
    starts = [m.start() for m in re.finditer(r'\{\s*"' + re.escape(key) + r'"\s*:', text or "")]
    for start in reversed(starts):
        end = text.rfind("}")
        while end > start:
            try:
                value = parse_json(text[start:end + 1])
            except (ValueError, TypeError):
                end = text.rfind("}", start, end)
                continue
            if isinstance(value, dict) and isinstance(value.get(key), list):
                return value
            break
    return None


def by_id(entries, parts):
    """First entry per listed question_id from a list of dicts."""
    wanted, out = {p["question_id"] for p in parts}, {}
    for entry in entries if isinstance(entries, list) else []:
        if isinstance(entry, dict) and entry.get("question_id") in wanted and entry["question_id"] not in out:
            out[entry["question_id"]] = entry
    return out


SUPERSCRIPTS = {"\u00b2": "**2", "\u00b3": "**3", "\u207b\u00b9": "**-1", "\u207b\u00b2": "**-2", "\u207b\u00b3": "**-3",
                "\u00b7": "*", "\u22c5": "*", "^": "**"}


def unit_text(unit):
    text = str(unit) if unit is not None else ""
    for old, new in SUPERSCRIPTS.items():
        text = text.replace(old, new)
    return text.strip()


def prepared(sheet):
    """The sheet as tools.check_sheet gets it: left-hand side removed, units normalized; in natural units
    the expected unit is dropped, so the units check is n/a (values are still recomputed as numbers)."""
    if not isinstance(sheet, dict):
        return sheet
    out = dict(sheet)
    expr = out.get("expr")
    if isinstance(expr, str) and "=" in expr:
        out["expr"] = expr.rsplit("=", 1)[1].strip()
    if isinstance(out.get("symbols"), dict):
        out["symbols"] = {k: unit_text(v) for k, v in out["symbols"].items()}
    if "expected_unit" in out:
        out["expected_unit"] = unit_text(out["expected_unit"])
    if str(out.get("units", "")).strip().lower() == "natural":
        out.pop("expected_unit", None)
        out["symbols"] = {k: "1" for k in (out.get("symbols") or {})}
    return out


def normalize_label(text):
    return re.sub(r"\s*,\s*", ",", str(text).strip().lower())


def valid_label(text):
    return bool(re.fullmatch(r"[a-z0-9]+(?:,[a-z0-9]+)*", text))


# -- stages -------------------------------------------------------------------------------------
def extract(ctx, parts, answers, report):
    listing = "\n\n".join(f'[{p["question_id"]}] ({p["type"]})\n{answers[p["question_id"]]["answer"][-6000:]}'
                          for p in parts)
    prompt = EXTRACT.replace("{problem}", problem_name(ctx)).replace("{parts}", "\n".join(map(part_line, parts))) \
        .replace("{answers}", listing).replace("{spec}", SHEET_SPEC)
    try:
        reply = ctx.call(prompt, ctx.problem_pages, json_mode=True, thinking="off", max_tokens=4000,
                         label="extract_sheets")
    except (CallError, BudgetExceeded) as exc:
        report["errors"].append(f"extract: {type(exc).__name__}")
        return {}
    value = last_object(reply.text, "sheets")
    if value is None:
        report["errors"].append("extract: no parseable sheets")
        return {}
    return by_id(value["sheets"], parts)


def verify(ctx, parts, answers, sheets, checks, report):
    lines = []
    for p in parts:
        qid = p["question_id"]
        final = str((sheets.get(qid) or {}).get("final") or "").strip()
        if not final or p["type"] == "multiple_choice":
            final = answers[qid]["answer"][-800:] if p["type"] != "multiple_choice" else answers[qid]["answer"]
        line = f'{part_line(p)}\n  final result: {final}'
        if MODE["tools"] and qid in checks:
            shown = "; ".join(f'{name} {r["status"]}' + (f' ({r["message"]})' if r["status"] == "fail" else "")
                              for name, r in checks[qid].items() if name != "parse")
            line += f"\n  automatic checks: {shown}"
        lines.append(line)
    prompt = VERIFY.replace("{problem}", problem_name(ctx)).replace("{finals}", "\n".join(lines)) \
        .replace("{tool_note}", TOOL_NOTE if MODE["tools"] else "")
    try:
        reply = ctx.call(prompt, ctx.problem_pages, max_tokens=6000, label="verify")
    except (CallError, BudgetExceeded) as exc:
        report["errors"].append(f"verify: {type(exc).__name__}")
        return {}
    value = last_object(reply.text, "checks") or last_object(reply.reasoning, "checks")
    if value is None:
        report["errors"].append("verify: no parseable checks")
        return {}
    verdicts = {}
    for qid, entry in by_id(value["checks"], parts).items():
        verdict = str(entry.get("verdict", "")).strip().lower()
        issue = str(entry.get("issue") or "").strip()
        evidence = str(entry.get("evidence", "")).strip().lower()
        # A doubt without a concrete issue and a named kind of evidence counts as "ok".
        if verdict not in VERDICTS or (verdict != "ok" and (not issue or evidence not in EVIDENCE)):
            verdict = "ok"
        verdicts[qid] = {"verdict": verdict, "issue": issue, "evidence": evidence}
    return verdicts


def gate(parts, verdicts, checks):
    """Flagged part -> feedback lines: a "wrong" verdict (with issue and evidence), or for free response a
    failed tool check. "suspect" does not flag (v2)."""
    flagged = {}
    for p in parts:
        qid, notes = p["question_id"], []
        v = verdicts.get(qid, {"verdict": "ok"})
        if p["type"] == "multiple_choice":
            if v["verdict"] == "wrong":
                notes.append(f'reviewer: {v["issue"]} (evidence: {v["evidence"]})')
        else:
            if v["verdict"] == "wrong":
                notes.append(f'reviewer: {v["issue"]} (evidence: {v["evidence"]})')
            if MODE["tools"]:
                notes += [f"automatic check failed: {m}" for m in failures(checks.get(qid, {}))]
        if notes:
            flagged[qid] = notes
    return flagged


def decide(ctx, parts, answers, flagged, report):
    items = []
    for p in parts:
        qid = p["question_id"]
        if qid in flagged:
            items.append(f'[{qid}] {p["type"]}, {p["max_points"]:g} points\nYour answer:\n'
                         f'{answers[qid]["answer"][-8000:]}\nFeedback:\n' + "\n".join(f"- {n}" for n in flagged[qid]))
    prompt = DECIDE.replace("{problem}", problem_name(ctx)).replace("{items}", "\n\n".join(items))
    try:
        reply = ctx.call(prompt, ctx.problem_pages, max_tokens=6000, label="decide")
    except (CallError, BudgetExceeded) as exc:
        report["errors"].append(f"decide: {type(exc).__name__}")
        return {}
    text = reply.text.strip()
    if not text:
        report["errors"].append("decide: empty reply")
        return {}
    chosen = [p for p in parts if p["question_id"] in flagged]
    prompt = SERIALIZE.replace("{problem}", problem_name(ctx)).replace("{parts}", "\n".join(map(part_line, chosen))) \
        .replace("{spec}", SHEET_SPEC).replace("{text}", text[-30000:])
    try:
        reply = ctx.call(prompt, ctx.problem_pages, json_mode=True, thinking="off", max_tokens=4000,
                         label="serialize_decisions")
    except (CallError, BudgetExceeded) as exc:
        report["errors"].append(f"serialize: {type(exc).__name__}")
        return {}
    value = last_object(reply.text, "decisions")
    if value is None:
        report["errors"].append("serialize: no parseable decisions")
        return {}
    return by_id(value["decisions"], chosen)


def guard(part, old_answer, decision, old_checks):
    """(new answer or None, reason). None keeps the old answer."""
    if not isinstance(decision, dict) or str(decision.get("decision", "")).strip().lower() != "revise":
        return None, "keep"
    answer = decision.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return None, "revert: empty revision"
    if not str(decision.get("error_quote") or "").strip():
        return None, "revert: no quoted error"
    if part["type"] == "multiple_choice":
        answer = normalize_label(answer)
        if not valid_label(answer):
            return None, "revert: invalid option labels"
    else:
        answer = answer.strip()
        if len(answer) < 0.5 * len(old_answer.strip()):
            return None, "revert: revision shorter than half of the original"
    if answer == old_answer:
        return None, "keep: identical"
    if MODE["tools"] and part["type"] != "multiple_choice":
        sheet = {k: decision[k] for k in SHEET_KEYS if k in decision}
        if sheet.get("expr"):
            new_checks = check_sheet(prepared(sheet))
            broken = regressions(old_checks or {}, new_checks)
            if broken:
                return None, f"revert: revision fails {', '.join(broken)}, which passed before"
    return answer, "revise"


# -- entry point --------------------------------------------------------------------------------
def revise_problem(ctx, prior):
    """prior: this problem's saved answers [{question_id, type, answer}]. Returns the answers (every prior
    part, revised or not) and a report that the runner stores next to the problem."""
    answers = {a["question_id"]: dict(a) for a in prior}
    parts = [p for p in ctx.parts if p["question_id"] in answers]
    report = {"mode": dict(MODE), "skipped": None, "errors": [], "parts": {}}
    result = {"answers": [answers[p["question_id"]] for p in parts], "verify": report}
    needed = 4 if MODE["verifier"] else 3
    if not parts:
        report["skipped"] = "no saved answers"
        return result
    if calls_left(ctx) < needed:
        report["skipped"] = f"call budget: {calls_left(ctx)} left, {needed} needed"
        return result

    sheets = extract(ctx, parts, answers, report)
    checks = {}
    if MODE["tools"]:
        checks = {p["question_id"]: check_sheet(prepared(sheets[p["question_id"]])) for p in parts
                  if p["type"] != "multiple_choice" and p["question_id"] in sheets}
    verdicts = verify(ctx, parts, answers, sheets, checks, report) if MODE["verifier"] else {}
    flagged = gate(parts, verdicts, checks)
    decisions = decide(ctx, parts, answers, flagged, report) if flagged else {}

    for p in parts:
        qid = p["question_id"]
        entry = {"sheet": sheets.get(qid), "checks": checks.get(qid), "verdict": verdicts.get(qid),
                 "flagged": qid in flagged, "feedback": flagged.get(qid, []), "decision": decisions.get(qid),
                 "outcome": "unflagged"}
        if qid in flagged:
            if qid not in decisions:
                entry["outcome"] = "keep: no decision"
            else:
                new, entry["outcome"] = guard(p, answers[qid]["answer"], decisions[qid], checks.get(qid))
                if new is not None:
                    answers[qid] = {**answers[qid], "answer": new}
        report["parts"][qid] = entry
    result["answers"] = [answers[p["question_id"]] for p in parts]
    return result
