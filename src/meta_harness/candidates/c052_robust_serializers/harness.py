"""c027_grounded_serializers with a tolerant serializer parser, a draft-text fallback, and no token cap on
the thinking draft.

Prompts, batching, call order and settings are c027's. Changes:
- The serializer reply is read in any shape the model writes: the "answers" array, or its own keys
  (solution / subparts / part_a / problem_1 / ...), with IDs matched by normalized suffix. A batch of
  one part takes any answer text it finds. Truncated or malformed JSON is read field by field.
- A listed part the serializer reply still lacks is taken from the draft's [question_id] section
  (the answer text, not the reasoning). Multiple-choice labels are pulled from prose when explicit.
- The thinking draft has no max_tokens override (the setting default applies); the thinking-off retry
  and the serializer get 12000 tokens so long derivations are not cut mid-JSON.
"""
import json
import re
from meta_harness.api import BudgetExceeded, CallError, parse_json

META = {
    "name": "c052_robust_serializers",
    "parent": "c027_grounded_serializers",
    "rationale": "On held-out pages a target ignored the serializer schema in about half of its replies (solution/subparts/part_a objects, truncated JSON), and the strict parser dropped those parts although the drafts solved them; read any reply shape, match identifiers tolerantly, fall back to the draft's own section, and lift the draft token cap that cut 15 % of thinking drafts.",
    "helpers": [],
    "settings": {"default": {"temperature": 0.2}},
}

DRAFT = r"""Answer only the following subparts of Problem {problem} from the attached exam page images:
{parts}

Locate the shared problem setup and each exact subpart. Read defining equations, figures and printed
option labels carefully; do not solve other subparts or neighboring problems. The identifiers are
answer metadata: if they are not printed literally, map them to separate printed statements in order.
Work in the exam's language. Earlier answers, if supplied, are context rather than text to repeat.
{earlier}

Write a concise plain-text solution with a separate [question_id] heading for every requested part.
For free response, identify the requested quantity and show important equations, intermediate steps,
final expressions and units. For multiple choice, check each option and end with its exact printed
lowercase label(s), comma-separated if several selections are explicitly requested, never option
contents or numerical positions. Describe requested sketches in words. Commit to an answer for each
listed part instead of repeatedly restarting. Do not output JSON or copy the whole question.
"""
FORMAT = r"""Convert this small draft batch for Problem {problem} into the required answer object.
The attached exam pages are authoritative. First verify that the draft solved the listed subpart under
this exact problem heading, not a statement with the same identifier elsewhere. Check its givens and
requested quantity against that statement. Discard clearly foreign-problem material, but preserve the
draft's valid derivation and final result instead of restarting or inventing a different solution.
For multiple choice, use the pages to translate any selected option contents into the exact printed
lowercase label(s); option prose and numerical positions are not labels.
Do not omit a listed part and do not add any other part.

Required entries, in this order:
{parts}

Return one valid JSON object with an "answers" array. Every entry has exactly "question_id",
"type", and "answer". Multiple-choice answers contain only exact printed lowercase labels,
comma-separated without spaces if several are requested. Free-response answers contain the coherent
derivation and final result from the draft in the exam's language. Use properly escaped LaTeX in JSON
strings and describe sketches in words. No Markdown or commentary.

Draft batch:
{draft}
"""

SERIALIZER_TOKENS = 12000
RETRY_TOKENS = 12000

ID_KEYS = ("question_id", "questionid", "qid", "id", "subpart_id", "subpart_letter", "subpart",
           "sub_part", "subproblem_id", "subproblem_letter", "subproblem", "sub_problem_id",
           "sub_problem_letter", "sub_problem", "part_id", "part_letter", "part", "letter", "label",
           "number", "item")
FINAL_KEYS = ("answer", "final_answer", "final", "result", "final_result", "answer_text", "selected",
              "selection", "choice", "choices", "option", "options_selected", "label", "labels")
WORK_KEYS = ("solution", "derivation", "working", "explanation", "solution_steps", "steps", "text",
             "content", "response", "reasoning", "justification")
CONTEXT_WORDS = r"(?:problem|aufgabe|exercise|question|frage|task|teilaufgabe|subproblem|sub_problem|subpart|" \
                r"sub_part|part|teil|item|nr|no|number)"
MC_PATTERN = re.compile(r"[a-z0-9]+(?:,[a-z0-9]+)*")
WORD_LABELS = {"true", "false", "wahr", "falsch", "richtig", "yes", "no", "ja", "nein"}


def part_text(parts):
    return "\n".join(f'- "{p["question_id"]}": {p["type"]}, {p["max_points"]:g} points'
                     for p in parts)


def normalize_label(text):
    return re.sub(r"\s*,\s*", ",", text.strip().lower())


# ---------------------------------------------------------------- reading any reply shape

def json_values(text):
    """Every JSON value that can be read from the text: the whole text, fenced blocks, then each
    balanced object found by scanning; the lenient parse repairs single LaTeX backslashes."""
    text = (text or "").strip()
    values, seen = [], set()

    def add(chunk):
        chunk = chunk.strip()
        if not chunk or chunk in seen:
            return
        seen.add(chunk)
        try:
            values.append(parse_json(chunk))
        except (ValueError, TypeError):
            pass

    add(text)
    for fenced in re.findall(r"```(?:json)?\s*\n(.*?)```", text, re.S):
        add(fenced)
    if not values:
        decoder = json.JSONDecoder()
        position = text.find("{")
        while position != -1 and len(values) < 8:
            try:
                value, end = decoder.raw_decode(text, position)
                values.append(value)
                position = text.find("{", end)
                continue
            except ValueError:
                pass
            end = matching_brace(text, position)
            if end:
                add(text[position:end])
            position = text.find("{", end or position + 1)
    return values


def matching_brace(text, start):
    depth, in_string, escaped = 0, False, False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index + 1
    return 0


def as_text(value):
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, list) and value and all(isinstance(v, (str, int, float)) for v in value):
        return "\n".join(str(v).strip() for v in value if str(v).strip())
    return ""


def collect(value, hint=None, found=None, depth=0):
    """Walk a parsed reply and gather (identifier hint, work text, final text) records."""
    if found is None:
        found = []
    if depth > 8:
        return found
    if isinstance(value, list):
        if as_text(value) and not any(isinstance(v, (dict, list)) for v in value):
            found.append((hint, as_text(value), ""))
            return found
        for item in value:
            collect(item, hint, found, depth + 1)
        return found
    if isinstance(value, str):
        if value.strip():
            found.append((hint, value.strip(), ""))
        return found
    if not isinstance(value, dict):
        return found
    lowered = {str(k).strip().lower(): v for k, v in value.items()}
    own = hint
    for key in ID_KEYS:
        if key in lowered and as_text(lowered[key]) and not isinstance(lowered[key], (dict, list)):
            own = as_text(lowered[key])
            break
    work = "\n\n".join(as_text(lowered[k]) for k in WORK_KEYS if as_text(lowered.get(k)))
    finals = []
    for key in FINAL_KEYS:
        item = lowered.get(key)
        if isinstance(item, list) and all(isinstance(v, (str, int, float)) for v in item):
            item = ",".join(str(v).strip() for v in item)  # ["a", "c"] -> "a,c"
        if isinstance(item, dict) or not as_text(item) or key == "label" and as_text(item) == own:
            continue
        finals.append(as_text(item))
    final = "\n".join(finals)
    if work or final:
        found.append((own, work, final))
    for key, child in value.items():
        name = str(key).strip().lower()
        if name in ID_KEYS:
            continue
        if isinstance(child, (dict, list)):
            child_hint = own if name in WORK_KEYS or name in FINAL_KEYS or re.fullmatch(
                r"(?:answers?|solutions?|results?|subparts?|sub_parts?|subproblems?|sub_problems?|parts?|"
                r"items?|answer_object|response|output|data)", name) else key
            collect(child, child_hint, found, depth + 1)
        elif name not in WORK_KEYS and name not in FINAL_KEYS and as_text(child) and len(name) <= 24 \
                and not re.fullmatch(r"(?:problem|exercise|aufgabe)_?(?:id|number|title|name)?|status|type|"
                                     r"title|language|notes?|comment|points|max_points", name):
            # {"part_a": "...", "6.1": "..."}: the key itself names the part
            found.append((key, as_text(child), ""))
    return found


def field_records(text):
    """Field-by-field reading of JSON that does not parse (cut off or malformed)."""
    records = []
    string = r'"((?:[^"\\]|\\.)*)"'
    for match in re.finditer(r'"question_id"\s*:\s*' + string + r'(.*?)(?="question_id"|\Z)', text or "", re.S):
        qid, rest = match.group(1), match.group(2)
        answer = re.search(r'"answer"\s*:\s*' + string, rest, re.S)
        if answer:
            try:
                value = json.loads('"' + answer.group(1) + '"')
            except ValueError:
                value = answer.group(1).replace("\\n", "\n").replace('\\"', '"')
            records.append((qid, "", value))
    return records


def key_forms(text):
    text = str(text).strip().lower()
    text = re.sub(r"[\[\]()\"'`:]", "", text)
    stripped = re.sub(CONTEXT_WORDS + r"[\s_\-]*", "", text)
    forms = {re.sub(r"[\s_\-]", "", t) for t in (text, stripped)}
    forms |= {f.replace(".", "") for f in forms}
    return {f for f in forms if f}


def match_part(hint, parts):
    """The listed part an identifier names: exact normalized match, else a unique suffix match."""
    if hint is None:
        return None
    hint_forms = key_forms(hint)
    exact = [p for p in parts if key_forms(p["question_id"]) & hint_forms]
    if len(exact) == 1:
        return exact[0]
    suffix = [p for p in parts if any(q.endswith(h) or h.endswith(q)
                                      for q in key_forms(p["question_id"]) for h in hint_forms
                                      if min(len(q), len(h)) >= 1)]
    return suffix[0] if len(suffix) == 1 else None


# ---------------------------------------------------------------- answers per type

def mc_labels(text):
    """Exact printed labels from a multiple-choice answer, or None if none are stated explicitly."""
    text = (text or "").strip()
    if not text:
        return None
    exact = normalize_label(text)  # c027's rule first: anything it accepted is kept unchanged
    if MC_PATTERN.fullmatch(exact):
        return exact
    plain = normalize_label(re.sub(r"[()\[\]{}.*$\\]|\\text", "", text))
    plain = re.sub(r"\s*(?:,|;|/|\band\b|\bund\b|&)\s*", ",", plain).strip(",")
    plain = re.sub(r"^(?:option|options|answer|antwort|auswahl|choice|labels?)\s*:?\s*", "", plain)
    if MC_PATTERN.fullmatch(plain) and all(len(t) <= 3 or t in WORD_LABELS for t in plain.split(",")):
        return plain
    label = r"(?:[a-z0-9]{1,3}|true|false|wahr|falsch|richtig)"
    markers = re.findall(r"(?:final answer|answer|antwort|lösung|loesung|correct|selected|auswahl|labels?|options?)"
                         r"\s*(?:is|are|ist|sind|lautet|:|=)?\s*:?\s*\**\(?\s*"
                         r"(" + label + r"(?:\s*\)?\s*(?:,|and|und|&)\s*\(?\s*" + label + r")*)"
                         r"\s*\)?\**\s*(?:$|[.\n])", text.lower(), re.M)
    if markers:
        labels = normalize_label(re.sub(r"\s*(?:\)|\(|\band\b|\bund\b|&)\s*", ",", markers[-1])).strip(",")
        labels = re.sub(r",+", ",", labels)
        if MC_PATTERN.fullmatch(labels):
            return labels
    last = text.strip().splitlines()[-1].strip().lower()
    last = re.sub(r"[*_`]", "", last).strip()
    bare = re.fullmatch(r"\(?([a-z0-9]{1,3})\)?\.?", last)
    return bare.group(1) if bare else None


def free_text(work, final):
    work, final = (work or "").strip(), (final or "").strip()
    if work and final and final not in work:
        return work + "\n\n" + final
    return work or final


def entry(part, work, final):
    if part["type"] == "multiple_choice":
        labels = mc_labels(final) or mc_labels(work)
        return {"question_id": part["question_id"], "type": part["type"], "answer": labels} if labels else None
    answer = free_text(work, final)
    return {"question_id": part["question_id"], "type": part["type"], "answer": answer} if answer else None


def assign(records, parts, kept):
    """Fill kept[qid] from (hint, work, final) records: matched IDs first, then unmatched in order."""
    unmatched = []
    for hint, work, final in records:
        part = match_part(hint, parts)
        if part is None:
            unmatched.append((work, final))
        elif part["question_id"] not in kept:
            made = entry(part, work, final)
            if made:
                kept[part["question_id"]] = made
    open_parts = [p for p in parts if p["question_id"] not in kept]
    if len(parts) == 1 and open_parts and unmatched:
        work = "\n\n".join(w for w, _ in unmatched if w)
        final = "\n".join(f for _, f in unmatched if f)
        made = entry(parts[0], work, final)
        if made:
            kept[parts[0]["question_id"]] = made
    elif open_parts and len(unmatched) == len(open_parts):
        for part, (work, final) in zip(open_parts, unmatched):
            made = entry(part, work, final)
            if made:
                kept[part["question_id"]] = made


def partial(ctx, text, parts, kept=None):
    kept = {} if kept is None else kept
    records = []
    for value in json_values(text):
        records += collect(value)
    if not records:
        records = field_records(text)
    assign(records, parts, kept)
    return kept


def draft_sections(text, parts):
    """The draft's own [question_id] sections, matched to the listed parts."""
    heading = re.compile(r"^[ \t>#*_]*\[([^\]\n]{1,40})\][ \t*_:]*", re.M)
    marks = list(heading.finditer(text or ""))
    records = []
    for index, mark in enumerate(marks):
        end = marks[index + 1].start() if index + 1 < len(marks) else len(text)
        body = text[mark.end():end].strip()
        if body:
            records.append((mark.group(1), body, ""))
    if not records and (text or "").strip():
        records.append((None, text.strip(), ""))
    return records


def ordered(entries, ctx):
    by_id = {entry["question_id"]: entry for entry in entries}
    return [by_id[p["question_id"]] for p in ctx.parts if p["question_id"] in by_id]


# ---------------------------------------------------------------- calls (as c027)

def solve_batch(ctx, batch, batch_index, answers):
    """Returns (text for the serializer, the draft's answer text alone)."""
    title = f" ({ctx.problem['title']})" if ctx.problem.get("title") else ""
    earlier = ""
    if answers:
        earlier = "Earlier answers for this same problem:\n" + json.dumps(
            ordered(answers, ctx), ensure_ascii=False)[-30000:]
    prompt = DRAFT.replace("{problem}", ctx.problem_id + title).replace(
        "{parts}", part_text(batch)).replace("{earlier}", earlier)
    try:
        reply = ctx.call(prompt, ctx.problem_pages, label=f"draft_batch_{batch_index}")
    except CallError:
        if len(ctx.call_records()) >= 23:
            return "", ""
        try:
            reply = ctx.call(prompt, ctx.problem_pages, thinking="off", max_tokens=RETRY_TOKENS,
                             label=f"draft_batch_{batch_index}_retry")
        except CallError:
            return "", ""
    if reply.complete and reply.text.strip():
        return reply.text, reply.text
    return (reply.text + "\n\nUnfinished working notes:\n" + reply.reasoning).strip(), reply.text


def answer_problem(ctx):
    parts = ctx.parts
    # Normally one part and two calls per batch; enlarge only if needed to stay under the cap.
    size = max(1, (len(parts) + 10) // 11)
    batches = [parts[start:start + size] for start in range(0, len(parts), size)]
    answers = []
    title = f" ({ctx.problem['title']})" if ctx.problem.get("title") else ""
    for index, batch in enumerate(batches, 1):
        if len(ctx.call_records()) >= 23:
            break
        try:
            draft, draft_answer = solve_batch(ctx, batch, index, answers)
        except BudgetExceeded:
            break
        if not draft:
            continue
        kept = {}
        if len(ctx.call_records()) < 24:
            prompt = FORMAT.replace("{problem}", ctx.problem_id + title).replace(
                "{parts}", part_text(batch)).replace("{draft}", draft[-40000:])
            try:
                reply = ctx.call(prompt, ctx.problem_pages, json_mode=True, thinking="off",
                                 max_tokens=SERIALIZER_TOKENS, label=f"serialize_batch_{index}")
                partial(ctx, reply.text, batch, kept)
            except (CallError, ValueError, BudgetExceeded):
                pass
        if len(kept) < len(batch) and draft_answer.strip():
            assign(draft_sections(draft_answer, batch), batch, kept)
        answers.extend(kept.values())
        answers = ordered(answers, ctx)
    return {"answers": ordered(answers, ctx)}
