"""Grade one candidate answer JSON against one judge's rubric JSON.

Mirrors external/command_line_scoring: prompt template plus a generated manifest, the rubric
as Document 1 and the candidate answer JSON as Document 2, and the toolkit's result format
with an exam-level review flag. Requests cover one problem each (default; the documents are
trimmed to that problem and the earlier items it depends on) or the whole exam. All items,
multiple choice included, are graded by the judge. Each judge uses the rubric it derived itself.
"""
from __future__ import annotations

from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

from baseline_multimodal_harness.mc_policy import is_multi_select
from baseline_multimodal_harness.models import JUDGE_STUDY_MODELS, MODEL_KINDS, RUBRIC_MODELS, STUDY_JUDGE_SETTINGS, Settings
from baseline_multimodal_harness.scoring_rules import is_all_or_nothing
from baseline_multimodal_harness.text_llm import stream_json

JUDGES = RUBRIC_MODELS  # DeepSeek V4.1 Flash, GLM 5.3, Kimi K3.1 Pro (gpt-oss-120b until 2026-11-22)
PROMPT_TEMPLATE = (Path(__file__).with_name("prompt.template.txt")).read_text(encoding="utf-8").strip()
GRADE_FIELDS = ("rubric_item", "rubric_name", "max_points", "awarded_points", "explanation")
RESULT_FIELDS = ("grades", "human_review_recommended", "human_review_reason")
RESULT_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": list(RESULT_FIELDS),
    "properties": {
        "grades": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": list(GRADE_FIELDS),
            "properties": {"rubric_item": {"type": "string"}, "rubric_name": {"type": "string"},
                           "max_points": {"type": "number"}, "awarded_points": {"type": "number"},
                           "explanation": {"type": "string"}}}},
        "human_review_recommended": {"type": "boolean"},
        "human_review_reason": {"type": "string"}},
}
USER_TEXT = ("Document 1 is the official solution JSON (the rubric). Document 2 is one complete "
             "candidate answer JSON. Read every entry and grade exactly the manifest items. "
             "Return only the required JSON.")
MULTI_SELECT_NOTE = ("Several options are correct, written as comma-separated labels. Full points only "
                     "when the final selected set equals the official set; option order is irrelevant.")


# Standard judges (decided 2026-11-07): GLM 5.3 at low (high/max exceed the ~900 s endpoint limit on a
# whole exam), DeepSeek at max (490 s on f93frali; grades within 0.5 points of effort 50 per item).
# gpt-oss-120b (third judge, 2026-11-15): high, temperature 0 as in its dataset structuring runs.
JUDGE_EFFORT = {"glm": "low", "deepseek": "max", "gpt_oss": "high"}


def judge_settings(model: str, *, glm_reasoning_effort: str = JUDGE_EFFORT["glm"],
                   deepseek_reasoning_effort: str = JUDGE_EFFORT["deepseek"],
                   gpt_oss_reasoning_effort: str = JUDGE_EFFORT["gpt_oss"],
                   max_tokens: int = 65536, timeout: float = 180, max_seconds: float = 880) -> Settings:
    """GLM 5.3 and gpt-oss-120b: temperature 0. DeepSeek: temperature 1.0 / top_p 0.95 (temperature 0 looped).
    Judge-study judges (models.STUDY_JUDGE_SETTINGS): temperature 0 with their recorded thinking settings."""
    if model in STUDY_JUDGE_SETTINGS:
        return Settings(max_tokens=max_tokens, timeout=timeout, max_seconds=max_seconds,
                        **{"temperature": 0.0, **STUDY_JUDGE_SETTINGS[model]})
    if model not in JUDGE_STUDY_MODELS:  # benchmark judges and the judge-study judges (gpt-oss included)
        raise ValueError(f"Not a reviewed judge: {model}")
    if MODEL_KINDS[model] == "deepseek_effort":
        sampling = dict(reasoning_effort=deepseek_reasoning_effort, temperature=1.0, top_p=0.95)
    elif MODEL_KINDS[model] == "openai_effort":
        sampling = dict(reasoning_effort=gpt_oss_reasoning_effort, temperature=0.0)
    else:
        sampling = dict(reasoning_effort=glm_reasoning_effort, temperature=0.0)
    return Settings(max_tokens=max_tokens, timeout=timeout, max_seconds=max_seconds, **sampling)


def number(value) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Invalid points: {value!r}")
    result = Decimal(str(value))
    if not result.is_finite() or result < 0:
        raise ValueError(f"Invalid points: {value!r}")
    return result


# Exam totals are compared with a tolerance: the official maximum is a Decimal sum of float item
# maxima, a judge's total is a float. 2026-11-25: EinfhrungindieFestkrperphysik/gdcrhffv (18 items of
# 1/6 point) sums to 14.99999999999999988 against the judges' 15.0, which failed the exam for every model.
POINTS_TOLERANCE = Decimal("1e-9")


def same_points(a: Decimal, b: Decimal) -> bool:
    return abs(a - b) <= POINTS_TOLERANCE


def numeric(value: Decimal) -> int | float:
    return int(value) if value == value.to_integral_value() else float(value)


def manifest_items(solutions: list[dict]) -> list[dict]:
    """One manifest item per official question, in official order."""
    items = []
    for s in solutions:
        maximum = number(s["max_points"])
        kind = "Multiple choice" if s["type"] == "multiple_choice" else "Free response"
        match = re.match(r"\d+", s["question_id"])
        notes = s.get("grading_notes", "")
        if is_multi_select(s):
            notes = f"{MULTI_SELECT_NOTE} {notes}".strip()
        item = {"rubric_item": s["question_id"], "rubric_name": f"{kind} {s['question_id']}",
                "max_points": numeric(maximum), "part_id": s["question_id"],
                "problem_id": s.get("problem_id") or (match.group() if match else s["question_id"]),
                "question_type": s["type"], "partial_credit_source": s.get("partial_credit_source", "official"),
                "notes": notes, "dependencies": s.get("dependencies", [])}
        if s["type"] == "multiple_choice" or is_all_or_nothing(s):
            item.update(score_mode="allowed", allowed_points=sorted({0, numeric(maximum)}))
        else:
            item["score_mode"] = "continuous"
        items.append(item)
    return items


def problem_groups(solutions: list[dict]) -> list[tuple[str, list[str]]]:
    """Manifest items grouped by problem_id, in exam order."""
    groups: dict[str, list[str]] = {}
    for item in manifest_items(solutions):
        groups.setdefault(item["problem_id"], []).append(item["rubric_item"])
    return list(groups.items())


def scoped_rubric(rubric: dict, only: list[str]) -> dict:
    """The graded items plus the earlier items they depend on (transitively), in exam order."""
    entries = {a["question_id"]: a for a in rubric["answers"]}
    wanted, stack = set(only), list(only)
    while stack:
        for dependency in entries[stack.pop()].get("dependencies", []):
            if dependency in entries and dependency not in wanted:
                wanted.add(dependency)
                stack.append(dependency)
    return {**rubric, "answers": [a for a in rubric["answers"] if a["question_id"] in wanted]}


def scoped_candidate(candidate: dict, rubric_ids: list[str], only: list[str]) -> dict:
    """Candidate entries whose IDs match the scoped rubric (ignoring case and punctuation). If any
    graded item has no matching ID, the complete candidate document is kept so the judge can match
    answers by content."""
    def key(qid: str) -> str:
        return re.sub(r"[^0-9a-z]", "", qid.lower())
    wanted = {key(q) for q in rubric_ids}
    kept = [a for a in candidate["answers"] if key(a["question_id"]) in wanted]
    if {key(q) for q in only} <= {key(a["question_id"]) for a in kept}:
        return {**candidate, "answers": kept}
    return candidate


def build_prompt(exam_id: str, rubric: dict, rubric_bytes: bytes, only: list[str] | None = None) -> str:
    items = manifest_items(rubric["answers"])
    if only is not None:
        items = [i for i in items if i["rubric_item"] in only]
    notes = [n for n in (rubric.get("exam_grading_rules", "").strip(),) if n]
    contract = {"exam_id": exam_id, "expected_item_count": len(items),
                "expected_total_max_points": numeric(sum((number(i["max_points"]) for i in items), Decimal(0))),
                "rubric_sha256": hashlib.sha256(rubric_bytes).hexdigest(),
                "exam_notes": "\n".join(notes), "items": items}
    if only is not None:
        contract["scope"] = ("This request grades only the manifest items listed here (one problem); the other "
                             "problems are graded in separate requests. Document 1 holds this problem's rubric "
                             "entries and the earlier entries they depend on; Document 2 holds the candidate's "
                             "matching answers, or the complete candidate document when its question IDs could "
                             "not be matched. Use both documents as context, e.g. for dependencies, but return "
                             "grades only for the manifest items.")
    return (f"EXAM_ID: {exam_id}\n" + PROMPT_TEMPLATE +
            "\n\nEXAM-SPECIFIC MANIFEST AND POLICIES\n" + json.dumps(contract, ensure_ascii=False, indent=2) + "\n")


def build_request(exam_id: str, rubric_bytes: bytes, answer_bytes: bytes, model: str, settings: Settings,
                  only: list[str] | None = None) -> dict:
    rubric = json.loads(rubric_bytes)
    if any(not isinstance(s.get("question"), str) or not s["question"].strip() for s in rubric["answers"]):
        raise ValueError("Missing question text: regenerate/review the solution JSON before evaluation")
    candidate = json.loads(answer_bytes)
    document = rubric
    if only is not None:
        document = scoped_rubric(rubric, only)
        candidate = scoped_candidate(candidate, [a["question_id"] for a in document["answers"]], only)
    return dict(
        model=model, **settings.request_options(model),
        response_format={"type": "json_object"}, stream=True, stream_options={"include_usage": True},
        messages=[{"role": "system", "content": build_prompt(exam_id, rubric, rubric_bytes, only)},
                  {"role": "user", "content": f"{USER_TEXT}\n\nDOCUMENT 1: OFFICIAL SOLUTION JSON (RUBRIC)\n"
                                              f"{json.dumps(document, ensure_ascii=False, indent=1)}"
                                              f"\n\nDOCUMENT 2: CANDIDATE ANSWER JSON\n"
                                              f"{json.dumps(candidate, ensure_ascii=False, indent=1)}"}],
    )


def validate_result(data, solutions: list[dict]) -> dict:
    """Same contract as external exam_common.validate_result, for our generated manifest."""
    items = manifest_items(solutions)
    if not isinstance(data, dict) or set(data) != set(RESULT_FIELDS):
        raise ValueError("Expected exactly grades, human_review_recommended, human_review_reason")
    grades = data["grades"]
    if not isinstance(grades, list) or len(grades) != len(items):
        raise ValueError(f"Expected exactly {len(items)} grades; missing scores are NOT zero")
    for index, (grade, item) in enumerate(zip(grades, items), 1):
        if not isinstance(grade, dict) or set(grade) != set(GRADE_FIELDS):
            raise ValueError(f"Grade {index}: wrong fields")
        if grade["rubric_item"] != item["rubric_item"]:
            raise ValueError(f"Grade {index}: expected {item['rubric_item']}, got {grade['rubric_item']!r}")
        maximum = number(item["max_points"])
        # Names compare ignoring case and spacing: GLM 5.3 (low) rewrote "Multiple choice 1.MC1" as
        # "Multiple Choice 1.MC1" on every correction (MathematischeMethodenderPhysikI/pr2mjqw0,
        # 2026-11-08), failing the exam; the item ID (checked above) and maximum stay exact.
        if " ".join(str(grade["rubric_name"]).split()).casefold() != " ".join(item["rubric_name"].split()).casefold() \
                or number(grade["max_points"]) != maximum:
            raise ValueError(f"{item['rubric_item']}: name or maximum differs from manifest")
        awarded = number(grade["awarded_points"])
        if awarded > maximum:
            raise ValueError(f"{item['rubric_item']}: score {awarded} outside 0..{maximum}")
        if item["score_mode"] == "allowed" and awarded not in {Decimal(str(p)) for p in item["allowed_points"]}:
            raise ValueError(f"{item['rubric_item']}: score {awarded} not in {item['allowed_points']}")
        if not isinstance(grade["explanation"], str) or not grade["explanation"].strip():
            raise ValueError(f"{item['rubric_item']}: empty explanation")
    review, reason = data["human_review_recommended"], data["human_review_reason"]
    if type(review) is not bool or not isinstance(reason, str) or review != bool(reason.strip()):
        raise ValueError("Human-review flag and reason disagree")
    return data


def reference_review_items(solutions: list[dict]) -> list[tuple[str, str]]:
    """Official free-response allocations that still need a person (derived ones are listed separately)."""
    flagged = []
    for s in solutions:
        if s["type"] != "free_response" or s.get("partial_credit_source") == "derived":
            continue
        steps = s["partial_credit"]
        consistent = bool(steps) and all(step["points"] is not None for step in steps)
        if consistent:
            consistent = sum((number(step["points"]) for step in steps), Decimal(0)) == number(s["max_points"])
        note = s.get("grading_notes", "").strip()
        if (not consistent and not is_all_or_nothing(s)) or note:
            flagged.append((s["question_id"], note or "Official partial-credit breakdown is absent or inconsistent."))
    return flagged


def apply_reference_review_flags(result: dict, solutions: list[dict]) -> list[str]:
    """Add mandatory reference flags to the exam-level reason; never alter marks."""
    flagged = reference_review_items(solutions)
    if flagged:
        harness = "Harness flag: " + "; ".join(f"{qid}: {note}" for qid, note in flagged)
        reason = result["human_review_reason"].strip()
        result.update(human_review_recommended=True,
                      human_review_reason=f"{reason}\n{harness}" if reason else harness)
    return [qid for qid, _ in flagged]


def check_grades(value: dict, solutions: list[dict]) -> dict:
    validate_result(value, solutions)
    apply_reference_review_flags(value, solutions)
    return validate_result(value, solutions)


def evaluate(request: dict, out: Path, solutions: list[dict], timeout: float, max_seconds: float) -> dict:
    return stream_json(request, out, lambda value: check_grades(value, solutions),
                       timeout=timeout, max_seconds=max_seconds)
