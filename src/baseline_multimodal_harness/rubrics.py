"""Per-model rubrics: the official transcription plus derived partial credit where none is printed.

Layout: data/prepared_solutions/<course>/<stem>/rubrics/<model_slug>/answers.json (+ provenance.json).
Derived: free-response items worth more than one point without a breakdown, official steps whose
points are unreadable (points only), and official steps whose points do not sum to the maximum (a
complete breakdown based on them; the original steps are kept in official_partial_credit).
Everything else is copied unchanged; one-point items without a breakdown stay 0 or 1.
"""
from __future__ import annotations

from copy import deepcopy
from decimal import Decimal
import json
from pathlib import Path

from jsonschema import Draft202012Validator

from baseline_multimodal_harness.output_paths import model_slug
from baseline_multimodal_harness.parse_solution_from_png import SOLUTION_SCHEMA, validate_solutions

RUBRIC_SCHEMA = deepcopy(SOLUTION_SCHEMA)
_entry = RUBRIC_SCHEMA["properties"]["answers"]["items"]
_entry["required"] = [*_entry["required"], "partial_credit_source"]
_entry["properties"].update({"partial_credit_source": {"enum": ["official", "derived"]},
                             "derivation_note": {"type": "string"},
                             "official_partial_credit": deepcopy(_entry["properties"]["partial_credit"])})
RUBRIC_FIELDS = ("partial_credit", "partial_credit_source", "derivation_note", "official_partial_credit")
UNITS = tuple(Decimal(u) for u in ("1", "0.5", "0.25", "0.2", "0.1", "0.05", "0.01"))
FALLBACK_FRACTION = Decimal("0.25")

DERIVE_PROMPT = r"""You complete the marking scheme of an ETH physics exam. The official solution
has been transcribed to JSON; some free-response sub-questions lack an official
partial-credit breakdown, or list official steps whose points were unreadable.
For exactly the target sub-questions listed in the request, write the
partial-credit steps an examiner would use, so that independent graders award
partial marks consistently.

SOURCES AND STYLE
Base every step on the official worked solution ("answer") and the question text
of that entry: its setup, intermediate results, and final result. Do not solve
the problem differently, add requirements the question does not ask for, or
correct the official solution. Follow how this exam's official breakdowns are
written (examples are supplied): similar granularity, wording and weighting.
Write descriptions in the language of the exam, naming the formula, relation or
result that earns the credit, so a grader can check it against an answer.
Respect explicit rules in the entry's grading_notes and the exam_grading_rules.
Equivalent alternative methods are one step, not cumulative extra credit.

POINTS
Each target lists max_points and point_increment. Every step's points must be a
positive multiple of point_increment, and the steps must sum exactly to
max_points. Weight the final result and the key physical idea appropriately; do
not give most of the credit to trivial restatements.
For targets of kind "unscored_steps", keep the listed official step
descriptions exactly, in the same order and number, and only assign points.
For targets of kind "inconsistent_steps", the official steps (listed with their
points) do not sum to max_points. Write a complete breakdown that sums to
max_points, based on those official steps: keep their content and relative
weighting where possible, and cover any part of the official solution they
omit. Explain in derivation_note what you changed and why.

OUTPUT
Return ONLY one JSON object:
{"items": [{"question_id": "COPY_TARGET_ID",
            "partial_credit": [{"description": "...", "points": 1}],
            "derivation_note": "One sentence: what the steps are based on."}]}
Include each target exactly once, in the given order, and nothing else. Express
mathematics as LaTeX with backslashes properly escaped for JSON. No Markdown.
"""


def rubric_dir(transcription: Path, model: str) -> Path:
    return transcription.parent / "rubrics" / model_slug(model)


def rubric_path(transcription: Path, model: str) -> Path:
    return rubric_dir(transcription, model) / "answers.json"


def derivation_kind(entry: dict) -> str | None:
    if entry["type"] != "free_response":
        return None
    steps = entry["partial_credit"]
    if steps and any(s["points"] is None for s in steps):
        return "unscored_steps"
    if steps and sum((Decimal(str(s["points"])) for s in steps), Decimal(0)) != Decimal(str(entry["max_points"])):
        return "inconsistent_steps"
    if not steps and entry["max_points"] is not None and Decimal(str(entry["max_points"])) > 1:
        return "missing"
    return None


def official_examples(answers: list[dict]) -> list[dict]:
    """Official breakdowns of this exam whose step points sum to the maximum."""
    examples = []
    for a in answers:
        steps = a["partial_credit"]
        if a["type"] != "free_response" or not steps or any(s["points"] is None for s in steps):
            continue
        if sum((Decimal(str(s["points"])) for s in steps), Decimal(0)) == Decimal(str(a["max_points"])):
            examples.append({"question_id": a["question_id"], "max_points": a["max_points"], "partial_credit": steps})
    return examples


def point_increment(answers: list[dict], entry: dict) -> tuple[Decimal, str]:
    """Finest unit used by this exam's official steps; else 25% of the item's maximum."""
    maximum = Decimal(str(entry["max_points"]))
    points = [Decimal(str(s["points"])) for e in official_examples(answers) for s in e["partial_credit"]]
    if points:
        for unit in UNITS:
            if all(p % unit == 0 for p in points) and maximum % unit == 0:
                return unit, "official steps in this exam"
    return maximum * FALLBACK_FRACTION, "25% of the item maximum (no usable official steps in this exam)"


def targets(transcription: dict) -> list[dict]:
    answers = transcription["answers"]
    result = []
    for a in answers:
        kind = derivation_kind(a)
        if kind:
            unit, basis = point_increment(answers, a)
            target = {"question_id": a["question_id"], "kind": kind, "max_points": a["max_points"],
                      "point_increment": float(unit), "increment_basis": basis}
            if kind == "unscored_steps":
                target["official_step_descriptions"] = [s["description"] for s in a["partial_credit"]]
            elif kind == "inconsistent_steps":
                target["official_steps"] = a["partial_credit"]
            result.append(target)
    return result


def build_request(transcription: dict, model: str, options: dict) -> dict:
    payload = {"targets": targets(transcription),
               "exam_grading_rules": transcription.get("exam_grading_rules", ""),
               "official_breakdown_examples": official_examples(transcription["answers"]),
               "transcription": transcription}
    return dict(model=model, **options, response_format={"type": "json_object"},
                stream=True, stream_options={"include_usage": True},
                messages=[{"role": "system", "content": DERIVE_PROMPT},
                          {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=1)}])


def merge(transcription: dict, derived: dict) -> dict:
    """Official copy with derived steps for the targets; raises if the model's items do not match."""
    if not isinstance(derived, dict) or set(derived) != {"items"} or not isinstance(derived["items"], list):
        raise ValueError("Expected exactly one key: items")
    wanted = [t["question_id"] for t in targets(transcription)]
    supplied = [i.get("question_id") if isinstance(i, dict) else None for i in derived["items"]]
    # Extra items for real non-target parts (e.g. a one-point part scored all-or-nothing) are dropped:
    # those parts keep their official grading whatever the model wrote (gpt-oss-120b, 2026-11-17).
    known = {a["question_id"] for a in transcription["answers"]}
    if supplied != wanted and all(q in known for q in supplied) and [q for q in supplied if q in wanted] == wanted:
        derived = {"items": [i for i in derived["items"] if i["question_id"] in wanted]}
        supplied = wanted
    if supplied != wanted:
        raise ValueError(f"Derived items must be exactly the targets in order: expected {wanted}, got {supplied}")
    by_id = {i["question_id"]: i for i in derived["items"]}
    rubric = deepcopy(transcription)
    for entry in rubric["answers"]:
        item = by_id.get(entry["question_id"])
        if item is None:
            entry["partial_credit_source"] = "official"
            continue
        if set(item) != {"question_id", "partial_credit", "derivation_note"} or not isinstance(item["partial_credit"], list):
            raise ValueError(f"{entry['question_id']}: derived item needs question_id, partial_credit, derivation_note")
        if derivation_kind(entry) == "inconsistent_steps":
            entry["official_partial_credit"] = entry["partial_credit"]
        entry.update(partial_credit=item["partial_credit"], partial_credit_source="derived",
                     derivation_note=item["derivation_note"])
    return rubric


def validate_rubric(rubric: dict, transcription: dict, *, exam_id: str = "") -> dict:
    """Official content unchanged; derived steps positive, on the increment grid, summing to the maximum."""
    Draft202012Validator(RUBRIC_SCHEMA).validate(rubric)
    official = transcription["answers"]
    if {k: v for k, v in rubric.items() if k != "answers"} != {k: v for k, v in transcription.items() if k != "answers"}:
        raise ValueError("Top-level transcription fields must be unchanged")
    if [a["question_id"] for a in rubric["answers"]] != [a["question_id"] for a in official]:
        raise ValueError("Rubric must keep every transcribed question in order")
    for entry, original in zip(rubric["answers"], official):
        qid = entry["question_id"]
        if {k: v for k, v in entry.items() if k not in RUBRIC_FIELDS} != {k: v for k, v in original.items() if k != "partial_credit"}:
            raise ValueError(f"{qid}: only partial-credit fields may differ from the transcription")
        kind = derivation_kind(original)
        if kind is None:
            if entry["partial_credit_source"] != "official" or entry["partial_credit"] != original["partial_credit"] \
                    or entry.get("derivation_note", "") or "official_partial_credit" in entry:
                raise ValueError(f"{qid}: official partial credit must be copied unchanged")
            continue
        steps = entry["partial_credit"]
        if entry["partial_credit_source"] != "derived" or not steps or not entry.get("derivation_note", "").strip():
            raise ValueError(f"{qid}: needs derived steps and a derivation_note")
        unit, _ = point_increment(official, original)
        points = [s["points"] for s in steps]
        if any(p is None or Decimal(str(p)) <= 0 or Decimal(str(p)) % unit != 0 for p in points):
            raise ValueError(f"{qid}: step points must be positive multiples of {unit:g}")
        if sum((Decimal(str(p)) for p in points), Decimal(0)) != Decimal(str(original["max_points"])):
            raise ValueError(f"{qid}: derived steps must sum to max_points {original['max_points']}")
        if kind == "unscored_steps" and [s["description"] for s in steps] != [s["description"] for s in original["partial_credit"]]:
            raise ValueError(f"{qid}: official step descriptions must be kept exactly")
        if (kind == "inconsistent_steps") != ("official_partial_credit" in entry) or \
                entry.get("official_partial_credit", original["partial_credit"]) != original["partial_credit"]:
            raise ValueError(f"{qid}: inconsistent official steps must be preserved in official_partial_credit")
    # The official-content contract (question text, maxima, notes) still holds for the rubric.
    validate_solutions({**rubric, "answers": [{k: v for k, v in a.items() if k not in RUBRIC_FIELDS[1:]}
                                              for a in rubric["answers"]]}, exam_id=exam_id)
    return rubric


def load_rubric(path: Path, transcription_path: Path, *, exam_id: str = "") -> dict:
    """A published rubric must match the current transcription byte hash recorded at derivation."""
    import hashlib
    provenance = json.loads(path.with_name("provenance.json").read_text(encoding="utf-8"))
    if provenance.get("status") not in {"completed", "no_derivation_needed"}:
        raise ValueError(f"Rubric not completed: {path}")
    if provenance.get("transcription_sha256") != hashlib.sha256(transcription_path.read_bytes()).hexdigest():
        raise ValueError(f"Rubric was derived from a different transcription; rerun derive_rubrics.py: {path}")
    if provenance.get("rubric_sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError(f"Rubric file changed after derivation: {path}")
    rubric = json.loads(path.read_text(encoding="utf-8"))
    return validate_rubric(rubric, json.loads(transcription_path.read_text(encoding="utf-8")), exam_id=exam_id)
