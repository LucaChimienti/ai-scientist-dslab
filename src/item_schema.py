"""Item schema for one exam: problems -> parts (sub-questions) -> rubric steps.

This is the machine-readable form of an exam + its official solution. It is produced by
src/transcribe_exam.py and checked by src/validate_items.py. Keep it in sync with
docs/exam-structure.md.
"""
from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

PLACEHOLDERS = {"...", "…", "[...]", "(...)", "-", "", "n/a", "tbd"}


def _not_placeholder(v: str, what: str) -> str:
    if v is None or v.strip().strip("*_` ").lower() in PLACEHOLDERS or len(v.strip()) < 3:
        raise ValueError(f"{what} is empty or a placeholder ({v!r}); copy the verbatim text, never abbreviate")
    return v


class GoldAnswer(BaseModel):
    kind: Literal["choice", "expression", "number", "equation", "system", "none"] = Field(
        description="choice: MC letter. expression: ONE closed-form symbolic result (right-hand side only). "
                    "number: numeric value (with unit). equation: the asked result is itself an equation "
                    "(e.g. an equation of motion, a relation between quantities). system: several results "
                    "or equations asked at once (e.g. x_1(t) and x_2(t)), written as LaTeX separated by ';'. "
                    "none: qualitative/explanation/sketch/naming, no checkable final answer.")
    value: Optional[str] = Field(None, description="choice: the correct option key(s) as they appear in options "
                                                   "('B', 'iii'; several correct options as 'A,C'). expression: LaTeX of the final result "
                                                   "WITHOUT '=' (e.g. '\\sqrt[3]{GM/\\omega^2}'). number: decimal "
                                                   "value as string. equation/system: full LaTeX with '='.")
    symbol: Optional[str] = Field(None, description="expression: the quantity asked for, LaTeX (e.g. 'r_S').")
    unit: Optional[str] = Field(None, description="number: unit as written (e.g. 'm/s'), null if dimensionless.")
    note: Optional[str] = Field(None, description="conventions needed to compare answers (sign, variables, "
                                                  "accepted alternative forms), or why kind is 'none'.")

    @model_validator(mode="after")
    def _check(self):
        if self.kind in ("expression", "equation", "system", "number"):
            if not self.value or not self.value.strip():
                raise ValueError(f"{self.kind} gold answer needs a value")
        if self.kind == "expression" and "=" in self.value:
            raise ValueError(f"expression value must be the right-hand side only, without '=' ({self.value!r}); "
                             "use kind 'equation' if the result IS an equation, 'system' for several results, "
                             "or put intermediate forms in note")
        if self.kind == "equation" and "=" not in self.value:
            self.kind = "expression"  # mislabelled single result: coerce instead of rejecting
        if self.kind == "choice":
            keys = [k.strip(" .()") for k in re.split(r"[,;/]|\band\b|\bund\b", self.value or "") if k.strip(" .()")]
            if not keys or any(len(k) > 4 for k in keys):
                raise ValueError("choice gold answer must be the option key(s) (e.g. 'B', 'iii', or 'A,C' for "
                                 "multi-select), nothing else")
            self.value = ",".join(k.upper() for k in keys)
        return self


class RubricStep(BaseModel):
    step_id: str = Field(description="'<part_id>.<n>', e.g. '3b.1'")
    description: str = Field(description="what earns the points, in the exam's language, with LaTeX; "
                                         "taken from the official solution's step and its point mark")
    points: float
    kind: Literal["method", "result", "other"] = Field(
        description="method: setup/derivation step. result: the final answer/value. other: explanation, sketch, naming.")
    source: Optional[Literal["given", "generated"]] = Field(
        None, description="given: the step's points are printed next to it in the official solution (grading mark). "
                          "generated: the official solution has no mark for this step; the points were split by the "
                          "transcribing model. MC parts: given. (None only in dataset v0 items.)")

    @field_validator("description")
    @classmethod
    def _desc(cls, v):
        return _not_placeholder(v, "rubric description")


class Part(BaseModel):
    part_id: str = Field(description="e.g. '1.1a' for MC item 1.1 (a), '3b' for Aufgabe 3 (b)")
    type: Literal["multiple_choice", "free_response"]
    points: float = Field(description="points printed on the exam for this sub-question")
    question: str = Field(description="full sub-question text, verbatim, Markdown + LaTeX")
    options: Optional[dict[str, str]] = Field(None, description="MC only: letter -> option text")
    depends_on: list[str] = Field(default_factory=list, description="part_ids whose results this part may use")
    figure_pages: list[int] = Field(default_factory=list, description="1-based exam PDF pages with figures needed here")
    gold_answer: GoldAnswer
    reference_solution: str = Field(description="official worked solution for this part, verbatim, Markdown + LaTeX, "
                                                "WITHOUT the point marks (they go to rubric)")
    rubric: list[RubricStep]

    @field_validator("question")
    @classmethod
    def _q(cls, v):
        return _not_placeholder(v, "question")

    @field_validator("reference_solution")
    @classmethod
    def _r(cls, v):
        return _not_placeholder(v, "reference_solution")

    @model_validator(mode="after")
    def _points(self):
        s = sum(r.points for r in self.rubric)
        if abs(s - self.points) > 1e-6:
            raise ValueError(f"part {self.part_id}: rubric points sum to {s}, but the part has {self.points} points")
        if self.type == "multiple_choice" and not self.options:
            raise ValueError(f"part {self.part_id}: multiple_choice without options")
        if self.type == "multiple_choice" and self.options:
            # normalise option keys to upper-case letters ("a)", "(b)" -> "A", "B") so gold letters match
            self.options = {k.strip(" .()").upper(): v for k, v in self.options.items()}
            g = self.gold_answer
            if g.kind == "choice" and g.value and g.value not in self.options and \
                    all(len(k) == 1 for k in self.options) and set(g.value) <= set(self.options):
                g.value = ",".join(g.value)  # multi-select written without separators: "ABC" -> "A,B,C"
        return self


class Problem(BaseModel):
    problem_id: str = Field(description="'1', '2', ...")
    title: str
    points: float = Field(description="points printed for the whole Aufgabe")
    context: str = Field(description="problem statement shared by all parts (setup, givens), Markdown + LaTeX; "
                                     "empty for MC blocks")
    figure_pages: list[int] = Field(default_factory=list)
    parts: list[Part]

    @model_validator(mode="after")
    def _points(self):
        s = sum(p.points for p in self.parts)
        if abs(s - self.points) > 1e-6:
            raise ValueError(f"Aufgabe {self.problem_id}: parts sum to {s} points, but the problem has {self.points}")
        return self


class ExamItems(BaseModel):
    exam_id: str = Field(description="'<course_slug>/<file_stem>'")
    course: str
    semester: Optional[str] = None
    professor: Optional[str] = None
    language: Literal["de", "en", "fr", "it", "mixed"]
    exam_title: Optional[str] = None
    allowed_aids: Optional[str] = Field(None, description="from the cover sheet, verbatim summary")
    total_points: float = Field(description="maximum points a student can obtain (cover table total)")
    selection_rule: Optional[str] = Field(None, description="if students must answer only a subset of the problems "
                                                            "(e.g. 'exactly two questions from each of Optics, Statistical, "
                                                            "Quantum'), the rule verbatim; null if all problems count")
    problems: list[Problem]
    transcription_notes: Optional[str] = Field(None, description="anything unclear, illegible or ambiguous")
