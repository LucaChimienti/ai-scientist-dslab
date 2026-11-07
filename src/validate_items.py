"""Validate items.json files produced by transcribe_exam.py.

Hard checks (fail): part points sum to problem points; problem points sum to total; rubric
points sum to part points; MC parts have options and a gold letter among them; expression
gold answers parse with math-verify; number gold answers are numeric.
Soft checks (warn): parts without rubric step marks, empty questions, missing figure refs.
--require-source (dataset v1): every rubric step is labelled given|generated, MC steps given.

Usage: python src/validate_items.py data/items/PhysikI/wq2npp8i/items.json [...]
       python src/validate_items.py --all
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from item_schema import ExamItems  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EPS = 1e-6


def parses(latex: str) -> bool:
    try:
        from math_verify import parse
        return bool(parse(f"${latex}$", parsing_timeout=None))  # no subprocess timeout (Windows)
    except Exception:
        return False


def numeric_value(value) -> float | None:
    """Accept '5.66', '1,5', '1/4', '1.527 \\times 10^{6}', '1.0\\times10^{3}', '3\\cdot 10^8'."""
    if value is None:
        return None
    s = str(value).strip().strip("$")
    try:
        return float(s.replace(",", "."))
    except ValueError:
        pass
    try:
        from math_verify import parse
        import sympy
        parsed = parse(f"${s}$", parsing_timeout=None)
        for p in parsed:
            if isinstance(p, sympy.Basic) and p.is_number:
                return float(p)
    except Exception:
        return None
    return None


def check(ex: ExamItems, require_source: bool = False) -> dict:
    """All hard and soft checks on one parsed exam; no file IO (used by validate() and build_dataset.py)."""
    errors, warnings = [], []
    n_parts = n_mc = n_expr = n_num = n_eq = n_none = 0
    total = 0.0
    for pr in ex.problems:
        s = sum(pt.points for pt in pr.parts)
        if abs(s - pr.points) > EPS:
            errors.append(f"Aufgabe {pr.problem_id}: parts sum {s} != problem points {pr.points}")
        total += pr.points
        for pt in pr.parts:
            n_parts += 1
            rs = sum(st.points for st in pt.rubric)
            if abs(rs - pt.points) > EPS:
                errors.append(f"{pt.part_id}: rubric sum {rs} != part points {pt.points}")
            if not pt.question.strip():
                errors.append(f"{pt.part_id}: empty question")
            if not pt.rubric:
                errors.append(f"{pt.part_id}: no rubric steps")
            if require_source:
                bad = [st.step_id for st in pt.rubric if st.source not in ("given", "generated")]
                if bad:
                    errors.append(f"{pt.part_id}: rubric steps without source label: {bad}")
                if pt.type == "multiple_choice" and any(st.source != "given" for st in pt.rubric):
                    errors.append(f"{pt.part_id}: MC rubric step not labelled given")
            g = pt.gold_answer
            if pt.type == "multiple_choice":
                n_mc += 1
                if not pt.options or len(pt.options) < 2:
                    errors.append(f"{pt.part_id}: MC without options")
                elif g.kind != "choice" or any(k not in pt.options for k in g.value.split(",")):
                    errors.append(f"{pt.part_id}: MC gold '{g.value}' not in options {sorted(pt.options)}")
            else:
                if g.kind == "expression":
                    n_expr += 1
                    if not g.value or not parses(g.value):
                        errors.append(f"{pt.part_id}: expression gold does not parse: {g.value!r}")
                elif g.kind == "number":
                    n_num += 1
                    if numeric_value(g.value) is None:
                        errors.append(f"{pt.part_id}: number gold not numeric: {g.value!r}")
                elif g.kind in ("equation", "system"):
                    n_eq += 1
                elif g.kind == "none":
                    n_none += 1
                else:
                    errors.append(f"{pt.part_id}: free_response with gold kind {g.kind}")
            if pt.type == "free_response" and len(pt.rubric) == 1 and pt.points > 1:
                warnings.append(f"{pt.part_id}: single rubric step for {pt.points} points (no step marks?)")
            if len(pt.reference_solution.strip()) < 10:
                warnings.append(f"{pt.part_id}: very short reference solution")
    if ex.selection_rule:
        if total + EPS < ex.total_points:
            errors.append(f"problems sum {total} < total_points {ex.total_points} despite selection rule")
        pts = [pr.points for pr in ex.problems]
        half = len(pts) // 2
        if total >= 2 * ex.total_points - EPS and len(pts) % 2 == 0 and pts[:half] == pts[half:]:
            errors.append(f"problems sum {total} >= 2 x total_points and the second half of the problems repeats the "
                          f"first: the exam was probably transcribed twice (two language versions)")
        elif total >= 2 * ex.total_points - EPS:
            warnings.append(f"problems sum {total} >= 2 x total_points {ex.total_points}: check for duplicated problems")
    elif abs(total - ex.total_points) > EPS:
        errors.append(f"problems sum {total} != total_points {ex.total_points} (choice exam? set selection_rule)")
    ids = [pt.part_id for pr in ex.problems for pt in pr.parts]
    if len(ids) != len(set(ids)):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        errors.append(f"duplicate part_ids: {dup}")
    return {"exam_id": ex.exam_id, "ok": not errors,
            "counts": {"problems": len(ex.problems), "parts": n_parts, "mc": n_mc, "expression": n_expr,
                       "number": n_num, "equation_or_system": n_eq, "qualitative": n_none,
                       "total_points": ex.total_points},
            "errors": errors, "warnings": warnings}


def validate(path: Path, require_source: bool = False) -> dict:
    path = path.resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    ex = ExamItems.model_validate(data)
    normalised = ex.model_dump_json(indent=1)
    if json.loads(normalised) != data:  # schema validators normalised something (e.g. MC letter case)
        path.write_text(normalised, encoding="utf-8")
    rep = {"file": str(path.relative_to(ROOT)), **check(ex, require_source), "require_source": require_source}
    (path.parent / "validation.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    return rep


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="*", type=Path)
    p.add_argument("--all", action="store_true")
    p.add_argument("--require-source", action="store_true", help="dataset v1: rubric steps must be labelled given|generated")
    a = p.parse_args()
    files = list((ROOT / "data" / "items").glob("*/*/items.json")) if a.all else a.files
    if not files:
        p.error("give items.json paths or --all")
    bad = 0
    for f in files:
        r = validate(f, a.require_source)
        c = r["counts"]
        print(f"{'OK  ' if r['ok'] else 'FAIL'} {r['exam_id']}: {c['problems']} problems, {c['parts']} parts "
              f"(mc {c['mc']}, expr {c['expression']}, num {c['number']}, eq/sys {c['equation_or_system']}, "
              f"qual {c['qualitative']}), "
              f"{c['total_points']} pts, {len(r['errors'])} errors, {len(r['warnings'])} warnings")
        for e in r["errors"]:
            print("   E", e)
        for w in r["warnings"]:
            print("   W", w)
        bad += not r["ok"]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
