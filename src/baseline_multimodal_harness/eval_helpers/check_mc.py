"""Compare MC answers locally; no model requests.

Defaults to the latest saved answer/solution JSONs for GLM 5.3 Flash on wq2npp8i.
Usage:
  python src/baseline_multimodal_harness/eval_helpers/check_mc.py
  python src/baseline_multimodal_harness/eval_helpers/check_mc.py --answers path/to/answers.json --solutions path/to/answers.json

Writes mc_check.json beside the model answers. Scores against the supplied
solution JSON; it does not independently verify the correctness of that key.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from swissai import ROOT
from baseline_multimodal_harness.output_paths import benchmark_root, model_slug, exam_id_from_folder


def latest(exam_dir: Path, folder: str) -> Path:
    paths = sorted((exam_dir / folder).glob("*/answers.json"))
    if not paths:
        raise ValueError(f"No saved answers.json found in {exam_dir / folder}")
    return paths[-1]


def answer_for_exam(exam_dir: Path, model: str) -> Path:
    base = benchmark_root(ROOT)
    identity = exam_id_from_folder(exam_dir)
    if "/" in model:
        matches = sorted((base / model_slug(model) / identity).glob("*/answers.json"))
    else:
        candidates = [p for p in base.iterdir() if p.is_dir() and
                      (p.name == model_slug(model) or p.name.endswith("__" + model_slug(model)))] if base.exists() else []
        if len(candidates) > 1:
            raise ValueError("Multiple deployments share this model name; pass the full API model ID")
        matches = sorted((candidates[0] / identity).glob("*/answers.json")) if candidates else []
    return matches[-1] if matches else latest(exam_dir, f"answers_{model.rsplit('/', 1)[-1]}")


def solution_for_exam(exam_dir: Path, model: str) -> Path:
    """Prefer batch-prepared solutions; retain legacy experiment compatibility."""
    try:
        relative = exam_dir.resolve().relative_to((ROOT / "data/items").resolve())
    except ValueError:
        return latest(exam_dir, f"solutions_{model}")
    if len(relative.parts) == 2:
        prepared = ROOT / "data/prepared_solutions" / relative / "answers.json"
        if prepared.exists():
            return prepared
    return latest(exam_dir, f"solutions_{model}")


def load(path: Path) -> tuple[dict[str, dict], str]:
    raw = path.read_bytes()
    data = json.loads(raw)
    entries = {}
    for answer in data["answers"]:
        key = answer["question_id"]
        if not isinstance(key, str) or not key.strip() or key in entries:
            raise ValueError(f"{path}: empty or duplicate question ID: {key!r}")
        entries[key] = answer
    return entries, hashlib.sha256(raw).hexdigest()


from baseline_multimodal_harness.mc_policy import exam_from_path, MULTI_SELECT_EXAM


def choice(value, *, multiple: bool = False) -> str | None:
    if not isinstance(value, str):
        return None
    letter = value.strip().lower()
    if multiple:
        if not re.fullmatch(r"[a-z](\s*,\s*[a-z])*", letter):
            return None
        options = [v.strip() for v in letter.split(',')]
        if len(set(options)) != len(options):
            return None
        return ','.join(sorted(options))
    return letter if re.fullmatch("[a-z]", letter) else None


def compare(answers: dict[str, dict], solutions: dict[str, dict], *, exam_id: str = "") -> dict:
    multiple = exam_id == MULTI_SELECT_EXAM
    rows = []
    earned = maximum = Decimal(0)
    for key, official in solutions.items():
        if official["type"] != "multiple_choice":
            continue
        gold = choice(official["answer"], multiple=multiple)
        points = official.get("max_points")
        if gold is None or isinstance(points, bool) or not isinstance(points, (int, float)):
            raise ValueError(f"{key}: official MC answer needs valid option letters and numeric max_points")
        points = Decimal(str(points))
        if not points.is_finite() or points < 0:
            raise ValueError(f"{key}: invalid max_points")
        candidate = answers.get(key)
        selected = choice(candidate.get("answer"), multiple=multiple) if candidate else None
        if candidate is None:
            status = "missing"
        elif candidate.get("type") != "multiple_choice" or selected is None:
            status = "invalid"
        else:
            status = "correct" if selected == gold else "wrong"
        awarded = points if status == "correct" else Decimal(0)
        maximum += points
        earned += awarded
        rows.append({"question_id": key, "selected": selected, "expected": gold,
                     "status": status, "awarded_points": float(awarded), "max_points": float(points)})
    if not rows:
        raise ValueError("No MC questions found in solution JSON")
    extra = [key for key, a in answers.items()
             if a.get("type") == "multiple_choice" and key not in solutions]
    counts = Counter(r["status"] for r in rows)
    return {"counts": {k: counts[k] for k in ["correct", "wrong", "missing", "invalid"]},
            "question_count": len(rows), "awarded_points": float(earned), "max_points": float(maximum),
            "unexpected_mc_ids": extra, "questions": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exam-dir", type=Path, default=ROOT / "data/items/PhysikI/wq2npp8i")
    parser.add_argument("--model", default="GLM-5.3-Flash", help="Model folder suffix")
    parser.add_argument("--answers", type=Path)
    parser.add_argument("--solutions", type=Path)
    args = parser.parse_args()
    answer_path = (args.answers or answer_for_exam(args.exam_dir, args.model)).resolve()
    solution_path = (args.solutions or solution_for_exam(args.exam_dir, args.model)).resolve()
    answers, answer_hash = load(answer_path)
    solutions, solution_hash = load(solution_path)
    report = compare(answers, solutions, exam_id=exam_from_path(solution_path))
    report.update(checked_utc=datetime.now(timezone.utc).isoformat(),
                  answers_path=str(answer_path), answers_sha256=answer_hash,
                  solutions_path=str(solution_path), solutions_sha256=solution_hash)
    out = answer_path.parent / "mc_check.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Answers: {answer_path}\nSolution key: {solution_path}\n")
    print(f"{'Question':<12} {'Model':<8} {'Official':<10} {'Result':<9} Points")
    for row in report["questions"]:
        print(f"{row['question_id']:<12} {row['selected'] or '-':<8} {row['expected']:<10} "
              f"{row['status']:<9} {row['awarded_points']:g}/{row['max_points']:g}")
    counts = report["counts"]
    print(f"\n{counts['correct']}/{report['question_count']} correct; "
          f"{report['awarded_points']:g}/{report['max_points']:g} points.")
    print(f"Wrong: {counts['wrong']}; missing: {counts['missing']}; invalid: {counts['invalid']}.")
    if report["unexpected_mc_ids"]:
        print(f"Unexpected MC IDs: {report['unexpected_mc_ids']}")
    print(f"Report: {out}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise SystemExit(f"Cannot check MC answers: {exc}")
