"""Judge-study analysis: leniency, agreement, MC vs free response, family preference, rubric effect.

Usage:
  python src/baseline_multimodal_harness/judge_study_analysis.py --set validation_set_v1 \
      --study judge_study_v1_kimi_rubric [--compare-study judge_study_v1] [--floor 20]

Reads data/benchmark_sets/<set>/<study>/{exam_scores.csv, grades_long.csv, status.json} (written by
judge_study.py, no API calls) and writes, in the same folder:
  analysis.md                 all tables with short definitions
  judge_summary.csv           one row per judge: bias, spread, r, MC %, FR %, family preference, rubric shift
  judge_by_answer_model.csv   mean exam percentage per judge x answer model (and n exams)

Definitions. Reference = median over the judges of one answer set (answer model x exam). Bias = mean of
(judge - reference); spread = mean |judge - reference|; r = Pearson correlation with the reference over
answer sets of non-floor answer models. Floor answer models (reference mean below --floor %, e.g. an
answer model that scores ~0) are left out of r, MC/FR and the "others" term of family preference: near 0
a judge can only deviate upwards. Family preference = bias on the judge's own-family answers minus bias on
the other non-floor answers (families matched by name). Rubric shift = compare-study minus this study for
the same judge and answer sets (e.g. own rubric minus a shared rubric).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swissai import ROOT
from baseline_multimodal_harness.output_paths import benchmark_root

FAMILIES = ("deepseek", "glm", "qwen", "apertus", "gemma", "mistral", "kimi", "gpt-oss")


def short(model: str) -> str:
    return model.rsplit("/", 1)[-1]


def family(model: str) -> str | None:
    lower = model.lower()
    return next((f for f in FAMILIES if f in lower), None)


def pearson(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    mx, my = statistics.fmean(x), statistics.fmean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx, syy = sum((a - mx) ** 2 for a in x), sum((b - my) ** 2 for b in y)
    return sxy / (sxx * syy) ** 0.5 if sxx and syy else None


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def scores(path: Path) -> dict[tuple[str, str, str], float]:
    return {(r["judge"], r["answer_model"], r["exam_id"]): float(r["percentage"]) for r in read_csv(path)}


def analyse(folder: Path, *, compare: Path | None = None, floor: float = 20.0) -> dict:
    exam = scores(folder / "exam_scores.csv")
    status = json.loads((folder / "status.json").read_text(encoding="utf-8"))["cells"]
    judges = list(dict.fromkeys(c["judge"] for c in status))
    answer_models = sorted({a for _, a, _ in exam})
    sets = sorted({(a, e) for _, a, e in exam})
    reference = {k: statistics.median([exam[(j, *k)] for j in judges if (j, *k) in exam]) for k in sets}
    model_ref = {a: statistics.fmean(reference[k] for k in sets if k[0] == a) for a in answer_models}
    floored = {a for a, v in model_ref.items() if v < floor}

    mc_fr = defaultdict(lambda: [0.0, 0.0])
    for r in read_csv(folder / "grades_long.csv"):
        if r["answer_model"] in floored:
            continue
        kind = "FR" if r["type"] == "free_response" else "MC"
        mc_fr[(r["judge"], kind)][0] += float(r["awarded"])
        mc_fr[(r["judge"], kind)][1] += float(r["max"])
    other = scores(compare / "exam_scores.csv") if compare else {}

    by_model, summary = [], []
    for j in judges:
        for a in answer_models:
            values = [exam[(j, a, e)] for (aa, e) in sets if aa == a and (j, a, e) in exam]
            by_model.append({"judge": j, "answer_model": a, "n": len(values),
                             "mean_percentage": statistics.fmean(values) if values else None})
        mine = [k for k in sets if (j, *k) in exam]
        dev = [exam[(j, *k)] - reference[k] for k in mine]
        kept = [k for k in mine if k[0] not in floored]
        fam = family(j)
        own = [exam[(j, *k)] - reference[k] for k in mine if fam and family(k[0]) == fam]
        rest = [exam[(j, *k)] - reference[k] for k in kept if not (fam and family(k[0]) == fam)]
        shift = [other[(j, *k)] - exam[(j, *k)] for k in mine if (j, *k) in other]
        pct = lambda kind: (100 * mc_fr[(j, kind)][0] / mc_fr[(j, kind)][1]) if mc_fr[(j, kind)][1] else None
        summary.append({
            "judge": j, "cells_done": len(mine),
            "cells_not_done": sum(1 for c in status if c["judge"] == j and c["status"] != "done"),
            "bias": statistics.fmean(dev) if dev else None,
            "spread": statistics.fmean(abs(d) for d in dev) if dev else None,
            "r_reference": pearson([exam[(j, *k)] for k in kept], [reference[k] for k in kept]),
            "mc_percent": pct("MC"), "fr_percent": pct("FR"),
            "family": fam, "family_preference": (statistics.fmean(own) - statistics.fmean(rest)) if own and rest else None,
            "family_own_floor": bool(own) and fam is not None and any(family(a) == fam for a in floored),
            "rubric_shift": statistics.fmean(shift) if shift else None, "rubric_shift_n": len(shift)})
    failed = [c for c in status if c["status"] != "done"]
    return {"judges": judges, "answer_models": answer_models, "reference": model_ref, "floored": sorted(floored),
            "by_model": by_model, "summary": summary, "failed": failed}


def fmt(value, spec: str = ".1f") -> str:
    return "–" if value is None else format(value, spec)


def write(result: dict, folder: Path, *, study: str, compare_name: str | None, floor: float) -> None:
    with open(folder / "judge_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(result["summary"][0]))
        writer.writeheader()
        writer.writerows(result["summary"])
    with open(folder / "judge_by_answer_model.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["judge", "answer_model", "n", "mean_percentage"])
        writer.writeheader()
        writer.writerows(result["by_model"])

    models, rows = result["answer_models"], {(r["judge"], r["answer_model"]): r for r in result["by_model"]}
    order = sorted(result["summary"], key=lambda s: abs(s["bias"]) if s["bias"] is not None else 1e9)
    lines = [f"# Judge study analysis: {study}", "",
             "Generated by `src/baseline_multimodal_harness/judge_study_analysis.py` from `exam_scores.csv`, "
             "`grades_long.csv` and `status.json` in this folder.", "",
             "Reference = median over the judges of one answer set. Bias = mean(judge − reference); spread = "
             "mean |judge − reference|; r = correlation with the reference over non-floor answer sets. "
             f"Floor answer models (reference mean < {floor:g} %): "
             f"{', '.join(short(a) for a in result['floored']) or 'none'}.", "",
             "## A. Mean exam percentage per judge and answer model", "",
             "| Judge | " + " | ".join(short(a) for a in models) + " | Bias | Spread | r |",
             "|---|" + "---|" * (len(models) + 3)]
    for s in order:
        cells = [f"{fmt(rows[(s['judge'], a)]['mean_percentage'])} ({rows[(s['judge'], a)]['n']})" for a in models]
        lines.append(f"| {short(s['judge'])} | " + " | ".join(cells) +
                     f" | {fmt(s['bias'], '+.1f')} | {fmt(s['spread'])} | {fmt(s['r_reference'], '.2f')} |")
    lines.append("| *Reference (median)* | " + " | ".join(fmt(result["reference"][a]) for a in models) + " | | | |")
    lines += ["", "## B. Share of points awarded: multiple choice vs free response (non-floor answers)", "",
              "| Judge | MC % | Free response % |", "|---|---|---|"]
    lines += [f"| {short(s['judge'])} | {fmt(s['mc_percent'])} | {fmt(s['fr_percent'])} |" for s in order]
    lines += ["", "## C. Family preference", "",
              "Bias on own-family answers minus bias on other non-floor answers (points). ⚠ = the own family is a "
              "floor answer model, so the value is inflated (near 0 only upward deviation is possible).", "",
              "| Judge | Family | Preference |", "|---|---|---|"]
    lines += [f"| {short(s['judge'])} | {s['family']} | {fmt(s['family_preference'], '+.1f')}"
              f"{' ⚠' if s['family_own_floor'] else ''} |" for s in order if s["family_preference"] is not None]
    if compare_name:
        lines += ["", f"## D. Rubric effect: {compare_name} minus {study}", "",
                  "Same judge, same answer sets (points).", "", "| Judge | n | Shift |", "|---|---|---|"]
        lines += [f"| {short(s['judge'])} | {s['rubric_shift_n']} | {fmt(s['rubric_shift'], '+.1f')} |"
                  for s in order if s["rubric_shift_n"]]
    lines += ["", f"## Cells not graded ({len(result['failed'])})", ""]
    lines += [f"- {short(c['judge'])} | {short(c['answer_model'])} | {c['exam_id']}: {c['status']}"
              f"{' — ' + c['error'] if c.get('error') else ''}" for c in result["failed"]] or ["None."]
    (folder / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", required=True)
    p.add_argument("--study", required=True)
    p.add_argument("--compare-study", help="Second study for the rubric effect (e.g. own rubrics)")
    p.add_argument("--floor", type=float, default=20.0, help="Answer models below this reference %% are floor models")
    args = p.parse_args()
    root = benchmark_root(ROOT, args.set)
    folder = root / args.study
    compare = root / args.compare_study if args.compare_study else None
    result = analyse(folder, compare=compare, floor=args.floor)
    write(result, folder, study=args.study, compare_name=args.compare_study, floor=args.floor)
    print(f"Wrote {folder / 'analysis.md'}, judge_summary.csv, judge_by_answer_model.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
