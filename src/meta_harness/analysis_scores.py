"""Collect per-exam scores of every candidate of both text searches into one long table (harness analysis, 2026-12-11).

  python src/meta_harness/analysis_scores.py

Reads scores only (no answers, traces or rationales):
  strict run: data/meta_harness/search_v1/candidates/<id>/scores/<model>.json  (search set, judges DeepSeek + GLM)
  text run:   data/meta_harness_text/runs/<id>/<model>/score.json              (validation_set_v1, judge Kimi)
Writes data/meta_harness_analysis/exam_scores.csv (one row per run x candidate x model x exam) and
candidate_scores.csv (one row per run x candidate x model: mean over the exams it was scored on).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/meta_harness_analysis"
MODELS = {"CSCS-Inference__swiss-ai__Apertus-v1.5-70B": "apertus",
          "RCP-AIaaS__mistralai__Mistral-Small-3.2-24B-Instruct-2506": "mistral"}


def strict_rows():
    for path in sorted((ROOT / "data/meta_harness/search_v1/candidates").glob("*/scores/*.json")):
        cid, model = path.parent.parent.name, MODELS.get(path.stem)
        if not model:
            continue
        for exam in json.loads(path.read_text(encoding="utf-8"))["exams"]:
            yield {"run": "strict", "candidate": cid, "model": model, "exam": exam["exam_id"],
                   "status": exam.get("status"), "percent": exam.get("percentage"),
                   "unanswered_parts": len(exam.get("unanswered_question_ids") or [])}


def text_rows():
    for path in sorted((ROOT / "data/meta_harness_text/runs").glob("*/*/score.json")):
        cid, model = path.parent.parent.name, MODELS.get(path.parent.name)
        if not model:
            continue
        for exam in json.loads(path.read_text(encoding="utf-8"))["exams"].values():
            yield {"run": "text", "candidate": cid, "model": model, "exam": exam["exam_id"],
                   "status": exam.get("status"), "percent": exam.get("percentage"),
                   "unanswered_parts": len(exam.get("missing_question_ids") or [])}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [*strict_rows(), *text_rows()]
    with (OUT / "exam_scores.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    groups: dict[tuple, list] = {}
    for r in rows:
        if r["percent"] is not None and r["status"] in ("graded", "scored"):
            groups.setdefault((r["run"], r["candidate"], r["model"]), []).append(r)
    summary = [{"run": k[0], "candidate": k[1], "model": k[2], "exams": len(v),
                "mean_percent": round(statistics.mean(x["percent"] for x in v), 3),
                "unanswered_parts": sum(x["unanswered_parts"] for x in v)} for k, v in sorted(groups.items())]
    with (OUT / "candidate_scores.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"{len(rows)} exam rows, {len(summary)} candidate x model rows -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
