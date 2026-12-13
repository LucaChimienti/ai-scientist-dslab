"""Parent -> child effects of the harness searches (harness analysis, 2026-12-11).

  python src/meta_harness/analysis_edges.py

Inputs (data/meta_harness_analysis/): exam_scores.csv (analysis_scores.py), tags_strict.json, tags_text.json
(codebook.md, tagged blind to scores). For every candidate with a parent, per model: delta = child - parent on
the exams both were scored on, with a 95 % paired bootstrap interval over exams. The features whose tag differs
between parent and child label the edge. Writes edges.csv; prints the edges and the per-feature summary.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import random
import statistics

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "data/meta_harness_analysis"
FEATURES = ["granularity", "prior_answers_in_context", "plan_step", "extraction_step", "output_format", "temperature",
            "sampling_vote", "self_check", "repair_retry", "rescue_fill", "conventions_prompt", "mc_special",
            "tool_use", "max_tokens_cap", "thinking_override", "call_budget_guard"]
BOOT = 4000


def norm(value) -> str:
    text = str(value).strip().lower()
    return "yes" if text.startswith("yes") else text  # "yes (384/1200-5200)" -> "yes"


def bootstrap(diffs: list[float], rng: random.Random) -> tuple[float, float]:
    means = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(BOOT))
    return means[int(0.025 * BOOT)], means[int(0.975 * BOOT) - 1]


def main() -> int:
    scores: dict[tuple, dict[str, float]] = {}
    with (DIR / "exam_scores.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["percent"] and r["status"] in ("graded", "scored"):
                scores.setdefault((r["run"], r["candidate"], r["model"]), {})[r["exam"]] = float(r["percent"])
    tags = {}
    for run in ("strict", "text"):
        path = DIR / f"tags_{run}.json"
        if path.exists():
            tags.update({(run, t["id"]): t for t in json.loads(path.read_text(encoding="utf-8"))})
    rng = random.Random(20261211)
    edges = []
    for (run, cid), tag in sorted(tags.items()):
        parent = tag.get("parent")
        if not parent:
            continue
        changed = [k for k in FEATURES if norm(tag.get(k)) != norm(tags.get((run, parent), {}).get(k))]
        for model in ("apertus", "mistral"):
            child, par = scores.get((run, cid, model)), scores.get((run, parent, model))
            if not child or not par:
                continue
            common = sorted(set(child) & set(par))
            diffs = [child[e] - par[e] for e in common]
            lo, hi = bootstrap(diffs, rng)
            edges.append({"run": run, "child": cid, "parent": parent, "model": model, "exams": len(common),
                          "delta": round(statistics.mean(diffs), 2), "ci_low": round(lo, 2), "ci_high": round(hi, 2),
                          "better_exams": sum(d > 0 for d in diffs), "changed": ";".join(changed),
                          "merged_from": tag.get("merged_from") or "", "diff_vs_parent": tag.get("diff_vs_parent", "")})
    with (DIR / "edges.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(edges[0]))
        w.writeheader()
        w.writerows(edges)
    for e in edges:
        sig = "*" if e["ci_low"] > 0 or e["ci_high"] < 0 else " "
        print(f"{e['run']:6} {e['child'][:28]:28} <- {e['parent'][:22]:22} {e['model']:7} n={e['exams']:2} "
              f"{e['delta']:+6.2f} [{e['ci_low']:+6.2f},{e['ci_high']:+6.2f}]{sig} {e['changed']}")
    print(f"\n{len(edges)} edges -> {DIR / 'edges.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
