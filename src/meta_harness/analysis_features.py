"""Per-feature summary of the parent -> child edges (harness analysis, 2026-12-13).

  python src/meta_harness/analysis_features.py

Reads data/meta_harness_analysis/edges.csv (analysis_edges.py). An edge with no tagged feature change is labelled
"prompt_wording" (the diff is instructions only). Edges of candidates with a known harness bug are excluded and
listed (BUGS). Writes features.csv (one row per feature x model) and prints it.

Caveats kept in the output: children of a selected parent (strict 007, text c012) regress to the mean, so their
deltas are biased negative; text edges on the 4-exam screen have unreliable intervals.
"""
from __future__ import annotations

import csv
from pathlib import Path
import statistics

DIR = Path(__file__).resolve().parents[2] / "data/meta_harness_analysis"
# Found 2026-12-13 by reading the code: prompt_for() reuses `text` for the prior-answer excerpts, so the prompt's
# problem statement is replaced by the previous answer (c025: every part after the first; c022: every part that
# refers back). Their deltas measure the bug, not the idea.
BUGS = {("text", "c022_dependency_context"): "problem text overwritten by prior answer (parts that refer back)",
        ("text", "c025_permuted_mc_vote"): "problem text overwritten by prior answer (all parts after the first)"}
SELECTED_PARENTS = {("strict", "007_007_plan_tagged"), ("text", "c012_compact_context")}


def main() -> int:
    with (DIR / "edges.csv").open(encoding="utf-8") as f:
        edges = list(csv.DictReader(f))
    groups: dict[tuple, list] = {}
    for e in edges:
        if (e["run"], e["child"]) in BUGS:
            continue
        e["delta"], e["ci_low"], e["ci_high"] = float(e["delta"]), float(e["ci_low"]), float(e["ci_high"])
        feats = e["changed"].split(";") if e["changed"] else ["prompt_wording"]
        for feat in feats:
            groups.setdefault((feat, e["model"]), []).append((e, len(feats) == 1))
    rows = []
    for (feat, model), items in sorted(groups.items()):
        deltas = [e["delta"] for e, _ in items]
        single = [e["delta"] for e, one in items if one]
        rows.append({
            "feature": feat, "model": model, "edges": len(items),
            "mean_delta": round(statistics.mean(deltas), 2),
            "sig_pos": sum(e["ci_low"] > 0 for e, _ in items), "sig_neg": sum(e["ci_high"] < 0 for e, _ in items),
            "single_change_edges": len(single),
            "single_change_mean": round(statistics.mean(single), 2) if single else "",
            "from_selected_parent": sum((e["run"], e["parent"]) in SELECTED_PARENTS for e, _ in items),
            "edges_list": " ".join(f"{e['run'][0]}:{e['child'].split('_')[0]}{e['delta']:+.1f}"
                                   f"{'*' if e['ci_low'] > 0 or e['ci_high'] < 0 else ''}" for e, _ in items),
        })
    with (DIR / "features.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['feature']:24} {r['model']:7} n={r['edges']:2} mean={r['mean_delta']:+6.2f} +{r['sig_pos']}/-{r['sig_neg']} "
              f"single n={r['single_change_edges']} mean={r['single_change_mean']!s:>6} sel={r['from_selected_parent']} "
              f"| {r['edges_list']}")
    print("\nexcluded (harness bug):", "; ".join(f"{c}: {why}" for (_, c), why in BUGS.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
