"""Poster/report figures of the harness analysis (2026-12-13). Aggregate scores only.

  python src/meta_harness/analysis_figures.py

Inputs (data/meta_harness_analysis/): exam_scores.csv, edges.csv, transfer_v2.csv. Writes figures/*.pdf and *.png:
  transfer_v2     lift of the selected harness on held-out v2 vs the model's baseline score (all 8 models)
  what_helps      parent -> child effects of single changes (95 % paired bootstrap over exams)
  trajectory      candidate score in proposal order for both searches, with the running best
"""
from __future__ import annotations

import csv
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR = Path(__file__).resolve().parents[2] / "data/meta_harness_analysis"
OUT = DIR / "figures"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLOR = {"apertus": "#257de0", "mistral": "#f47230"}  # categorical slots 1, 2 (validated pair)
LABEL = {"apertus": "Apertus 70B", "mistral": "Mistral Small 24B"}
BUGS = {"c022_dependency_context", "c025_permuted_mc_vote"}  # see analysis_features.py

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})


def read(name: str) -> list[dict]:
    with (DIR / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def transfer() -> None:
    names = {"Kimi-K3.1-Pro": "Kimi K3.1 Pro", "Qwen3.8-27B": "Qwen 3.8 27B", "GLM-5.3-Flash": "GLM 5.3 Flash",
             "DeepSeek-V4.1-Flash-1017": "DeepSeek V4.1 Flash", "gemma-4-31B-it": "Gemma 4 31B",
             "Mistral-Small-3.2-24B-Instruct-2506": "Mistral Small 24B", "Apertus-v1.5-70B": "Apertus 70B",
             "Apertus-v1.5-70B-thinking": "Apertus 70B thinking"}
    rows = [r for r in read("transfer_v2.csv") if r["baseline"] == "benchmark"
            and (r["candidate"] == "c900_c011_uncapped" or r["model"].startswith(("Apertus-v1.5-70B", "Mistral")))
            and not (r["candidate"] == "c011_plain_low_temp" and r["model"] == "Apertus-v1.5-70B-thinking")]
    rows = [r for r in rows if not (r["model"] == "Apertus-v1.5-70B" and r["candidate"] != "c011_plain_low_temp")]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.axhline(0, color=AXIS, linewidth=1.2)
    for r in rows:
        x, y, lo, hi = float(r["base"]), float(r["delta"]), float(r["ci_low"]), float(r["ci_high"])
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="o", color=COLOR["apertus"], ecolor=COLOR["apertus"],
                    elinewidth=2, capsize=0, markersize=8, markeredgecolor="white", markeredgewidth=2)
        # label offsets (points): keep the clustered strong models and the two Apertus apart
        off = {"Apertus-v1.5-70B": (10, -14, "left"), "Apertus-v1.5-70B-thinking": (10, 0, "left"),
               "GLM-5.3-Flash": (-10, 10, "right"), "Kimi-K3.1-Pro": (-30, -16, "right")}
        ox, oy, ha = off.get(r["model"], (10, 0, "left") if x < 85 else (-10, 0, "right"))
        ax.annotate(f"{names.get(r['model'], r['model'])}  {y:+.1f}", (x, y), xytext=(ox, oy),
                    textcoords="offset points", va="center", ha=ha, color=INK, fontsize=10)
    ax.set_xlabel("Baseline score on held-out v2 (% of points, mean of 3 judges)")
    ax.set_ylabel("Harness gain (points)")
    ax.set_xlim(15, 100)
    ax.set_title("The harness lifts weak models; strong models are capped", loc="left", color=INK, fontsize=13)
    fig.text(0.0, -0.04, "40 held-out exams; 95 % paired bootstrap over exams. Harness: c011 (Apertus, Mistral) or its "
             "uncapped variant c900 (others); baseline: benchmark text run.", color=INK2, fontsize=8.5)
    save(fig, "transfer_v2")


def what_helps() -> None:
    picks = [  # (run, child, label): single, interpretable changes
        ("text", "c002_part_by_part", "One call per part (vs whole problem)"),
        ("text", "c006_plain_parts", "Free response as plain text (vs JSON)"),
        ("strict", "007_007_plan_tagged", "Tagged text after plan (vs JSON)"),
        ("text", "c007_part_low_temp", "Temperature 1.0 -> 0.2"),
        ("text", "c011_plain_low_temp", "Temperature 0.2 on top of plain text"),
        ("text", "c010_part_verification", "Self-check call"),
        ("strict", "010_plan_rederive", "Self-check (re-derive)"),
        ("text", "c008_mc_three_votes", "MC: 3-sample vote"),
        ("strict", "011_mc_plan_vote", "MC: vote after plan"),
        ("text", "c026_greedy_mc", "MC: greedy single answer"),
        ("strict", "021_batched_many_mc", "MC: batched in one call"),
        ("text", "c021_isolated_parts", "Hide sibling parts from the prompt"),
        ("text", "c024_short_instructions", "Shorter instructions"),
    ]
    edges = {(e["run"], e["child"], e["model"]): e for e in read("edges.csv")}
    fig, ax = plt.subplots(figsize=(8, 6.4))
    ax.axvline(0, color=AXIS, linewidth=1.2)
    for i, (run, child, label) in enumerate(picks):
        for j, model in enumerate(("apertus", "mistral")):
            e = edges.get((run, child, model))
            if not e:
                continue
            y = len(picks) - 1 - i + (0.17 if j == 0 else -0.17)
            d, lo, hi = float(e["delta"]), float(e["ci_low"]), float(e["ci_high"])
            ax.plot([lo, hi], [y, y], color=COLOR[model], linewidth=2, solid_capstyle="round")
            ax.plot(d, y, "o", color=COLOR[model], markersize=8, markeredgecolor="white", markeredgewidth=2,
                    label=LABEL[model] if i == 0 else None)
    ax.set_yticks(range(len(picks)))
    ax.set_yticklabels([f"{label}  [{run[0].upper()}, n={edges[(run, child, 'apertus')]['exams']}]"
                        for run, child, label in reversed(picks)], color=INK, fontsize=10)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in exam score vs parent harness (points)")
    ax.set_title("What helped: get derivations out of JSON, answer part by part", loc="left", color=INK, fontsize=13)
    ax.legend(loc="lower left", frameon=False, fontsize=10)
    fig.text(0.0, -0.03, "T = text search (Joan's method, validation set), S = strict search; n = exams. 95 % paired "
             "bootstrap; n = 4 intervals are unreliable. Children of a selected parent are biased negative.",
             color=INK2, fontsize=8.5)
    save(fig, "what_helps")


def trajectory() -> None:
    rows = [r for r in read("exam_scores.csv") if r["percent"] and r["status"] in ("graded", "scored")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for ax, run, title in ((axes[0], "strict", "Strict search (10 exams)"),
                           (axes[1], "text", "Text search (4 screening exams)")):
        sub = [r for r in rows if r["run"] == run]
        cands = sorted({r["candidate"] for r in sub})
        exams = set.intersection(*({r["exam"] for r in sub if r["candidate"] == c} for c in cands))
        for model in ("apertus", "mistral"):
            xs, ys, best, bests, bug_x, bug_y = [], [], -1.0, [], [], []
            for k, c in enumerate(cands):
                vals = [float(r["percent"]) for r in sub if r["candidate"] == c and r["model"] == model
                        and r["exam"] in exams]
                if len(vals) != len(exams):
                    continue
                m = statistics.mean(vals)
                if c in BUGS:
                    bug_x.append(k), bug_y.append(m)
                    continue
                best = max(best, m)
                xs.append(k), ys.append(m), bests.append(best)
            ax.plot(xs, ys, "o", color=COLOR[model], markersize=6, alpha=0.55, markeredgewidth=0)
            ax.step(xs, bests, where="post", color=COLOR[model], linewidth=2, label=f"{LABEL[model]} (best so far)")
            ax.plot(bug_x, bug_y, "x", color=COLOR[model], markersize=8, markeredgewidth=2)
        ax.set_title(title, loc="left", color=INK, fontsize=12)
        ax.set_xlabel("Candidate (proposal order)")
        ax.set_ylabel("Mean exam score (%)")
        ax.set_xticks(range(0, len(cands), 5))
    axes[0].legend(loc="center right", bbox_to_anchor=(1.0, 0.68), frameon=False, fontsize=9)
    fig.text(0.0, -0.04, "Dots: candidates; line: best so far; x: candidates with a harness bug (problem text "
             "overwritten), excluded from the best.", color=INK2, fontsize=8.5)
    fig.tight_layout()
    save(fig, "trajectory")


def main() -> int:
    transfer()
    what_helps()
    trajectory()
    print("figures ->", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
