"""Figures from data/results/leaderboard.json (complete runs only).

  python -X utf8 src/plot_results.py            -> data/results/figures/leaderboard_bars.png, leaderboard_courses.png, leaderboard_table.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "results" / "figures"
LABELS = {  # run name -> display name
    "gemma-4-31B-it": "Gemma 4 31B",
    "Qwen3.8-27B__think-off": "Qwen 3.8 27B (no thinking)",
    "gpt-oss-120b__effort-low": "gpt-oss-120b (low)",
    "gpt-oss-120b__effort-high": "gpt-oss-120b (high)",
    "GLM-5.3-Flash__effort-high": "GLM 5.3 Flash (high)",
    "GLM-5.2__effort-high": "GLM 5.2 (high)",
    "GLM-5.3__effort-high": "GLM 5.3 (high)",
    "Kimi-K2.7-Code": "Kimi K2.7",
    "NVIDIA-Nemotron-3-Super-120B-A12B-BF16__think-off": "Nemotron 3 Super (no thinking)",
    "DeepSeek-V4.1-Flash": "DeepSeek V4.1 Flash",
    "Apertus-v1.5-70B": "Apertus 1.5 70B",
}
COURSES = [("PhysikI", "Physik I"), ("PhysikII", "Physik II"), ("PhysikIII", "Physik III")]
# Joan's PDF-input runs (exam pages incl. figures given to multimodal models; open questions LLM-judged).
# Different input and grader -> shown next to ours for orientation, not as the same metric.
PDF_INPUT = {  # run name -> (MC %, open questions %)
    "GLM-5.3-Flash__effort-high": (96.3, 91.4),
    "Qwen3.8-27B__think-off": (93.8, 87.5),
}
SUBTITLE = "31 ETH D-PHYS exams · 827 exact-match items (MC, expressions, numbers) · questions only, no figures · no partial credit"


def save(fig, name: str) -> None:
    try:
        fig.savefig(OUT / name, dpi=200, bbox_inches="tight", pad_inches=0.15)
    except OSError:  # file open in PowerPoint / a viewer: skip instead of aborting the other figures
        print(f"  skipped {name}: file is locked (close it and rerun)")


def load():
    runs = json.loads((ROOT / "data" / "results" / "leaderboard.json").read_text(encoding="utf-8"))
    runs = [r for r in runs if r["run"] in LABELS]
    for r in runs:  # a few problems failed on endpoint errors -> mark, keep
        if not r.get("complete", True):
            LABELS[r["run"]] = LABELS[r["run"]] + "*"
    return sorted(runs, key=lambda r: r["overall"]["pct"])


def bars(runs):
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(runs) + 1.6))
    names = [LABELS[r["run"]] for r in runs]
    vals = [r["overall"]["pct"] for r in runs]
    colors = ["#1f77b4" if v == max(vals) else "#7fa7c9" for v in vals]
    ax.barh(names, vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(v + 0.8, i, f"{v:.1f} %", va="center", fontsize=10)
    ax.set_xlim(0, 100)
    ax.set_xlabel("exam points obtained on exact-match items (%)")
    ax.set_title("Open-weight models on ETH physics exams", loc="left", fontsize=13, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "leaderboard_bars.png")


def courses(runs):
    import numpy as np
    runs = list(reversed(runs))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(runs))
    w = 0.26
    for i, (key, label) in enumerate(COURSES):
        vals = [r["by_course"].get(key, {}).get("pct") or 0 for r in runs]
        ax.bar(x + (i - 1) * w, vals, w, label=label)
    ax.set_xticks(x, [LABELS[r["run"]] for r in runs], rotation=25, ha="right", fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_ylabel("exam points on exact-match items (%)")
    ax.set_title("Per course: mechanics/thermo (I), electrodynamics (II), optics/quantum/statistical (III)", loc="left", fontsize=11, fontweight="bold")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "leaderboard_courses.png")


def table(runs):
    runs = list(reversed(runs))
    cols = ["Model", "Points", "MC acc", "Expr acc", "Num acc", "Physik I", "Physik II", "Physik III",
            "PDF-in MC %", "PDF-in open %"]
    rows = []
    for r in runs:
        k, c, o = r["by_kind"], r["by_course"], r["overall"]
        pdf = PDF_INPUT.get(r["run"])
        rows.append([LABELS[r["run"]], f"{o['pct']:.1f} %", f"{k['choice']['acc']:.2f}", f"{k['expression']['acc']:.2f}",
                     f"{k['number']['acc']:.2f}"] + [f"{c[key]['pct']:.1f} %" for key, _ in COURSES]
                    + ([f"{pdf[0]:.1f}", f"{pdf[1]:.1f}"] if pdf else ["–", "–"]))
    fig, ax = plt.subplots(figsize=(13, 0.3 * len(rows) + 0.8))
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=cols, loc="upper center", cellLoc="center", colLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    t.scale(1, 1.45)
    for (i, j), cell in t.get_celld().items():
        cell.set_edgecolor("#dddddd")
        if i == 0:
            cell.set_text_props(fontweight="bold")
            cell.set_facecolor("#e8eef5")
        elif i == 1:
            cell.set_facecolor("#f3f7fb")
        if j == 0:
            cell.set_text_props(ha="left")
            cell.PAD = 0.02
        if j >= 8:
            cell.set_facecolor("#fbf3e6" if i > 0 else "#f3e2c4")
    t.auto_set_column_width(list(range(len(cols))))
    ax.set_title("Exact-match results on 31 ETH D-PHYS exams", loc="left", fontsize=12, fontweight="bold", pad=4)
    fig.tight_layout()
    save(fig, "leaderboard_table.png")


def pdf_vs_text(runs):
    """Text-only items (ours) vs PDF pages with figures (Joan) for the models that have both.
    'open' on our side = points % on expression + number items; on the PDF side = LLM-judged open questions."""
    import numpy as np
    sel = [r for r in runs if r["run"] in PDF_INPUT]
    if not sel:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(sel))
    w = 0.2
    series = []
    for r in sel:
        k = r["by_kind"]
        open_pts = k["expression"]["points"] + k["number"]["points"]
        open_got = k["expression"]["points_got"] + k["number"]["points_got"]
        series.append((100 * k["choice"]["acc"], PDF_INPUT[r["run"]][0], 100 * open_got / open_pts, PDF_INPUT[r["run"]][1]))
    labels = ["MC, text items", "MC, PDF pages", "open, text items (exact match)", "open, PDF pages (LLM judge)"]
    colors = ["#7fa7c9", "#1f77b4", "#f2b872", "#e07b00"]
    for i, (lab, col) in enumerate(zip(labels, colors)):
        vals = [sr[i] for sr in series]
        b = ax.bar(x + (i - 1.5) * w, vals, w, label=lab, color=col)
        ax.bar_label(b, fmt="%.0f", fontsize=9, padding=2)
    ax.set_xticks(x, [LABELS[r["run"]] for r in sel])
    ax.set_ylim(0, 105)
    ax.set_ylabel("% correct / % of points")
    ax.set_title("Text-only items vs. PDF pages as input", loc="left", fontsize=12, fontweight="bold")
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "pdf_vs_text.png")


def bars_with_pdf(runs, metric: str = "points"):
    """Leaderboard bars plus, for models that have them, the PDF-input MC result as a second bar.
    metric: 'points' (share of exam points on all exact-match items) or 'mc' (MC accuracy only)."""
    import numpy as np
    if metric == "mc":
        runs = sorted(runs, key=lambda r: -r["by_kind"]["choice"]["acc"])
    fig, ax = plt.subplots(figsize=(9.5, 0.65 * len(runs) + 1.6))
    y = np.arange(len(runs))
    h = 0.32
    names = [LABELS[r["run"]] for r in runs]
    vals = [100 * r["by_kind"]["choice"]["acc"] if metric == "mc" else r["overall"]["pct"] for r in runs]
    has_pdf = [r["run"] in PDF_INPUT for r in runs]
    off = [-h / 2 if hp else 0 for hp in has_pdf]  # centre the single bar when there is no PDF result
    ax.barh(y + off, vals, h, color="#1f77b4", label="text items, MC" if metric == "mc" else "text items, exact match")
    for yi, v, o in zip(y, vals, off):
        ax.text(v + 0.8, yi + o, f"{v:.1f} %", va="center", fontsize=9)
    mc = [PDF_INPUT[r["run"]][0] if r["run"] in PDF_INPUT else 0 for r in runs]
    ax.barh(y + h / 2, mc, h, color="#e07b00", label="PDF pages with figures, MC")
    for yi, v, hp in zip(y, mc, has_pdf):
        if hp:
            ax.text(v + 0.8, yi + h / 2, f"{v:.1f} %", va="center", fontsize=9)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("MC questions correct (%)" if metric == "mc" else "% of exam points (text items) · % correct (PDF pages, MC)")
    ax.set_title("Open-weight models on ETH physics exams" + (" (multiple choice)" if metric == "mc" else ""),
                 loc="left", fontsize=13, fontweight="bold")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "leaderboard_bars_pdf_mc.png" if metric == "mc" else "leaderboard_bars_pdf.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = load()
    bars(runs)
    bars_with_pdf(list(reversed(runs)))
    bars_with_pdf(list(reversed(runs)), metric="mc")
    courses(runs)
    table(runs)
    pdf_vs_text(runs)
    print("wrote", *(p.name for p in sorted(OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
