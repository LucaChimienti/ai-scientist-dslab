"""Pipeline scheme (docs/pipeline_scheme.pdf): three landscape pages of boxes and arrows, one-line notes.

  python -X utf8 src/plot_pipeline_scheme.py [--png <dir>]   # writes docs/pipeline_scheme.pdf (+ PNG previews)
Numbers are typed in by hand from docs/dataset.md, docs/decisions.md and docs/grader.md; update them there first.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "pipeline_scheme.pdf"
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "cm"})

INK, GREY, NOTE = "#22252a", "#8a909a", "#5f6670"
C = {  # kind -> (fill, edge)
    "blue": ("#dce9f5", "#3d6fa6"), "orange": ("#fdebd3", "#b8650f"), "green": ("#e2efdc", "#3f7f3a"),
    "purple": ("#ece0f0", "#7b4a96"), "grey": ("#e9ecf0", "#5f6670"), "info": ("#f5f6f8", "#8a909a"),
    "teal": ("#d9efe9", "#1f7a6a"),
}
W, H = 130, 92  # drawing units; page is 13 x 9.2 in


def page():
    fig = plt.figure(figsize=(13, 9.2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    return fig, ax


def title(ax, text, subs=()):
    ax.text(4, 3.6, text, fontsize=19, weight="bold", color=INK, va="center")
    for i, s in enumerate(subs):
        ax.text(4, 7.6 + 2.6 * i, s, fontsize=10.5, color=NOTE, va="center")


def section(ax, y, text):
    ax.text(4, y, text, fontsize=13, weight="bold", color=INK, va="center")


def box(ax, x, y, w, h, kind, head=None, lines=(), fs=9.2, hfs=10.5, left=False, gap=2.15, head_dy=2.6, body_dy=None):
    fill, edge = C[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", fc=fill, ec=edge, lw=1.4))
    tx, ha = (x + 1.6, "left") if left else (x + w / 2, "center")
    if head:
        ax.text(tx, y + head_dy, head, fontsize=hfs, weight="bold", color=INK if kind in ("info", "grey") else edge,
                ha=ha, va="center")
    if body_dy is not None:
        y0 = y + body_dy
    elif head:
        y0 = y + head_dy + 2.9
    else:
        y0 = y + h / 2 - gap * (len(lines) - 1) / 2
    for i, l in enumerate(lines):
        ax.text(tx, y0 + gap * i, l, fontsize=fs, color=INK, ha=ha, va="center")


def note(ax, x, y, text, fs=8.6, ha="center", color=NOTE):
    ax.text(x, y, text, fontsize=fs, color=color, ha=ha, va="center")


def arrow(ax, x1, y1, x2, y2, color=GREY, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, color=color, lw=1.6,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def flow(ax, y, h, specs, x0=4, x1=126, gap=3.2):
    """Boxes in a row joined by arrows. specs: (kind, head, lines, caption)."""
    n = len(specs)
    w = (x1 - x0 - gap * (n - 1)) / n
    for i, (kind, head, lines, cap) in enumerate(specs):
        x = x0 + i * (w + gap)
        box(ax, x, y, w, h, kind, head, lines)
        if cap:
            note(ax, x + w / 2, y + h + 1.9, cap)
        if i:
            arrow(ax, x - gap + 0.3, y + h / 2, x - 0.3, y + h / 2)
    return w


def pill_rows(ax, x, y, rows, kind="orange", pw=9.5, dy=4.2, fs=9.2):
    edge = C[kind][1]
    for i, (k, v) in enumerate(rows):
        yy = y + i * dy
        ax.add_patch(FancyBboxPatch((x, yy - 1.3), pw, 2.6, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec=edge, lw=1.2))
        ax.text(x + pw / 2, yy, k, fontsize=8.8, weight="bold", color=edge, ha="center", va="center")
        ax.text(x + pw + 1.8, yy, v, fontsize=fs, color=INK, va="center")


def table(ax, x, y, cols, rows, dy=2.5, fs=9):
    for i, r in enumerate(rows):
        for cx, t in zip(cols, r):
            ax.text(x + cx, y + dy * i, t, fontsize=fs, color=INK, weight="bold" if i == 0 else "normal", va="center")


# ------------------------------------------------------------------------------------------------ page 1

def page_overview():
    fig, ax = page()
    title(ax, "D-PHYS Benchmark: ETH physics exams  →  open-model leaderboard",
          ["How far do open-weight LLMs get on real ETH physics exams?   Project #23, ETH Data Science Lab F2026.",
           "Every model call runs on the Swiss AI endpoint (open models, CSCS); solutions and rubrics never go to closed-model APIs."])

    section(ax, 17.5, "Overview: three stages, each one script with a config")
    flow(ax, 20.5, 12, [
        ("grey", "VMP exam archive", ["191 exams, 7 courses", "120 with official solution"], "exams.vmp.ethz.ch, PDFs"),
        ("orange", "1  Dataset v1  (A, B)", ["PDF → scored items", "94 exams, 634 problems"], "src/build_dataset.py"),
        ("blue", "2  Answering  (page 2)", ["8 open models", "questions only"], "src/answer_exams.py"),
        ("green", "3  Scoring  (pages 2, 3)", ["MC: exact match", "rest: rubric grader"], "score_answers.py, grade_answers.py"),
        ("purple", "Leaderboard", ["% of rubric points", "per course, type, source"], "data/results/"),
    ])

    section(ax, 40, "A   Dataset v1: every exam with an official solution, PDF  →  items")
    flow(ax, 43, 13.5, [
        ("grey", "exam + solution", ["two PDFs per exam", "from the VMP archive"], "120 exams selected"),
        ("blue", "pages → text", ["Gemma 4 31B vision", "Markdown + LaTeX"], "fallback Qwen 3.8; blank pages skipped"),
        ("blue", "pair problems", ["exam ↔ solution", "by title + points"], "not by number (v0 bug)"),
        ("orange", "structure", ["LLM, prompt t1.2", "strict JSON schema"], "gpt-oss → GLM 5.3 → DeepSeek"),
        ("orange", "validate", ["validate_items.py", "errors fed back"], "points add up, question from exam"),
        ("purple", "release", ["data/dataset/v1/", "+ zip, no PDFs"], "94 / 120 valid"),
    ], gap=2.8)

    section(ax, 64, "B   One item  (schema: src/item_schema.py)")
    y = 69
    x = 4
    for i, (k, hd, ls, w) in enumerate([("grey", "exam", ["course, year,", "language, points"], 12.5),
                                         ("blue", "problem", ["context,", "figure pages"], 12.5),
                                         ("blue", "part", ["question, type, options,", "points, depends_on"], 18.5)]):
        box(ax, x, y, w, 10, k, hd, ls, fs=8.8, head_dy=2.4, gap=2.0, body_dy=5.2)
        if i:
            arrow(ax, x - 2.7, y + 5, x - 0.3, y + 5)
        x += w + 3
    note(ax, 20.5, y + 12, "one exam → problems → parts (a, b, c, …)")
    box(ax, x, y - 2.5, 23, 6.8, "green", "gold answer", ["choice, expression, number, …"], fs=8.5, head_dy=2.0, body_dy=4.7)
    box(ax, x, y + 6.0, 23, 8.4, "green", "rubric steps", ["points, kind (method / result),", "source: given / generated"],
        fs=8.5, head_dy=2.0, gap=2.0, body_dy=4.6)
    arrow(ax, x - 2.7, y + 4, x - 0.3, y + 1)
    arrow(ax, x - 2.7, y + 6, x - 0.3, y + 10)
    note(ax, x + 11.5, y + 16.3, "MC part: the official key, all or nothing")

    box(ax, 83, 62, 43, 14, "info", "Dataset v1 in numbers", [
        "94 of 120 exams valid (16 print no points, 10 unresolved)",
        "634 problems, 2819 parts: 531 MC, 2288 free response",
        "parts by rubric source: given 1333, generated 1369, mixed 117",
        "42 % of all points come from given (official) steps"], left=True, fs=8.9, gap=2.2)
    box(ax, 83, 78.5, 43, 11.5, "info", "Rubric source of a step", [
        "given: its points are printed in the official solution",
        "generated: the model split the part's points (0.5 grid)",
        "guard: solution without any mark → all generated"], left=True, fs=8.9, gap=2.2)
    return fig


# ------------------------------------------------------------------------------------------------ page 2

def page_answer_score():
    fig, ax = page()
    title(ax, "Answering and Scoring  (stages 2 and 3)",
          ["One request per problem: the model answers all its parts in one reply.   max_tokens 32000 for every model, temperature 0.",
           "Input mode text (transcribed items); text+figures and pages (multimodal models only) come later, same items and grader."])

    section(ax, 17.5, "C   Answering: the model sees questions only  (src/answer_exams.py, prompt a1.1)")
    flow(ax, 21, 12.5, [
        ("blue", "problem", ["context + every part's", "question (+ MC options)"], "no solution, rubric or points"),
        ("orange", "model under test", ["one of 8 open models", "Swiss AI endpoint"], "list on the right"),
        ("blue", "reply", ["worked solution, then", "### FINAL ANSWERS"], "one line per part id"),
        ("purple", "answer record", ["final answer per part", "+ full reply text"], "runs/<model>/<exam>/problem_<id>"),
    ], x1=86)
    box(ax, 90, 19, 36, 18.5, "info", "8 models under test", [
        "Gemma 4 31B", "gpt-oss-120b (low)", "Nemotron 3 Super", "Apertus 1.5 70B"], left=True, fs=8.9, gap=2.4, body_dy=6)
    for i, t in enumerate(["Qwen 3.8 27B", "GLM 5.3 Flash (high)", "DeepSeek V4.1 Flash", "Kimi K2.7 (runs last)"]):
        ax.text(108, 25 + 2.4 * i, t, fontsize=8.9, color=INK, va="center")
    note(ax, 91.6, 35, "multimodal: all except gpt-oss, Nemotron", ha="left", fs=8.4)
    note(ax, 4, 40, "Cut-off reply (token budget, or Kimi's 600 s gateway limit): kept, marked as cut off, graded as it is.   "
                    "Truncation rate is reported per model.", ha="left")

    section(ax, 45.5, "D   Scoring: one score per part, then sums")
    box(ax, 4, 54.5, 15, 10.5, "blue", "part", ["model's answer"], head_dy=3.2, body_dy=6.8)
    box(ax, 26, 48.5, 30, 9.5, "green", "multiple choice", ["exact match with the official key"], head_dy=2.8, body_dy=6.3)
    box(ax, 26, 61.5, 30, 9.5, "green", "free response", ["rubric grader, 2 judges (page 3)"], head_dy=2.8, body_dy=6.3)
    arrow(ax, 19.3, 57.5, 25.7, 53.2)
    arrow(ax, 19.3, 62, 25.7, 66.2)
    note(ax, 41, 59.75, "src/score_answers.py   |   src/grade_answers.py", fs=8.2)
    box(ax, 63, 51.5, 30, 16, "purple", None, [
        r"$\mathrm{step}_s = \frac{1}{|J|}\sum_{j \in J} a_{j,s}$",
        r"$\mathrm{part} = \sum_{s} \mathrm{step}_s$",
        r"$\mathrm{score} = \sum \mathrm{awarded}\; / \sum \mathrm{points}$"], fs=12.5, gap=4.4)
    arrow(ax, 56.3, 53.2, 62.7, 56.5)
    arrow(ax, 56.3, 66.2, 62.7, 62.5)
    note(ax, 78, 69.6, r"$a_{j,s}$ = points judge $j$ gives step $s$;  MC part: 0 or all", fs=8.4)
    box(ax, 97, 47.5, 29, 23.5, "info", "Reported per model", [
        "% of points overall", "per course, year, language", "per question type, answer kind",
        "given rubrics only", "truncation, single-judge share", "→ ETH grade 1–6 (planned)"],
        left=True, fs=8.9, gap=2.6)

    section(ax, 76.5, "Judges of a free-response part: the first two whose family differs from the graded model")
    table(ax, 4, 80.5, (0, 19, 37), [("graded model", "given parts", "generated / mixed parts"),
                                     ("GLM 5.3 Flash", "DeepSeek + gpt-oss", "DeepSeek only"),
                                     ("DeepSeek V4.1 Flash", "GLM 5.3 + gpt-oss", "GLM 5.3 only"),
                                     ("all others", "DeepSeek + GLM 5.3", "DeepSeek + GLM 5.3")])
    note(ax, 66, 80.5, "gpt-oss judges only given parts: it wrote most generated rubrics.", ha="left")
    note(ax, 66, 83, "A part graded by a single judge is flagged in the results.", ha="left")
    note(ax, 66, 85.5, "Exact match on expression / number parts runs alongside, not counted:", ha="left")
    note(ax, 66, 88, "it is the check on the grader (page 3, F).", ha="left")
    return fig


# ------------------------------------------------------------------------------------------------ page 3

def page_grader():
    fig, ax = page()
    title(ax, "Rubric Grader: one judge call  (src/grade_answers.py, configs/grader_v1_1.json)",
          ["Text adaptation of Devos' command_line_scoring (EXAM_TOOLKIT_1.0.0): same prompt policy, manifest, output schema, validation.",
           "Changed: text instead of PDFs, chat/completions with a strict JSON schema instead of the Responses API, Swiss AI endpoint only."])

    section(ax, 17.5, "E   One call per (problem, judge), covering the parts this judge grades")
    box(ax, 4, 21, 22, 9.5, "green", "Document 1: rubric", ["context, questions, official", "solution, correct final answer"],
        fs=8.5, head_dy=2.3, gap=2.0, body_dy=5.2)
    box(ax, 4, 33, 22, 9.5, "blue", "Document 2: submission", ["the model's full reply", "(+ note if it was cut off)"],
        fs=8.5, head_dy=2.3, gap=2.0, body_dy=5.2)
    box(ax, 33, 21, 22, 21.5, "grey", "system prompt", ["Devos' template, reading", "rules adapted to a typed", "answer",
                                                        "+ manifest (below)", "+ exam notes: follow-", "through credit, numbers", "within ~2 % count"],
        fs=8.5, gap=2.05, body_dy=6.2)
    box(ax, 62, 25, 20, 13.5, "orange", "judge", ["DeepSeek V4.1 Flash,", "GLM 5.3 or gpt-oss-120b", "all think first, temp. 0"],
        fs=8.5, gap=2.1, body_dy=6.6)
    box(ax, 89, 25, 18, 13.5, "purple", "validate_result", ["Devos' check: one", "grade per item, names,", "maxima, score grid"],
        fs=8.5, gap=2.1, body_dy=6.6)
    box(ax, 113, 25, 13, 13.5, "green", "cache", ["grades/<judge>/", "<exam>/", "problem_<id>"], fs=8.2, gap=2.1, body_dy=6.6)
    arrow(ax, 26.3, 25.8, 32.7, 28)
    arrow(ax, 26.3, 37.8, 32.7, 35.5)
    arrow(ax, 55.3, 31.75, 61.7, 31.75)
    arrow(ax, 82.3, 31.75, 88.7, 31.75)
    arrow(ax, 107.3, 31.75, 112.7, 31.75)
    note(ax, 110, 29.8, "ok", fs=8.4)
    arrow(ax, 98, 38.8, 72, 38.8, color="#b8650f", rad=-0.35)
    note(ax, 85, 44.6, "invalid: error + manifest values fed back, up to 3 tries", color="#b8650f")

    section(ax, 50, "Manifest: one item per rubric step")
    ax.text(77, 50, "Judge output (strict JSON)", fontsize=13, weight="bold", color=INK, va="center")
    pill_rows(ax, 4, 54.5, [("label", "p.s1, p.s2, …   (MC part: p.mc)"), ("max", "the step's points (0-point steps skipped)"),
                            ("mode", "step 0.5 on the 0.5 grid, else continuous;  MC: {0, max} + key"),
                            ("depends", "steps of the parts in depends_on (follow-through)")], kind="orange", pw=9.5, dy=3.6)
    box(ax, 77, 52, 49, 14.5, "info", None, [
        '{ "grades": [ { "rubric_item", "rubric_name",',
        '                      "max_points", "awarded_points",',
        '                      "explanation" }, … ],',
        '  "human_review_recommended", "human_review_reason" }'], left=True, fs=9, gap=2.5)

    section(ax, 72, "F   Validation of g1.0 on 3 v0 runs (2832 calls), then g1.1")
    table(ax, 5, 76.5, (0, 16, 28), [("run", "exact match", "grader"), ("Gemma 4 31B", "59.5 %", "81.0 %"),
                                    ("gpt-oss-120b low", "50.1 %", "66.3 %"), ("Apertus 1.5 70B", "19.3 %", "29.1 %")], dy=2.6)
    note(ax, 5, 87.6, "Same ranking; higher with partial credit.", ha="left")
    pill_rows(ax, 47, 76.5, [("agree", "result step vs exact match 72–89 %, κ 0.41–0.61;  judge vs judge r 0.69–0.83"),
                             ("EM miss", "judge full, EM wrong: judge right in ~18 of 20 (units, vectors, equivalent forms)"),
                             ("GLM", "explanation says correct, score lower: score written before any reasoning"),
                             ("g1.1", "judges think first (GLM at low effort): GLM score-vs-explanation conflicts 33 → 8")], kind="green", pw=9.5, dy=3.4)
    return fig


def main() -> int:
    figs = [page_overview(), page_answer_score(), page_grader()]
    with PdfPages(OUT) as pdf:
        for f in figs:
            pdf.savefig(f)
    if "--png" in sys.argv:
        for i, f in enumerate(figs, 1):
            f.savefig(Path(sys.argv[sys.argv.index("--png") + 1]) / f"scheme_p{i}.png", dpi=90)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
