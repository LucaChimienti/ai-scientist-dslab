"""Pipeline schema, left to right, for a landscape page: python docs/figures/pipeline_schema_horizontal.py

Same content and style as pipeline_schema.py (top to bottom); writes pipeline_schema_horizontal.png next to
this script. Questions run along the top lane, solutions along the bottom one, and both meet in the score box.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

COLORS = {"gray": ("#5f646b", "#e8ebef"), "blue": ("#3b6ea5", "#dce7f3"), "green": ("#3f7f3a", "#e2efdc"),
          "purple": ("#7a4b94", "#ece0f0"), "red": ("#b5446e", "#f6e1e9")}
ARROW, TEXT, STEP = "#8a8f98", "#33373d", "#55595f"
MULTI, TEXTONLY = COLORS["red"][0], COLORS["blue"][0]
UNIT = 0.1  # inches per data unit on both axes, so text sizes can be converted to units
PT = 72 * UNIT  # points per data unit
X0, X1, Y0, Y1 = -6, 238, 14, 121
# Columns (x): source PDFs, split bar, then step / data alternating, score box last
C0, BAR, C1, C2, C3, C4, C5, C6, S = 10, 22, 54, 81, 107, 133, 160.5, 188, 222
MM, TO, QA = 102, 78, 90  # questions lane rows: multimodal, text-only, and the answering step between them
SOL, R1, R2 = 40, 49, 31  # solutions lane row and the two rubrics
W = 2.6  # route line width
ax = None  # set by render()


def data(x, y, title, fmt, color, w=20, extra="", title_size=12.5):
    """A data box: what it is (bold), its format (small pill) and an optional note; its height fits the text."""
    edge, face = COLORS[color]
    nt, ne = title.count("\n") + 1, extra.count("\n") + 1 if extra else 0
    th, eh = nt * title_size * 1.2 / PT, ne * 9.5 * 1.45 / PT
    block = th + 3.2 + (1.2 + eh if extra else 0)
    h = block + 3.4
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                linewidth=1.8, edgecolor=edge, facecolor=face, zorder=2))
    top = y + block / 2
    ax.text(x, top - th / 2, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=edge,
            linespacing=1.2, zorder=3)
    pill = top - th - 2.2
    ax.text(x, pill, fmt, ha="center", va="center", fontsize=9.5, color=TEXT, zorder=3,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=edge, linewidth=0.8))
    if extra:
        ax.text(x, pill - 2.2 - eh / 2, extra, ha="center", va="center", fontsize=9.5, color=TEXT, linespacing=1.45,
                zorder=3)


def step(x, y, title, body, w=22, h=None, color=STEP):
    """A step on an arrow: dashed box with a soft shadow; its height fits the text unless given."""
    th, bh = 11 * 1.2 / PT, (body.count("\n") + 1) * 9.5 * 1.45 / PT
    block = th + 1.0 + bh
    h = h or block + 3.2
    ax.add_patch(FancyBboxPatch((x - w / 2 + 0.6, y - h / 2 - 0.6), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                linewidth=0, facecolor="#00000018", zorder=3))
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                linewidth=1.4 if color == STEP else 2.0, edgecolor=color, facecolor="white",
                                linestyle=(0, (4, 2.5)), zorder=4))
    top = y + block / 2
    ax.text(x, top - th / 2, title, ha="center", va="center", fontsize=11, fontweight="bold", style="italic",
            color=color, zorder=5)
    ax.text(x, top - th - 1.0 - bh / 2, body, ha="center", va="center", fontsize=9.5, color=TEXT, linespacing=1.45,
            zorder=5)


def arrow(start, end, color=ARROW, width=1.8):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=16, linewidth=width, color=color,
                                 shrinkA=0, shrinkB=0, zorder=1))


def line(xs, ys, color=ARROW, width=1.8):
    ax.plot(xs, ys, color=color, linewidth=width, solid_joinstyle="round", solid_capstyle="round", zorder=1)


def tag(x, y, text, color):
    """A route label sitting on its arrow."""
    ax.text(x, y, text, ha="center", va="center", fontsize=10, fontweight="bold", color=color, zorder=5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=color, linewidth=1.2))


def lane(y0, y1, label, color, x1=202):
    edge, face = COLORS[color]
    ax.add_patch(FancyBboxPatch((-3, y0), x1 + 3, y1 - y0, boxstyle="round,pad=0,rounding_size=2", linewidth=1.2,
                                edgecolor=edge, facecolor=face, alpha=0.22, linestyle=(0, (5, 4)), zorder=0))
    ax.text((x1 - 3) / 2, y1 + 2.5, label, ha="center", va="center", fontsize=11.5, fontweight="bold", color=edge)


STRUCTURE = "split into exercises\n& questions\ngpt-oss-120b"
VISION = "Gemma 4 31B (vision)\nfallback Qwen 3.8 27B"
# Simple variant: page transcription and structure in one step, no intermediate transcript
TRANSCRIBE = "transcribe: Gemma 4 31B\nformat: gpt-oss-120b"
# Its columns (narrower boxes, shorter arrows), lane end and score box; boxes are SW (data) and 23-24 (steps) wide
SC0, SBAR, SC1, SC2, SC3, SC4, SX1, SS = 8, 19, 49.5, 73, 97, 121, 133, 146
SW = 18
SMM, STO, SQA = 91, 75, 83  # its rows, closer together than in the full version
SSOL, SR1, SR2 = 42, 50, 34
SY0, SY1 = 23, 103


def questions():
    """Exam -> two routes (multimodal on top, text-only below) -> answers."""
    lane(66, 113, "QUESTIONS", "blue")
    data(C0, QA, "Exam", "PDF", "gray", w=14)
    line([C0 + 7, BAR], [QA, QA])
    line([BAR, BAR], [QA, MM], MULTI, W)
    line([BAR, BAR], [QA, TO], TEXTONLY, W)
    arrow((BAR, MM), (C2 - 10, MM), MULTI, W)
    arrow((BAR, TO), (C2 - 10, TO), TEXTONLY, W)
    tag(BAR + 9, MM, "multimodal models", MULTI)
    tag(BAR + 9, TO, "text-only models", TEXTONLY)
    step(C1, MM, "structure", "pages per exercise\n+ cover & appendix", color=MULTI)
    step(C1, TO, "page transcription", VISION, color=TEXTONLY)
    data(C2, MM, "Exam pages", "PNG", "red")
    data(C2, TO, "Exam\ntranscript", "Markdown + LaTeX", "blue")
    arrow((C2 + 10, TO), (C4 - 10, TO), TEXTONLY)
    step(C3, TO, "structure", STRUCTURE, color=TEXTONLY)
    data(C4, TO, "Exam items", "JSON", "blue", extra="exercises · questions")
    # Both routes meet in the answering step
    arrow((C2 + 10, MM), (C5 - 12.5, MM), MULTI, W)
    arrow((C4 + 10, TO), (C5 - 12.5, TO), TEXTONLY, W)
    step(C5, QA, "answer per exercise", "model under test", w=25, h=MM - TO + 14)
    arrow((C5 + 12.5, QA), (C6 - 10, QA))
    data(C6, QA, "Answers", "JSON", "blue", extra="final answer\nper question")


def solutions():
    """Official solution -> reference solutions -> one rubric per judge."""
    lane(20, 57, "SOLUTIONS  ·  open models only", "green")
    data(C0, SOL, "Official\nsolution", "PDF", "gray")
    arrow((C0 + 10, SOL), (C2 - 10, SOL))
    step(C1, SOL, "page transcription", VISION)
    data(C2, SOL, "Solution\ntranscript", "Markdown + LaTeX", "green")
    arrow((C2 + 10, SOL), (C4 - 10, SOL))
    step(C3, SOL, "structure", STRUCTURE)
    data(C4, SOL, "Reference\nsolutions", "JSON", "green", extra="worked solution\n& gold answer")
    arrow((C4 + 10, SOL), (C5 - 13, SOL))
    step(C5, SOL, "derive own rubric", "Judge 1: GLM 5.3\nJudge 2: DeepSeek V4.1 Flash", w=26)
    arrow((C5 + 13, SOL + 3), (C6 - 10, R1))
    arrow((C5 + 13, SOL - 3), (C6 - 10, R2))
    data(C6, R1, "GLM rubric", "JSON", "green", extra="partial credit", title_size=11.5)
    data(C6, R2, "DeepSeek rubric", "JSON", "green", extra="partial credit", title_size=11.5)


def score(x=S, y=(QA + SOL) / 2):
    edge, face = COLORS["purple"]
    h = 34
    ax.add_patch(FancyBboxPatch((x - 13, y - h / 2), 26, h, boxstyle="round,pad=0,rounding_size=1.5", linewidth=2.2,
                                edgecolor=edge, facecolor=face, zorder=2))
    ax.text(x, y + 6.5, "Score the\nanswers", ha="center", va="center", fontsize=14, fontweight="bold", color=edge,
            linespacing=1.2, zorder=3)
    ax.text(x, y - 3.5, "each judge with\nits own rubric\n+ MC exact match\n(judge-free)\nto check the judges",
            ha="center", va="center", fontsize=10, color=TEXT, linespacing=1.45, zorder=3)


def links(source=C6, x=S, rows=(QA, SOL, R1, R2)):
    """Answers and both rubrics are blended in the score step."""
    qa, sol, r1, r2 = rows
    y = (qa + sol) / 2
    arrow((source + 10, qa), (x - 13, y + 11))
    arrow((source + 10, r1), (x - 13, y - 9))
    arrow((source + 10, r2), (x - 13, y - 14))


def simple_questions():
    """As questions(), with transcription and structuring in one step."""
    lane(SQA - 18, SQA + 17, "QUESTIONS", "blue", SX1)
    data(SC0, SQA, "Exam", "PDF", "gray", w=14)
    line([SC0 + 7, SBAR], [SQA, SQA])
    line([SBAR, SBAR], [SQA, SMM], MULTI, W)
    line([SBAR, SBAR], [SQA, STO], TEXTONLY, W)
    arrow((SBAR, SMM), (SC2 - SW / 2, SMM), MULTI, W)
    arrow((SBAR, STO), (SC2 - SW / 2, STO), TEXTONLY, W)
    tag(SBAR + 8.5, SMM, "multimodal models", MULTI)
    tag(SBAR + 8.5, STO, "text-only models", TEXTONLY)
    step(SC1, SMM, "structure", "pages per exercise\n+ cover & appendix", w=23, color=MULTI)
    step(SC1, STO, "transcribe & structure", TRANSCRIBE, w=23, color=TEXTONLY)
    data(SC2, SMM, "Exam pages", "PNG", "red", w=SW)
    data(SC2, STO, "Exam items", "JSON", "blue", w=SW, extra="exercises · questions")
    arrow((SC2 + SW / 2, SMM), (SC3 - 12, SMM), MULTI, W)
    arrow((SC2 + SW / 2, STO), (SC3 - 12, STO), TEXTONLY, W)
    step(SC3, SQA, "answer per exercise", "model under test", w=24, h=SMM - STO + 12)
    arrow((SC3 + 12, SQA), (SC4 - SW / 2, SQA))
    data(SC4, SQA, "Answers", "JSON", "blue", w=SW, extra="final answer\nper question")


def simple_solutions():
    """As solutions(), with transcription and structuring in one step."""
    lane(SSOL - 16.5, SSOL + 16.5, "SOLUTIONS  ·  open models only", "green", SX1)
    data(SC0, SSOL, "Official\nsolution", "PDF", "gray", w=14)
    arrow((SC0 + 7, SSOL), (SC2 - SW / 2, SSOL))
    step(SC1, SSOL, "transcribe & structure", TRANSCRIBE, w=23)
    data(SC2, SSOL, "Reference\nsolutions", "JSON", "green", w=SW, extra="worked solution\n& gold answer")
    arrow((SC2 + SW / 2, SSOL), (SC3 - 12, SSOL))
    step(SC3, SSOL, "derive own rubric", "Judge 1: GLM 5.3\nJudge 2: DeepSeek V4.1 Flash", w=24)
    arrow((SC3 + 12, SSOL + 3), (SC4 - SW / 2, SR1))
    arrow((SC3 + 12, SSOL - 3), (SC4 - SW / 2, SR2))
    data(SC4, SR1, "GLM rubric", "JSON", "green", w=SW, extra="partial credit", title_size=11.5)
    data(SC4, SR2, "DeepSeek rubric", "JSON", "green", w=SW, extra="partial credit", title_size=11.5)


def simple_score():
    """As score() and links(), narrower and without the MC exact match note."""
    edge, face = COLORS["purple"]
    y, h = (SQA + SSOL) / 2, 24
    ax.add_patch(FancyBboxPatch((SS - 10, y - h / 2), 20, h, boxstyle="round,pad=0,rounding_size=1.5", linewidth=2.2,
                                edgecolor=edge, facecolor=face, zorder=2))
    ax.text(SS, y + 3.5, "Score the\nanswers", ha="center", va="center", fontsize=14, fontweight="bold", color=edge,
            linespacing=1.2, zorder=3)
    ax.text(SS, y - 3.5, "each judge with\nits own rubric", ha="center", va="center", fontsize=10, color=TEXT,
            linespacing=1.45, zorder=3)
    arrow((SC4 + SW / 2, SQA), (SS - 10, y + 8))
    arrow((SC4 + SW / 2, SR1), (SS - 10, y - 6))
    arrow((SC4 + SW / 2, SR2), (SS - 10, y - 10))


def render(name, parts=(questions, solutions, score, links), x1=X1, y0=Y0, y1=Y1):
    global ax
    fig, ax = plt.subplots(figsize=((x1 - X0) * UNIT, (y1 - y0) * UNIT))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(X0, x1)
    ax.set_ylim(y0, y1)
    ax.axis("off")
    for part in parts:
        part()
    out = Path(__file__).with_name(name).with_suffix(".png")
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(out)


def render_simple():
    render("pipeline_schema_horizontal_simple", (simple_questions, simple_solutions, simple_score), x1=SS + 13,
           y0=SY0, y1=SY1)


if __name__ == "__main__":
    render("pipeline_schema_horizontal")
    render_simple()
