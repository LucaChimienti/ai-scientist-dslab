"""Pipeline schema for slides: python docs/figures/pipeline_schema.py

Writes, next to this script, the full schema (pipeline_schema.png) and its three parts on their own
(pipeline_schema_1_questions, _2_solutions, _3_score). Solid boxes are data (what it is + its format); dashed
shadowed boxes on the arrows are the steps between them.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.transforms import Bbox

# Palette of docs/pipeline_scheme.pdf: (edge/title, face); red marks the multimodal route
COLORS = {"gray": ("#5f646b", "#e8ebef"), "blue": ("#3b6ea5", "#dce7f3"), "green": ("#3f7f3a", "#e2efdc"),
          "purple": ("#7a4b94", "#ece0f0"), "red": ("#b5446e", "#f6e1e9")}
ARROW, TEXT, STEP = "#8a8f98", "#33373d", "#55595f"
MULTI, TEXTONLY = COLORS["red"][0], COLORS["blue"][0]
M, L, Q = 11, 43, 27  # questions side: multimodal column, text-only column, their middle
R, R1, R2 = 100, 88.5, 111.5  # solutions column and the two rubrics
B = 62  # score box
W = 2.6  # route line width
ax = None  # set by render()


def data(x, y, title, fmt, color, w=26, h=8, extra="", title_size=12.5):
    """A data box: what it is (bold) and its format (small)."""
    edge, face = COLORS[color]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                linewidth=1.8, edgecolor=edge, facecolor=face, zorder=2))
    top = y + h / 2 - 2.6
    ax.text(x, top, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=edge, zorder=3)
    ax.text(x, top - 3.2, fmt, ha="center", va="center", fontsize=9.5, color=TEXT, zorder=3,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=edge, linewidth=0.8))
    if extra:
        ax.text(x, top - 6.4, extra, ha="center", va="center", fontsize=9.5, color=TEXT, zorder=3)


def step(x, y, title, body, w=34, h=9, color=STEP):
    """A step on an arrow: dashed box with a soft shadow."""
    ax.add_patch(FancyBboxPatch((x - w / 2 + 0.6, y - h / 2 - 0.6), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                linewidth=0, facecolor="#00000018", zorder=3))
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                linewidth=1.4 if color == STEP else 2.0, edgecolor=color, facecolor="white",
                                linestyle=(0, (4, 2.5)), zorder=4))
    top = y + h / 2 - 2.4
    ax.text(x, top, title, ha="center", va="center", fontsize=11, fontweight="bold", style="italic", color=color,
            zorder=5)
    ax.text(x, (top - 1.6 + y - h / 2 + 0.8) / 2, body, ha="center", va="center", fontsize=9.5, color=TEXT,
            linespacing=1.45, zorder=5)


def arrow(start, end, color=ARROW, width=1.8):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=16, linewidth=width, color=color,
                                 shrinkA=0, shrinkB=0, zorder=1))


def line(xs, ys, color=ARROW, width=1.8):
    ax.plot(xs, ys, color=color, linewidth=width, solid_joinstyle="round", solid_capstyle="round", zorder=1)


def tag(x, y, text, color):
    """A route label sitting on its arrow."""
    ax.text(x, y, text, ha="center", va="center", fontsize=10, fontweight="bold", color=color, zorder=5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=color, linewidth=1.2))


def lane(x0, x1, label, color):
    edge, face = COLORS[color]
    ax.add_patch(FancyBboxPatch((x0, 44), x1 - x0, 112, boxstyle="round,pad=0,rounding_size=2", linewidth=1.2,
                                edgecolor=edge, facecolor=face, alpha=0.22, linestyle=(0, (5, 4)), zorder=0))
    ax.text((x0 + x1) / 2, 158.5, label, ha="center", va="center", fontsize=11.5, fontweight="bold", color=edge)


# Structuring, drawn per column (in the code one call reads an exercise's exam and solution text together)
STRUCTURE = "split into exercises & questions\ngpt-oss-120b"
VISION = "Gemma 4 31B (vision)\nfallback Qwen 3.8 27B"


def questions():
    """Exam -> two routes (multimodal, text-only) -> answers."""
    lane(-3, 60, "QUESTIONS", "blue")
    data(Q, 151, "Exam", "PDF", "gray")
    line([Q, Q], [147, 145.5])
    line([Q, M], [145.5, 145.5], MULTI, W)
    line([Q, L], [145.5, 145.5], TEXTONLY, W)
    arrow((M, 145.5), (M, 125), MULTI, W)
    arrow((L, 145.5), (L, 125), TEXTONLY, W)
    tag(M, 142.2, "multimodal models", MULTI)
    tag(L, 142.2, "text-only models", TEXTONLY)
    step(M, 133.5, "structure", "pages per exercise\n+ cover & appendix", w=21, h=11, color=MULTI)
    step(L, 133.5, "page transcription", VISION, w=29, h=11, color=TEXTONLY)
    data(M, 121, "Exam pages", "PNG", "red", w=20)
    data(L, 121, "Exam transcript", "Markdown + LaTeX", "blue")
    arrow((L, 117), (L, 95.5), TEXTONLY)
    step(L, 106.5, "structure", STRUCTURE, w=32, h=11, color=TEXTONLY)
    data(L, 90, "Exam items", "JSON", "blue", w=30, h=11, extra="exercises · questions")
    # Both routes meet in the answering step
    arrow((M, 117), (M, 75.5), MULTI, W)
    arrow((L, 84.5), (L, 75.5), TEXTONLY, W)
    step(Q, 71, "answer per exercise", "model under test", w=46, h=9)
    arrow((Q, 66.5), (Q, 57.5))
    data(Q, 52, "Answers", "JSON", "blue", h=11, extra="final answer per question")


def solutions():
    """Official solution -> reference solutions -> one rubric per judge."""
    lane(74, 126, "SOLUTIONS  ·  open models only", "green")
    data(R, 151, "Official solution", "PDF", "gray")
    arrow((R, 147), (R, 125))
    step(R, 133.5, "page transcription", VISION, w=29, h=11)
    data(R, 121, "Solution transcript", "Markdown + LaTeX", "green")
    arrow((R, 117), (R, 95.5))
    step(R, 106.5, "structure", STRUCTURE, w=32, h=11)
    data(R, 90, "Reference solutions", "JSON", "green", w=35, h=11, extra="worked solution · gold answer")
    arrow((R, 84.5), (R, 71))
    step(R, 71, "derive own rubric", "Judge 1: GLM 5.3\nJudge 2: DeepSeek V4.1 Flash", w=40, h=11)
    arrow((R - 6, 65.5), (R1, 57.5))
    arrow((R + 6, 65.5), (R2, 57.5))
    data(R1, 52, "GLM rubric", "JSON", "green", w=22, h=11, extra="partial credit", title_size=11.5)
    data(R2, 52, "DeepSeek rubric", "JSON", "green", w=22, h=11, extra="partial credit", title_size=11.5)


def score():
    edge, face = COLORS["purple"]
    ax.add_patch(FancyBboxPatch((B - 37, 27.5), 74, 13, boxstyle="round,pad=0,rounding_size=1.5", linewidth=2.2,
                                edgecolor=edge, facecolor=face, zorder=2))
    ax.text(B, 36.6, "Score the answers", ha="center", va="center", fontsize=14, fontweight="bold", color=edge,
            zorder=3)
    ax.text(B, 31.4, "each judge with its own rubric\n+ MC exact match (judge-free) to check the judges",
            ha="center", va="center", fontsize=10, color=TEXT, linespacing=1.45, zorder=3)


def links():
    """Answers and both rubrics are blended in the score step."""
    arrow((Q, 46.5), (B - 14, 40.5))
    arrow((R1, 46.5), (B + 12, 40.5))
    arrow((R2, 46.5), (B + 20, 40.5))


def render(name, parts, crop=False):
    """crop=False keeps the full canvas, so build-up frames line up exactly on top of each other."""
    global ax
    fig, ax = plt.subplots(figsize=(13.5, 12.8))  # same scale for every part
    ax.set_xlim(-6, 129)
    ax.set_ylim(25, 161)
    ax.axis("off")
    for part in parts:
        part()
    bbox = "tight"
    if crop:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        drawn = Bbox.union([a.get_window_extent(renderer) for a in [*ax.patches, *ax.texts, *ax.lines]])
        bbox = drawn.transformed(fig.dpi_scale_trans.inverted()).padded(0.15)
    out = Path(__file__).with_name(name)
    fig.savefig(out.with_suffix(".png"), dpi=220, bbox_inches=bbox, facecolor="white")
    plt.close(fig)
    print(out.with_suffix(".png"))


render("pipeline_schema", [questions, solutions, score, links])
# The three parts on their own, cropped to their content
render("pipeline_schema_1_questions", [questions], crop=True)
render("pipeline_schema_2_solutions", [solutions], crop=True)
render("pipeline_schema_3_score", [score], crop=True)
# Build-up frames on the full canvas: questions, + solutions, + score (the last one is the full schema)
render("pipeline_schema_build_1", [questions])
render("pipeline_schema_build_2", [questions, solutions])
