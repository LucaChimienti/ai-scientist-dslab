"""Deterministic extraction of multiple-choice gold answers from a typeset solution PDF.

In the official Physik I solutions the correct option is typeset in bold (Computer Modern
CMBX* fonts, or font flag bit 4). We read the font of each option line directly from the
PDF, which is exact and needs no model. For math-only options the bold is on the letter
("B.") only, so the letter span counts too.

Usage: python src/pdf_mc_answers.py data/raw/vmp/PhysikI/wq2npp8i.solution.pdf
Returns a dict {"1.2c": "B", ...} keyed like the item schema's part_id.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import fitz

SECTION = re.compile(r"^(\d+\.\d+)$")                 # "1.2" heading line
SUBQ = re.compile(r"^\(([a-z])\)\s*\(\d+(?:[.,]\d+)?\s*Punkte?\)")
OPTION = re.compile(r"^([A-D])\.")


def is_bold(span: dict) -> bool:
    return "CMBX" in span["font"] or "Bold" in span["font"] or bool(span["flags"] & 16)


def mc_answers(pdf: Path) -> dict[str, str]:
    doc = fitz.open(pdf)
    answers: dict[str, str] = {}
    section = sub = None
    for page in doc:
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = "".join(s["text"] for s in spans).strip()
                if m := SECTION.match(text):
                    section = m.group(1)
                    continue
                if m := SUBQ.match(text):
                    sub = m.group(1)
                    continue
                if (m := OPTION.match(text)) and section and sub:
                    if any(is_bold(s) for s in spans):
                        key = f"{section}{sub}"
                        if key in answers and answers[key] != m.group(1):
                            answers[key] = answers[key] + "?" + m.group(1)  # conflict: flag for review
                        else:
                            answers[key] = m.group(1)
    return answers


AMC_QUESTION = re.compile(r"^Question\s+(\d+)\b")
AMC_AMBIGUOUS = "seem to be ambiguous"


def amc_boxes(pdf: Path) -> dict[str, list[tuple[str, bool]]]:
    """Auto-multiple-choice sheets (Kern/Teilchen, 2026-11-14): every option has a square box (one column at the
    left margin, or a grid for figure options) and the solution fills the correct boxes black (the vision models
    misread them). The exam and solution PDFs draw the same boxes in the same places. Returns
    {question number: [(option text, filled), ...]} in reading order (rows top to bottom, left to right), without
    the closing "ambiguous" box."""
    out: dict[str, list[tuple[str, bool]]] = {}
    q = None
    for page in fitz.open(pdf):
        lines = []
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                text = "".join(s["text"] for s in line["spans"]).strip()
                if text:
                    lines.append((fitz.Rect(line["bbox"]), text))
        boxes: dict[tuple[int, int], tuple[fitz.Rect, bool]] = {}
        for d in page.get_drawings():
            r = d["rect"]
            if d.get("fill") is None or not (8 <= r.width <= 14) or abs(r.width - r.height) > 1 or r.y0 < 60:
                continue  # y < 60: the student-number grid at the top of every page
            key = (round(r.x0), round(r.y0))  # a filled box may be drawn twice (white, then black)
            boxes[key] = (r, boxes.get(key, (r, False))[1] or max(d["fill"]) < 0.5)
        # a header starts its question; AMC repeats "Question N" right after the question's last box, harmless here
        events = [(r.y0, 0, 0.0, text) for r, text in lines if AMC_QUESTION.match(text)]
        events += [(round(r.y0 / 4), 1, r.x0, (r, filled)) for r, filled in boxes.values()]  # same row: left to right
        events = [(y * 4 if kind else y, kind, x, what) for y, kind, x, what in events]
        for _, kind, _, what in sorted(events, key=lambda e: (e[0], e[1], e[2])):
            if kind == 0:
                q = AMC_QUESTION.match(what).group(1)
                continue
            r, filled = what
            text = " ".join(t for lr, t in sorted(lines, key=lambda l: l[0].x0)
                            if lr.x0 >= r.x1 - 1 and lr.y0 < r.y1 and lr.y1 > r.y0)
            if q is not None and AMC_AMBIGUOUS not in text:
                out.setdefault(q, []).append((text, filled))
    return out


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        a = mc_answers(Path(arg))
        print(f"{arg}: {len(a)} answers")
        print(json.dumps(a, indent=1))
