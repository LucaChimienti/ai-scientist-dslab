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


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        a = mc_answers(Path(arg))
        print(f"{arg}: {len(a)} answers")
        print(json.dumps(a, indent=1))
