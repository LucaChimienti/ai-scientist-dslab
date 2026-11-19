"""Transcribe one exam + official solution PDF pair into machine-readable items.

Stage 1 (vision, Gemma 4): every page -> faithful Markdown with LaTeX, point marks kept.
Stage 2 (text, GLM 5.3): exam.md + solution.md -> items.json following src/item_schema.py.
Everything stays in data/items/<course>/<stem>/ (git-ignored). Only open models are used,
so sending the solution is allowed.

Usage:
  python src/transcribe_exam.py --course PhysikI --exam wq2npp8i
  python src/transcribe_exam.py --course PhysikI --exam wq2npp8i --stage 1     # pages only
  python src/transcribe_exam.py --course PhysikI --exam wq2npp8i --stage 2 --force
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from typing import Optional

import fitz  # pymupdf
from pydantic import BaseModel, Field, ValidationError, model_validator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from item_schema import ExamItems, Problem  # noqa: E402
from pdf_mc_answers import AMC_AMBIGUOUS, amc_boxes, mc_answers  # noqa: E402
from swissai import MODELS, chat, image_part  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "vmp"
ITEMS = ROOT / "data" / "items"

PROMPT_VERSION = "t1.2"  # t1.1: explicit ⟦P x⟧ notation for grading marks (red/bold) vs equation numbers
# t1.2: rubric steps carry source given|generated; parts without marks get a generated step split

PAGE_PROMPT = """You are transcribing one page of an ETH Zurich physics exam document into Markdown.
Transcribe EVERYTHING on the page faithfully and completely. Rules:
- Keep the original language. Do not translate, summarise, solve, correct or add anything.
- All mathematics in LaTeX: inline $...$, displayed $$...$$. Reproduce every equation exactly.
- Keep problem headings like "Aufgabe 3: Der Weltraumlift (9 Punkte)" and sub-question labels like
  "(b) (1 Punkt)" exactly as printed, each on its own line.
- Keep every point annotation exactly where it appears, e.g. "(2 Punkte)", "[0.5 Punkte]".
- GRADING MARKS in solution documents: small numbers after a step such as "(1)", "(1/2)", "(0.5)",
  "[0.5 Punkte]", often printed in RED or bold, state the points awarded for that step. Write every
  such mark as "⟦P 1⟧", "⟦P 1/2⟧", "⟦P 0.5⟧" at the same place, so they are never confused with
  equation numbers like "(3)" at the right margin (keep those as plain "(3)"). If a mark is red,
  it is a grading mark.
- Keep words like "Solution:", "Lösung:", "Hinweis:" that structure the page.
- Tables (answer grids, points tables) as Markdown tables. For a filled-in MC answer grid, write
  the marked letter for each item. If an MC option is highlighted/bold/boxed as the correct one,
  append " **[correct]**" to that option line.
- For every figure, sketch or diagram insert a line "[FIGURE: <one-sentence description including labels>]".
- Ignore page numbers, headers/footers, and the "SYNTHETIC" or similar watermarks.
- If something is illegible write [illegible].
Output only the Markdown, no commentary."""

STRUCTURE_PROMPT = """You convert an ETH physics exam and its official solution (both already transcribed to
Markdown) into a strict JSON structure for a benchmark. Follow the JSON schema below exactly.

Guidance:
- One Problem per "Aufgabe". One Part per independently scored sub-question: each MC item
  (e.g. 1.1 (a)) is its own Part of type multiple_choice with points 1 unless stated otherwise;
  each lettered sub-question of a free-response problem is a Part.
- True/false blocks (each statement marked "wahr (W)/falsch (F)", "richtig/falsch", "true/false"): EVERY
  statement is its own multiple_choice Part with options {"W": "wahr", "F": "falsch"} (or the printed
  letters, e.g. {"T": "true", "F": "false"}), gold the single correct letter, and the points per statement
  as printed (e.g. "1 Punkt für jedes richtig gesetzte Kreuz" -> 1 point each). Never pack several
  statements into one Part.
- part_id: MC "1.1a", "1.2c" ...; free response "2a", "3b" ... problem_id: "1", "2" ...
- question: verbatim text of the sub-question (Markdown+LaTeX). context: the shared problem
  statement that precedes the sub-questions (verbatim). Do not paraphrase.
- points: exactly as printed on the exam. The Parts of a Problem must sum to the Problem points
  and the Problems to total_points (from the cover table). A block heading such as "Aufgaben (je 12
  Punkte)" or "(12 points each)" gives EACH problem/question in that block those points.
- gold_answer: for MC the correct letter (from the solution). For a computed result, kind
  "expression" with value = LaTeX of the final result only (no "r_S ="), symbol = the quantity;
  if the question is numeric use kind "number" with value and unit. If the sub-question asks for
  an explanation, a sketch, a name, or a qualitative statement, kind "none" and explain in note.
  If a part has several asked quantities, put the main/last one in value and list the others in note.
- reference_solution: the official solution text for that part, verbatim, point marks removed.
- rubric: one step per grading mark in the official solution, in order. Grading marks appear as
  "⟦P 1⟧", "⟦P 1/2⟧", "[0.5 Punkte]", "(1 Punkt)" next to a step, or similar; plain "(1)", "(2)" at the
  right margin of an equation are equation numbers, NOT points. description = the step that earns it;
  points = the mark's value; kind = result for the step that states the final answer, method for
  derivation steps, other for explanations/sketches; source = "given".
  If the solution has NO step marks for a part (only the sub-question total), or its marks cover only
  some of the points, YOU split the missing points into steps that follow the official solution: method
  steps for the key derivation steps and one result step for the final answer, in multiples of 0.5
  points (a part worth 1 point or less may be a single result step), each with source = "generated".
  Never label a step "given" unless its points are printed next to that step in the official solution.
  MC parts: one step with all the points, kind result, source = "given".
  The rubric points of a Part must sum to the Part's points.
- depends_on: earlier part_ids whose results are explicitly or obviously used.
- figure_pages: EXAM page numbers (from the <!-- page N --> markers in the EXAM transcript) where a
  needed figure is; never solution page numbers.
- language: "de" or "en" (or "mixed").
- NEVER abbreviate or elide text with "..." or similar: every question, context, reference_solution
  and rubric description must be the complete verbatim text, even if long or repetitive.
- gold_answer kinds: "expression" = ONE closed-form result, LaTeX WITHOUT "=" (no "x = ...", no
  chains; alternative/intermediate forms go into note). "equation" = the asked result is an
  equation (equation of motion, a relation). "system" = several results asked at once (x_1(t) and
  x_2(t); F_H and a), LaTeX separated by ";". "number" = numeric value + unit. "none" = qualitative.
Output ONLY the JSON object, no Markdown fences, no commentary."""


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


DOT_LEADER = re.compile(r"[.…\s]{10,}")


def drop_dot_leaders(page: fitz.Page) -> int:
    """Remove dotted answer lines ("........") from the page's text layer before rendering. Gemma and Qwen
    copy the dots until max_tokens and never reach the next question (Kern/Teilchen MC exams, 2026-11-14).
    Only dot-only text spans are removed; nothing is painted over, images and line art stay."""
    n = 0
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                if DOT_LEADER.fullmatch(span["text"]) and span["text"].strip():
                    page.add_redact_annot(fitz.Rect(span["bbox"]), fill=None)
                    n += 1
    if n:
        page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE)
    return n


def render_pages(pdf: Path, out_dir: Path, prefix: str, dpi: int) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf)
    paths = []
    for i, page in enumerate(doc, 1):
        p = out_dir / f"{prefix}_p{i:02d}.png"
        if not p.exists():
            drop_dot_leaders(page)
            page.get_pixmap(dpi=dpi).save(p)
        paths.append(p)
    return paths


def looks_degenerate(text: str) -> bool:
    """Repetition loop detector: a page transcript should never be mostly one repeated token."""
    if re.search(r"(.)\1{199}", text):  # e.g. dotted answer lines copied dot by dot: one "word"
        return True
    words = text.split()
    if len(words) < 200:
        return False
    unique_ratio = len(set(words)) / len(words)
    longest_run = max_run = 1
    for a, b in zip(words, words[1:]):
        longest_run = longest_run + 1 if a == b else 1
        max_run = max(max_run, longest_run)
    return unique_ratio < 0.15 or max_run > 40


BLANK_MARKER = "[BLANK PAGE]"
VISION_FALLBACK = "SwissAI-Research/Qwen/Qwen3.8-27B"  # reads exam pages well (image test 2026-10-17)


def is_blank(png: Path, max_dark: float = 0.0005) -> bool:
    """A page with (almost) no ink. On blank pages the vision model invents content (it reproduced the
    example problem from PAGE_PROMPT, with point marks), so blank pages are never sent to it."""
    pix = fitz.Pixmap(str(png))
    if pix.n > 1:
        pix = fitz.Pixmap(fitz.csGRAY, pix)
    pix.shrink(1)  # half resolution is plenty to count ink
    s = pix.samples
    dark = sum(1 for b in s if b < 200)
    return dark / max(1, len(s)) < max_dark


def transcribe_page(png: Path, md_path: Path, force: bool) -> dict:
    if md_path.exists() and not force:
        return {"page": png.name, "cached": True}
    if is_blank(png):
        md_path.write_text(BLANK_MARKER, encoding="utf-8")
        return {"page": png.name, "cached": False, "blank": True, "out": 0, "s": 0}
    content = [image_part(png.read_bytes()), {"type": "text", "text": PAGE_PROMPT}]
    # Gemma twice; if it keeps looping (repetition), the fallback vision model reads the page.
    tries = [(MODELS["vision"], 6000, 0.0, {}), (MODELS["vision"], 3000, 0.3, {}),
             (VISION_FALLBACK, 6000, 0.0, {"thinking": False})]
    for attempt, (model, max_tokens, temperature, kw) in enumerate(tries):
        reply = chat(model, [{"role": "user", "content": content}], max_tokens=max_tokens,
                     temperature=temperature, timeout=240, **kw)
        text = re.sub(r"^```(?:markdown)?\s*|\s*```$", "", reply.text.strip())  # strip fences if any
        if not looks_degenerate(text):
            break
        print(f"    {png.name}: degenerate output (repetition) from {model.split('/')[-1]}, retry {attempt + 1}")
    else:
        text = f"[TRANSCRIPTION FAILED: repetition loop on {png.name}]"
    md_path.write_text(text, encoding="utf-8")
    return {"page": png.name, "cached": False, "in": reply.input_tokens, "out": reply.output_tokens, "s": reply.seconds,
            "model": model, "degenerate": text.startswith("[TRANSCRIPTION FAILED")}


def stage1(pdf: Path, out: Path, prefix: str, dpi: int, workers: int, force: bool) -> tuple[Path, list[dict]]:
    pngs = render_pages(pdf, out / "pages", prefix, dpi)
    md_dir = out / "pages_md"
    md_dir.mkdir(exist_ok=True)
    jobs = [(png, md_dir / (png.stem + ".md")) for png in pngs]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        stats = list(ex.map(lambda j: transcribe_page(j[0], j[1], force), jobs))
    for s in stats:
        print(f"  {prefix} {s['page']}: " + ("cached" if s.get("cached") else f"{s['out']} tok, {s['s']} s"))
    combined = out / f"{prefix}.md"
    parts, n_clean = [], 0
    for i, (_, md) in enumerate(jobs, 1):
        text, n = clean_transcript(md.read_text(encoding="utf-8").strip())
        n_clean += n
        parts.append(f"<!-- page {i} -->\n{text}\n")
    combined.write_text("\n".join(parts), encoding="utf-8")
    stats.append({"page": "all", "cleaned_artifacts": n_clean})
    return combined, stats


# Recurring Gemma artifact: a word, a stray capital S/C, then the same word again ("gegebenS gegeben",
# "\nuS \nu"), and a stray {S} argument in "\frac{a}{S}{b}". Cleaned when pages are combined; the
# page cache keeps the raw model output.
STUTTER = re.compile(r"(\\?[^\W\d_]{2,})[SC] \1(?![^\W\d_])")
FRAC_STRAY = re.compile(r"(\\frac\{[^{}]*\})\{[SC]\}(?=\{)")


def clean_transcript(text: str) -> tuple[str, int]:
    text, n1 = STUTTER.subn(r"\1", text)
    text, n2 = FRAC_STRAY.subn(r"\1", text)
    return text, n1 + n2


PROBLEM_HEADING = re.compile(r"^\W*Aufgabe\s+(\d+)\s*[:.]", re.I | re.M)


class TocEntry(BaseModel):
    problem_id: str = Field(description="short id: '1', '2', ... or the exam's own label like 'O1', 'S2'")
    heading: str = Field(description="the COMPLETE heading line of this top-level problem, copied verbatim from "
                                     "the transcript (including any '#', '**', numbering and points)")
    points: Optional[float] = Field(None, description="total points of the problem if printed in the heading or cover table")


class Toc(BaseModel):
    problems: list[TocEntry]

    @model_validator(mode="after")
    def _unique(self):
        ids = [p.problem_id for p in self.problems]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            raise ValueError(f"problem_id must be unique within the exam; duplicates: {dup}. Use the exam's own "
                             "section labels (e.g. 'O1', 'S1', 'Q1' or 'A1', 'B2') to disambiguate.")
        return self


TOC_PROMPT = """You are given the Markdown transcript of an exam document (exam or its official solution).
List its TOP-LEVEL problems ("Aufgabe", "Problem", "Exercise", "Question", or labelled sections like
"O1", "S2"), in document order. Multiple-choice blocks count as ONE problem (their sub-items 1.1, 1.2
are not top-level). Skip cover pages, instructions, formula sheets and answer grids.
If the document contains the same problems twice in two languages (e.g. an English and a German version),
list ONLY the version that comes first; never list a translated copy.
Section headings that only group problems (e.g. "# 3 Quantum" followed by "3.1 Square Well", "3.2 ...") are
NOT problems: list the numbered problems inside them instead.
For each problem give its id (UNIQUE within the exam: if the exam has sections with their own
numbering, use labels like "O1", "S1", "Q1" or "A1", "B1"), its total points if known, and the heading
line copied VERBATIM (exactly as the line appears, so it can be found by string search).
Return JSON: {"problems": [...]}."""


def find_heading_by_words(md: str, heading: str) -> int:
    """Offset of the first line that starts with the heading's first word and contains its first three
    words (LaTeX commands and unicode escapes ignored); -1 if none."""
    words = re.findall(r"[^\W\d_]{3,}", re.sub(r"\\u[0-9a-fA-F]{4}|\\[a-zA-Z]+", " ", heading))[:3]
    if not words:
        return -1
    pos = 0
    for line in md.splitlines(keepends=True):
        if words[0] in line[: 40 + len(words[0])] and all(w in line for w in words):
            return pos
        pos += len(line)
    return -1


AMC_QUESTION_LINE = re.compile(r"(?m)^\W{0,4}Question\s+(\d+)\b.*$")


def amc_toc(md: str) -> Toc | None:
    """Auto-multiple-choice sheets head every question "Question N" (MC and open ones alike); the table-of-contents
    model skipped and renumbered them (Kern/Teilchen FS21, 2026-11-14), so the split is deterministic there: the
    first "Question N" line per N, in increasing order."""
    if AMC_AMBIGUOUS not in md:
        return None
    entries, seen = [], set()
    for m in AMC_QUESTION_LINE.finditer(md):
        if m.group(1) not in seen:
            seen.add(m.group(1))
            entries.append(TocEntry(problem_id=f"Q{m.group(1)}", heading=m.group(0).strip()))
    nums = [int(e.problem_id[1:]) for e in entries]
    return Toc(problems=entries) if len(entries) >= 5 and nums == sorted(nums) else None


def split_problems(md: str, out: Path, tag: str) -> tuple[str, dict[str, str]]:
    """Split a transcript into top-level problems. The table of contents (verbatim heading lines) comes
    from a small model call; the text is cut at those lines. Falls back to 'Aufgabe N:' regex."""
    cache = out / f"toc_{tag}.json"
    if cache.exists():
        toc = Toc.model_validate_json(cache.read_text(encoding="utf-8"))
    elif (toc := amc_toc(md)) is not None:
        cache.write_text(toc.model_dump_json(indent=1), encoding="utf-8")
    else:
        toc, _ = ask_json(Toc, TOC_PROMPT, f"===== TRANSCRIPT ({tag}) =====\n{md}", out, f"toc_{tag}", 3000)
        cache.write_text(toc.model_dump_json(indent=1), encoding="utf-8")
    positions = []
    for e in toc.problems:
        h = e.heading.strip()
        idx = md.find(h)
        if idx < 0:  # tolerate small transcription differences: match on the first 25 chars after markup
            core = re.sub(r"^[#*\s]+", "", h)[:25]
            idx = md.find(core) if core else -1
        if idx < 0:  # the model did not copy verbatim (e.g. "∑" for "\sum"): match on the heading's words
            idx = find_heading_by_words(md, h)
        if idx < 0:
            print(f"  {tag}: heading not found for problem {e.problem_id}: {h[:60]!r}")
            continue
        idx = md.rfind("\n", 0, idx) + 1  # start of that line
        positions.append((idx, e.problem_id))
    positions.sort()
    if not positions:
        hits = list(PROBLEM_HEADING.finditer(md))
        positions = [(h.start(), h.group(1)) for h in hits]
        if not positions:
            return md, {}
    front = md[: positions[0][0]]
    chunks: dict[str, str] = {}
    carry = ""
    for i, (start, pid) in enumerate(positions):
        end = positions[i + 1][0] if i + 1 < len(positions) else len(md)
        text = carry + md[start:end]
        body = text.split("\n", 1)[1] if "\n" in text else ""
        if i + 1 < len(positions) and len(re.sub(r"\s", "", body)) < 80:
            carry = text  # a section heading that only groups the next problems ("# 3 Quantum"): context, not a problem
            continue
        carry = ""
        chunks[pid] = chunks.get(pid, "") + text
    return front, chunks


def _title(heading: str) -> str:
    """'# S 2 Magnetfeld einer rotierenden Kugel (19 Punkte)' -> 'magnetfeld einer rotierenden kugel'."""
    h = re.sub(r"\([^)]*(?:Punkt|Pkt|point|pts)[^)]*\)", " ", heading, flags=re.I)
    h = re.sub(r"^[\W_]*(?:(?i:aufgabe|problem|exercise|question|teil)\s*)?(?:[A-Z]\s*)?\d*\s*[.:)]*", " ", h)
    return re.sub(r"[^a-zäöüß]+", " ", h.lower()).strip()


def _points(e: TocEntry) -> float | None:
    if e.points is not None:
        return e.points
    m = re.search(r"(\d+(?:[.,]5)?)\s*(?:Punkte?|Pkt|points?|pts|P)\b", e.heading, re.I)
    return float(m.group(1).replace(",", ".")) if m else None


def add_missing_exam_problems(exam_md: str, exam_toc_path: Path, sol_toc_path: Path) -> list[str]:
    """The exam TOC sometimes skips a problem (e.g. "C1 Concept Questions") that the solution TOC lists.
    A solution problem whose title matches no exam problem but whose heading is found in the exam
    transcript is added to the exam TOC (in document order). Returns the added problem ids."""
    from difflib import SequenceMatcher
    exam_toc = Toc.model_validate_json(exam_toc_path.read_text(encoding="utf-8"))
    sol_toc = Toc.model_validate_json(sol_toc_path.read_text(encoding="utf-8"))
    added = []
    for s in sol_toc.problems:
        if any(SequenceMatcher(None, _title(s.heading), _title(e.heading)).ratio() > 0.6 for e in exam_toc.problems):
            continue
        idx = exam_md.find(s.heading.strip())
        if idx < 0:
            idx = find_heading_by_words(exam_md, s.heading)
        if idx < 0 or s.problem_id in {e.problem_id for e in exam_toc.problems}:
            continue
        line_start = exam_md.rfind("\n", 0, idx) + 1
        starts = {exam_md.rfind("\n", 0, max(exam_md.find(e.heading.strip()), find_heading_by_words(exam_md, e.heading))) + 1
                  for e in exam_toc.problems}
        if line_start in starts:  # that line already starts an exam problem (titles just differ)
            continue
        line = exam_md[idx:].split("\n", 1)[0].strip()
        exam_toc.problems.append(TocEntry(problem_id=s.problem_id, heading=line, points=s.points))
        added.append(s.problem_id)
    if added:
        pos = {e.problem_id: max(exam_md.find(e.heading.strip()), find_heading_by_words(exam_md, e.heading)) for e in exam_toc.problems}
        exam_toc.problems.sort(key=lambda e: pos[e.problem_id])
        exam_toc_path.write_text(exam_toc.model_dump_json(indent=1), encoding="utf-8")
        print(f"  added to exam TOC from the solution TOC: {added}")
    return added


def align_solutions(exam_toc: list[TocEntry], sol_toc: list[TocEntry]) -> dict[str, str]:
    """Pair exam problems with solution problems by heading title and points, keeping document order
    (exam and solution often number differently, e.g. the MC block has no solution section).
    Order-preserving maximum-weight alignment; returns {exam problem_id: solution problem_id}."""
    from difflib import SequenceMatcher

    def w(e: TocEntry, s: TocEntry) -> float:
        sim = SequenceMatcher(None, _title(e.heading), _title(s.heading)).ratio()
        pe, ps = _points(e), _points(s)
        bonus = 0.0 if pe is None or ps is None else (0.5 if abs(pe - ps) < 1e-6 else -0.3)
        return sim + bonus - 0.45

    n, m = len(exam_toc), len(sol_toc)
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = max(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1] + w(exam_toc[i - 1], sol_toc[j - 1]))
    pairs, i, j = {}, n, m
    while i > 0 and j > 0:
        wij = w(exam_toc[i - 1], sol_toc[j - 1])
        if wij > 0 and abs(dp[i][j] - (dp[i - 1][j - 1] + wij)) < 1e-9:
            pairs[exam_toc[i - 1].problem_id] = sol_toc[j - 1].problem_id
            i, j = i - 1, j - 1
        elif dp[i][j] == dp[i - 1][j]:
            i -= 1
        else:
            j -= 1
    # Gaps between matched anchors (titles in another language, no points in the solution headings):
    # equally many unmatched problems on both sides are paired in document order.
    e_idx = {e.problem_id: k for k, e in enumerate(exam_toc)}
    s_idx = {s.problem_id: k for k, s in enumerate(sol_toc)}
    anchors = sorted((e_idx[a], s_idx[b]) for a, b in pairs.items())
    bounds = [(-1, -1)] + anchors + [(n, m)]
    for (e0, s0), (e1, s1) in zip(bounds, bounds[1:]):
        if e1 - e0 == s1 - s0 > 1:
            for k in range(1, e1 - e0):
                pairs[exam_toc[e0 + k].problem_id] = sol_toc[s0 + k].problem_id
        else:  # unequal gap: pair only problems whose ids end in the same number ("Aufgabe 2" <-> "2")
            num = lambda pid: (re.findall(r"\d+", pid) or [None])[-1]  # noqa: E731
            free = {num(sol_toc[k].problem_id): sol_toc[k].problem_id for k in range(s0 + 1, s1)}
            for k in range(e0 + 1, e1):
                nb = num(exam_toc[k].problem_id)
                if nb is not None and nb in free:
                    pairs[exam_toc[k].problem_id] = free.pop(nb)
    return pairs


# Grading marks next to solution steps. Lines that are headings (problem titles, "(b) (2 Punkte)") only
# carry sub-question totals and do not count.
STEP_MARK = re.compile(r"\(\s*(?:\d+(?:[.,]\d+)?|\d/\d)\s*(?:P|Pkt\.?|Punkte?|pts?|points?)\s*\)"
                       r"|\[\s*(?:\d+(?:[.,]\d+)?|\d/\d)\s*(?:P|Pkt\.?|Punkte?|pts?|points?)\s*\]"
                       r"|\b\d(?:[.,]5)?\s?P\b", re.I)
HEADING_LINE = re.compile(r"\s*(#|\*\*|\(?[a-z]{1,2}\)|\(?[ivx]+\)|\d+(\.\d+)?[.)]?\s|Aufgabe|Problem|Exercise|Teil|Question)", re.I)


def step_marks(sol_text: str) -> int:
    n = 0
    for line in sol_text.splitlines():
        if "⟦P" in line:
            n += line.count("⟦P")
        elif not HEADING_LINE.match(line):
            n += len(STEP_MARK.findall(line))
    return n


def enforce_rubric_source(prob: Problem, sol_text: str) -> dict:
    """Deterministic guard on the model's labels: MC steps are 'given' (official all-or-nothing rule);
    if the problem's solution text has no grading marks at all, no free-response step can be 'given';
    a missing label counts as 'generated'."""
    marks = step_marks(sol_text)
    changed = 0
    for pt in prob.parts:
        for st in pt.rubric:
            want = "given" if pt.type == "multiple_choice" else ("given" if marks and st.source == "given" else "generated")
            if st.source != want:
                changed += 1
                st.source = want
    return {"solution_marks": marks, "labels_changed": changed}


def word_grams(text: str, n: int = 4) -> set[str]:
    w = re.findall(r"[^\W_]+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def unfaithful_parts(prob: Problem, exam_text: str, min_cover: float = 0.5) -> list[tuple[str, float]]:
    """Parts whose visible text (question + options, what the answering model sees) is not taken from the
    exam: fewer than min_cover of its word 4-grams occur in the exam transcript. Catches questions built
    from the SOLUTION (leakage) and paraphrased questions. Texts under 5 four-grams are not checked."""
    exam = word_grams(exam_text)
    bad = []
    for pt in prob.parts:
        g = set().union(*(word_grams(t) for t in [pt.question, *(pt.options or {}).values()]))  # no grams across options
        if len(g) >= 5:
            cover = len(g & exam) / len(g)
            if cover < min_cover:
                bad.append((pt.part_id, round(cover, 2)))
    return bad


def unwrap(data, model_cls):
    """Models sometimes wrap the object: {"Problem": {...}}, {"problems": [{...}]}, {"result": {...}}."""
    required = set(getattr(model_cls, "model_fields", {}))
    for _ in range(3):
        if isinstance(data, dict) and required & set(data):
            return data
        if isinstance(data, dict) and len(data) == 1:
            data = next(iter(data.values()))
            if isinstance(data, list) and len(data) == 1:
                data = data[0]
            continue
        break
    return data


# Order by observed speed x reliability: gpt-oss-120b (fast, strong structured output) first;
# GLM 5.3 is fast but elides long text. Last resort since 2026-10-24: DeepSeek V4.1 Flash (thinking off);
# Qwen 3.5 was reliable but ~10 min per problem and from Oct 23 mostly timed out on the endpoint.
# Since 2026-11-14 the 1017 snapshot: the plain V4.1 Flash id returns 503 "No provider found".
STRUCTURE_CHAIN = ["RCP-AIaaS/openai/gpt-oss-120b", MODELS["structure"], "RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017"]
ATTEMPTS_PER_MODEL = 2


def rescale_points(data: dict, target: float | None) -> tuple[dict, str] | None:
    """Last resort when every structuring model fails on point sums because the official solution's step points
    do not add up to the total the exam prints (Statistical Physics FS26, 2026-11-14): keep the solution's
    relative step points and scale them so that the steps sum to their part and the parts to the exam's total.
    Only for factors between 0.5 and 2; the exam gets a note."""
    parts = data.get("parts") or []
    if not parts or not all(isinstance(p, dict) for p in parts):
        return None
    for pt in parts:
        s = sum(float(st.get("points") or 0) for st in pt.get("rubric") or [])
        if s > 0:
            pt["points"] = s
    total = sum(float(pt.get("points") or 0) for pt in parts)
    target = target or float(data.get("points") or 0)
    if total <= 0 or target <= 0 or not 0.5 <= target / total <= 2:
        return None
    f = target / total
    for pt in parts:
        steps = pt.get("rubric") or []
        if steps and sum(float(st.get("points") or 0) for st in steps) > 0:
            for st in steps:
                st["points"] = round(float(st.get("points") or 0) * f, 2)
            pt["points"] = round(sum(st["points"] for st in steps), 2)
        else:
            pt["points"] = round(float(pt.get("points") or 0) * f, 2)
    diff = round(target - sum(pt["points"] for pt in parts), 2)
    if diff:  # rounding remainder goes to the largest step of the largest part
        pt = max(parts, key=lambda p: p["points"])
        pt["points"] = round(pt["points"] + diff, 2)
        if pt.get("rubric"):
            st = max(pt["rubric"], key=lambda s: s["points"])
            st["points"] = round(st["points"] + diff, 2)
    data["points"] = target
    return data, f"step points scaled by {f:.3f} (the solution's points sum to {total:g}, the exam prints {target:g})"


def ask_json(model_cls, system: str, user: str, out: Path, tag: str, max_tokens: int, check=None, repair=None):
    """Call a structuring model, validate against a pydantic class; on repeated invalid output
    (e.g. GLM eliding long texts with '...') fall back to the next model in STRUCTURE_CHAIN. If all fail,
    `repair` (dict -> (dict, note) or None) may fix the latest outputs deterministically."""
    n = 0
    raws = []
    for model in STRUCTURE_CHAIN:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        for attempt in range(ATTEMPTS_PER_MODEL):
            n += 1
            kw = {"thinking": False} if any(k in model for k in ("GLM", "Qwen", "DeepSeek")) else {}
            if "gpt-oss" in model:
                kw = {"extra_body": {"reasoning_effort": "low"}}
            reply = chat(model, messages, max_tokens=max_tokens, temperature=0.0,
                         response_format={"type": "json_object"}, timeout=900, **kw)
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", reply.text.strip())
            stats = {"model": model, "in": reply.input_tokens, "out": reply.output_tokens, "s": reply.seconds, "attempts": n}
            try:
                obj = model_cls.model_validate(unwrap(json.loads(raw), model_cls))
                msg = check(obj) if check else None
                if msg:  # consistency with the exam text (e.g. printed problem points), fed back like a schema error
                    raise ValueError(msg)
                return obj, stats
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                err = str(exc)[:1500]
                print(f"  {tag}: {model.split('/')[-1]} attempt {attempt + 1} invalid ({type(exc).__name__})")
                (out / f"debug_{tag}_attempt{n}.txt").write_text(raw, encoding="utf-8")
                raws.append(raw)
                messages += [{"role": "assistant", "content": raw},
                             {"role": "user", "content": f"Your JSON was invalid:\n{err}\nReturn the complete corrected JSON object only."}]
    for raw in reversed(raws if repair else []):
        try:
            fixed = repair(unwrap(json.loads(raw), model_cls))
            if fixed is None:
                continue
            obj = model_cls.model_validate(fixed[0])
            if check and check(obj):
                continue
        except (json.JSONDecodeError, ValidationError, ValueError, TypeError, KeyError, AttributeError):
            continue
        print(f"  {tag}: repaired ({fixed[1]})")
        return obj, {"model": "repair", "in": 0, "out": 0, "s": 0, "attempts": n, "repaired": fixed[1]}
    raise SystemExit(f"{tag}: structuring failed with all models; see debug_{tag}_attempt*.txt")


class _Header(ExamItems):
    problems: list[Problem] = []  # type: ignore[assignment]


def stage2(exam_md: Path, sol_md: Path, out: Path, meta: dict, force: bool, workers: int) -> tuple[Path, dict]:
    """Structure per problem (Aufgabe): small requests, parallel, failures stay local."""
    items_path = out / "items.json"
    if items_path.exists() and not force:
        print("  items.json exists (use --force to redo)")
        return items_path, {"cached": True}
    exam_front, exam_probs = split_problems(exam_md.read_text(encoding="utf-8"), out, "exam")
    sol_front, sol_probs = split_problems(sol_md.read_text(encoding="utf-8"), out, "solution")
    if not exam_probs:
        raise SystemExit("no top-level problems found in exam.md; cannot split")
    print(f"  problems found: exam {list(exam_probs)}, solution {list(sol_probs)}")
    # Pair exam and solution problems by heading title + points (numbering often differs); unmatched exam
    # problems get the whole solution and the structuring model finds the right part.
    tocs = {t: out / f"toc_{t}.json" for t in ("exam", "solution")}
    if all(p.exists() for p in tocs.values()):
        if add_missing_exam_problems(exam_md.read_text(encoding="utf-8"), tocs["exam"], tocs["solution"]):
            exam_front, exam_probs = split_problems(exam_md.read_text(encoding="utf-8"), out, "exam")
            print(f"  exam problems after cross-check with the solution: {list(exam_probs)}")
        exam_toc = [e for e in Toc.model_validate_json(tocs["exam"].read_text(encoding="utf-8")).problems if e.problem_id in exam_probs]
        sol_toc = [e for e in Toc.model_validate_json(tocs["solution"].read_text(encoding="utf-8")).problems if e.problem_id in sol_probs]
        pairs = align_solutions(exam_toc, sol_toc)
    else:  # regex fallback split: ids are the printed problem numbers
        pairs = {p: p for p in exam_probs if p in sol_probs}
    whole = sol_md.read_text(encoding="utf-8")
    amc = amc_key(out)
    sol_probs = {p: (sol_probs[pairs[p]] if p in pairs else whole) for p in exam_probs}
    alignment = {p: pairs.get(p) for p in exam_probs}
    print(f"  solution alignment (exam -> solution): {alignment}")
    heading_points = {}  # problem points printed in the heading ("(Gesamt 7 Pkt.)", "(9 Punkte)") or the lines
    if (out / "toc_exam.json").exists():  # right below it ("**[10 Punkte]**"), never from a sub-question
        for e in Toc.model_validate_json((out / "toc_exam.json").read_text(encoding="utf-8")).problems:
            if e.problem_id not in exam_probs:
                continue
            head = [e.heading]
            lines = [l for l in exam_probs[e.problem_id].splitlines() if l.strip()]
            for line in lines[1:4] + lines[-3:]:  # only standalone points lines ("**[10 Punkte]**"), never a
                if re.fullmatch(r"\W*\d+(?:[.,]5)?\s*(?:[Pp]unkte?|[Pp]kt\.?|[Pp]oints?|[Pp]ts?|P\.?)\W*", line.strip()):
                    head.append(line)  # sub-question line such as "**1.MC1 [2 Punkte]** Was gilt ..."
            text = "\n".join(head)
            # an explicit sum is the problem total: "[\sum 13]", "[\Sigma 10]", "[∑ 6, je 1.5 Punkte ...]"
            sums = [float(v.replace(",", ".")) for v in re.findall(r"(?:\\sum|\\Sigma|∑|Σ)\s*(\d+(?:[.,]5)?)", text)
                    if float(v.replace(",", ".")) > 0]  # not a particle name like "\Sigma 0"
            # otherwise the largest value with a unit, ignoring per-item values ("je 1.5 Punkte", "1 Punkt pro")
            vals = [float(m.group(1).replace(",", ".")) for m in
                    re.finditer(r"(\d+(?:[.,]5)?)(?:\s|\\[ ,;!]|\\(?:text|mathrm|mathbf)\{)*(?:[Pp]unkte?|[Pp]kt\.?|[Pp]oints?|[Pp]ts?\b|P\.|P\b|p(?=\]))", text)
                    if not re.search(r"\b(?:je|each|pro|per)\W*(?:\\text\{\s*)?$", text[max(0, m.start() - 12):m.start()])]
            if sums or vals:
                heading_points[e.problem_id] = max(sums) if sums else max(vals)
    schema = Problem.model_json_schema()  # source is optional only for v0 items; new transcriptions must set it
    step = schema["$defs"]["RubricStep"]
    step["required"] = sorted(set(step.get("required", [])) | {"source"})
    step["properties"]["source"].pop("default", None)
    schema_problem = json.dumps(schema, ensure_ascii=False)
    schema_header = json.dumps(_Header.model_json_schema(), ensure_ascii=False)

    # Header (cover sheet): metadata and total points.
    hdr_user = (f"Metadata: {json.dumps(meta, ensure_ascii=False)}\n\nJSON SCHEMA:\n{schema_header}\n\n"
                f"Fill exam_id, course, semester, professor, language, exam_title, allowed_aids, total_points "
                f"(the MAXIMUM a student can obtain, from the cover points table; a grading scale such as "
                f"'4 ~ 35P, 6 ~ 77P' or 'Note 6 ab 50 Punkten' is NOT the total), selection_rule (verbatim, if "
                f"students answer only a subset of the problems; else null) and transcription_notes. "
                f"Set problems to an empty list.\n\n"
                f"===== EXAM COVER PAGES =====\n{exam_front}")
    header, hs = ask_json(_Header, STRUCTURE_PROMPT, hdr_user, out, "header", 4000)
    # Exams that print no points while the official solution does (Festkörper HS23, 2026-11-14): points come
    # from the solution and the exam carries a note saying so.
    points_from_solution = not POINT_VALUE.search(exam_md.read_text(encoding="utf-8")) and bool(POINT_VALUE.search(whole))
    sol_points_hint = ("\n\nThe EXAM prints no points. Take each part's points from the OFFICIAL SOLUTION (the points it "
                       "awards for that sub-question, i.e. the sum of its steps' points); the Problem's points are the sum "
                       "of its parts." if points_from_solution else "")

    def one(n: str):
        cache = out / f"problem_{n}.json"
        if cache.exists() and not force:
            return Problem.model_validate_json(cache.read_text(encoding="utf-8")), {"cached": True}
        user = (f"Metadata: {json.dumps(meta, ensure_ascii=False)}\n\nJSON SCHEMA (one Problem):\n{schema_problem}\n\n"
                f"Structure ONLY Aufgabe {n}. Return one Problem object.\n\n"
                f"===== EXAM, Aufgabe {n} (transcribed) =====\n{exam_probs[n]}\n\n"
                f"===== OFFICIAL SOLUTION, Aufgabe {n} (transcribed) =====\n{sol_probs.get(n, '(no solution found for this problem)')}"
                f"{sol_points_hint}{amc_hint(amc, n)}")
        expected = heading_points.get(n)

        def points_check(pr: Problem) -> str | None:
            bad = unfaithful_parts(pr, exam_front + "\n" + exam_probs[n])
            if bad:
                return (f"These parts' question/options are not in the EXAM text {bad} (share of the text found). Copy each "
                        f"question and its options VERBATIM from the EXAM transcript; never take question text from the "
                        f"solution and never paraphrase.")
            if expected is None or abs(pr.points - expected) < 1e-6:
                return None
            return (f"The heading of Aufgabe {n} prints {expected:g} points, but your Problem has {pr.points:g}. Take each "
                    f"sub-question's points from the exam text so that the parts sum to {expected:g}.")
        prob, st = ask_json(Problem, STRUCTURE_PROMPT, user, out, f"problem_{n}", 16000, check=points_check,
                            repair=lambda d: rescale_points(d, expected))
        if st.get("repaired"):  # kept next to the cached problem so a rebuild from cache still notes it
            (out / f"problem_{n}.repair.txt").write_text(f"Aufgabe {n}: {st['repaired']}", encoding="utf-8")
        prob.problem_id = n  # the table-of-contents id is authoritative (unique across sections)
        st["rubric_source"] = enforce_rubric_source(prob, sol_probs.get(n, ""))
        cache.write_text(prob.model_dump_json(indent=1), encoding="utf-8")
        print(f"  Aufgabe {n}: {len(prob.parts)} parts, {prob.points} pts ({st['out']} tok, {st['s']} s)")
        return prob, st

    order = list(exam_probs)  # document order from the table of contents
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(one, order))
    problems = [r[0] for r in results]
    for pr in problems:  # cached problem files predate the id fix
        pass
    seen: dict[str, int] = {}
    for pr in problems:
        for pt in pr.parts:
            seen[pt.part_id] = seen.get(pt.part_id, 0) + 1
    for pr in problems:  # make part ids unique across problems ("1a" in O-section and S-section)
        for pt in pr.parts:
            if seen[pt.part_id] > 1:
                pt.part_id = f"{pr.problem_id}.{pt.part_id}"
    total_fix = fix_unprinted_total(header, problems, exam_front, heading_points, exam_md.read_text(encoding="utf-8"),
                                    points_from_solution)
    for f in sorted(out.glob("problem_*.repair.txt")):
        if f.name[len("problem_"):-len(".repair.txt")] in exam_probs:
            note = f.read_text(encoding="utf-8")
            header.transcription_notes = f"{header.transcription_notes}; {note}" if header.transcription_notes else note
    items = ExamItems(**{**header.model_dump(), "problems": problems})
    mc_stats = apply_pdf_mc_answers(items, sol_md.parent)
    items_path.write_text(items.model_dump_json(indent=1), encoding="utf-8")
    return items_path, {"header": hs, "problems": {n: r[1] for n, r in zip(order, results)}, "mc_from_pdf": mc_stats,
                        "solution_alignment": alignment, "total_points_fix": total_fix}


POINT_VALUE = re.compile(r"(\d+(?:[.,]5)?)(?:\s|\\[ ,;!]|\\(?:text|mathrm|mathbf)\{)*"
                         r"(?:[Pp]unkte?|[Pp]kt\.?|[Pp]oints?|[Pp]ts?\b|P\.|P\b|p(?=\]))")


def fix_unprinted_total(header, problems: list[Problem], front: str, heading_points: dict | None = None,
                        exam_text: str = "", points_from_solution: bool = False) -> dict | None:
    """Some (old) exams print points per sub-question or problem but no exam total; the model then guesses
    one (or reports 0). If the reported total appears nowhere on the cover pages and there is no selection
    rule, the total is the sum of the problems. A reported total of 0 is only replaced when the exam prints
    point values (every problem heading, or at least one per problem anywhere in the exam text) or when the
    points come from the official solution (the exam prints none, the solution does); exams with no points
    anywhere stay at 0."""
    total = sum(pr.points for pr in problems)
    if points_from_solution and not header.selection_rule and total > 0:
        note = "the exam prints no points; part points and the total are taken from the official solution"
        header.transcription_notes = f"{header.transcription_notes}; {note}" if header.transcription_notes else note
        old, header.total_points = header.total_points, total
        return {"model_total": old, "set_to": total, "points_source": "solution"}
    if header.selection_rule or abs(header.total_points - total) < 1e-6:
        return None
    hp = heading_points or {}
    all_printed = bool(problems) and all(hp.get(pr.problem_id) is not None and abs(hp[pr.problem_id] - pr.points) < 1e-6
                                         for pr in problems)
    printed_values = len(POINT_VALUE.findall(exam_text))
    if header.total_points == 0 and not (all_printed or (problems and printed_values >= len(problems))):
        return None
    if 0 < header.total_points < total and all_printed:  # cover number is e.g. a grading threshold ("6 ~ 77P")
        note = (f"total_points {header.total_points:g} from the cover is below the printed problem points "
                f"(sum {total:g}, no selection rule); set to the sum")
        header.transcription_notes = f"{header.transcription_notes}; {note}" if header.transcription_notes else note
        old, header.total_points = header.total_points, total
        return {"model_total": old, "set_to": total}
    t = header.total_points
    num = f"{int(t)}" if float(t).is_integer() else f"{t:g}"
    if t != 0 and re.search(rf"(?<![\d.,]){re.escape(num)}(?:[.,]0+)?(?![\d])", front):
        return None  # the total is printed: keep it, the validator reports the mismatch
    note = f"total_points {t:g} not printed on the cover; set to the sum of the problems ({total:g})"
    header.transcription_notes = f"{header.transcription_notes}; {note}" if header.transcription_notes else note
    header.total_points = total
    return {"model_total": t, "set_to": total}


def solution_pdf(out: Path) -> Path | None:
    prov = out / "provenance.json"
    if not prov.exists() or "solution_pdf_path" not in prov.read_text(encoding="utf-8"):
        return None
    pdf = Path(json.loads(prov.read_text(encoding="utf-8"))["solution_pdf_path"])
    return pdf if pdf.exists() else None


def amc_key(out: Path) -> dict[str, list[tuple[str, bool]]]:
    """Answer boxes of an auto-multiple-choice solution PDF ({} for every other exam)."""
    pdf = solution_pdf(out)
    if pdf is None or not any(AMC_AMBIGUOUS in page.get_text() for page in fitz.open(pdf)):
        return {}
    return amc_boxes(pdf)


def amc_question(amc: dict, problem_id: str) -> list[tuple[str, bool]] | None:
    m = re.search(r"\d+", problem_id)
    key = amc.get(m.group()) if m else None
    return key if key and len(key) > 1 and any(f for _, f in key) else None


def amc_hint(amc: dict, problem_id: str) -> str:
    """The answer key of one AMC question for the structuring prompt (open models only), as option positions."""
    key = amc_question(amc, problem_id)
    if key is None:
        return ""
    pos = ", ".join(str(i + 1) for i, (_, filled) in enumerate(key) if filled)
    return (f"\n\nThis is ONE multiple_choice part (part_id '{re.search(r'[0-9]+', problem_id).group()}a') whose options "
            f"are the {len(key)} boxed answers, in printed order, keyed A, B, C, ...; do not split it into several parts."
            f"\nANSWER KEY, read from the filled boxes of the solution PDF: of the {len(key)} options of this question "
            f"(in the order printed, without the final 'ambiguous' box) the correct one(s) are number {pos}. Use exactly "
            f"these as the gold answer (their option keys; several as 'A,C'); do not include the 'ambiguous' box as an option.")


def apply_amc_answers(items: ExamItems, amc: dict) -> dict:
    """Set the gold answer of each single-MC-part AMC question from the filled solution boxes. Options are matched
    to boxes by text when every option finds a distinct box (word overlap >= 0.5), else by printed order."""
    words = lambda t: set(re.findall(r"[^\W\d_]{2,}|\d+", t.lower()))
    applied = changed = by_text = skipped = 0
    for pr in items.problems:
        key = amc_question(amc, pr.problem_id)
        mcs = [pt for pt in pr.parts if pt.type == "multiple_choice" and pt.options]
        if key is None or len(mcs) != 1:
            continue
        pt = mcs[0]
        pt.options = {k: v for k, v in pt.options.items() if "ambiguous" not in v.lower()}  # AMC's complaint box
        opts = list(pt.options)
        if len(opts) != len(key):
            skipped += 1
            pt.gold_answer.note = f"AMC key not applied: {len(opts)} options vs {len(key)} boxes in the solution PDF"
            continue
        order = list(range(len(opts)))
        best = []
        for k in opts:
            o = words(pt.options[k])
            sims = [len(o & words(t)) / max(1, min(len(o), len(words(t)))) if o and words(t) else 0.0 for t, _ in key]
            best.append((max(range(len(key)), key=lambda j: sims[j]), max(sims)))
        if len({j for j, _ in best}) == len(opts) and min(s for _, s in best) >= 0.5:
            order = [j for j, _ in best]
            by_text += 1
        value = ",".join(k for k, j in zip(opts, order) if key[j][1])
        if pt.gold_answer.value != value:
            changed += 1
            pt.gold_answer.note = "replaced by the filled boxes of the solution PDF (AMC)"
        pt.gold_answer.kind, pt.gold_answer.value = "choice", value
        applied += 1
    return {"amc_applied": applied, "amc_changed_vs_model": changed, "amc_matched_by_text": by_text, "amc_skipped": skipped}


def apply_pdf_mc_answers(items: ExamItems, out: Path) -> dict:
    """Override MC gold answers with the deterministic extraction from the solution PDF: bold options (Physik I)
    or filled boxes (auto-multiple-choice sheets)."""
    pdf = solution_pdf(out)
    if pdf is None:
        return {"applied": 0, "note": "no solution pdf path"}
    amc = amc_key(out)
    if amc:
        return apply_amc_answers(items, amc)
    gold = mc_answers(pdf)
    applied = changed = 0
    for pr in items.problems:
        for pt in pr.parts:
            if pt.type != "multiple_choice":
                continue
            key = pt.part_id.replace(" ", "")
            if key in gold and "?" not in gold[key]:
                if pt.gold_answer.value != gold[key]:
                    changed += 1
                    pt.gold_answer.note = f"model said {pt.gold_answer.value!r}; replaced by bold option from PDF fonts"
                pt.gold_answer.value = gold[key]
                pt.gold_answer.kind = "choice"
                applied += 1
    return {"applied": applied, "changed_vs_model": changed, "pdf_answers": len(gold)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--course", required=True, help="category slug, e.g. PhysikI")
    p.add_argument("--exam", required=True, help="file stem, e.g. wq2npp8i")
    p.add_argument("--stage", type=int, choices=[1, 2], help="run only this stage")
    p.add_argument("--dpi", type=int, default=130)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--force", action="store_true", help="redo cached outputs")
    p.add_argument("--out-root", type=Path, default=ITEMS, help="work dir; the exam goes to <out-root>/<course>/<exam>")
    a = p.parse_args()

    exam_pdf = RAW / a.course / f"{a.exam}.pdf"
    sol_pdf = RAW / a.course / f"{a.exam}.solution.pdf"
    meta_file = RAW / a.course / f"{a.exam}.json"
    for f in (exam_pdf, sol_pdf):
        if not f.exists():
            raise SystemExit(f"missing {f}")
    out = a.out_root.resolve() / a.course / a.exam
    out.mkdir(parents=True, exist_ok=True)
    vmp = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
    meta = {"exam_id": f"{a.course}/{a.exam}", "course": vmp.get("category_displayname", a.course),
            "semester": vmp.get("displayname"), "professor": vmp.get("remark")}

    prov = {"created_utc": datetime.now(timezone.utc).isoformat(), "prompt_version": PROMPT_VERSION,
            "models": MODELS, "dpi": a.dpi, "sources": {"exam_pdf": sha256(exam_pdf), "solution_pdf": sha256(sol_pdf)},
            "solution_pdf_path": str(sol_pdf), "vmp_metadata": vmp}
    (out / "provenance.json").write_text(json.dumps(prov, indent=1, ensure_ascii=False), encoding="utf-8")
    if a.stage in (None, 1):
        print("Stage 1: page transcription")
        _, s1 = stage1(exam_pdf, out, "exam", a.dpi, a.workers, a.force)
        _, s2 = stage1(sol_pdf, out, "solution", a.dpi, a.workers, a.force)
        prov["stage1"] = {"exam_pages": s1, "solution_pages": s2}
    if a.stage in (None, 2):
        print("Stage 2: structuring")
        _, st = stage2(out / "exam.md", out / "solution.md", out, meta, a.force, a.workers)
        prov["stage2"] = st
        print(f"  items.json written ({st})")
    (out / "provenance.json").write_text(json.dumps(prov, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"done -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
