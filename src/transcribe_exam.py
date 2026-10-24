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
from pdf_mc_answers import mc_answers  # noqa: E402
from swissai import MODELS, chat, image_part  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "vmp"
ITEMS = ROOT / "data" / "items"

PROMPT_VERSION = "t1.1"  # t1.1: explicit ⟦P x⟧ notation for grading marks (red/bold) vs equation numbers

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
- part_id: MC "1.1a", "1.2c" ...; free response "2a", "3b" ... problem_id: "1", "2" ...
- question: verbatim text of the sub-question (Markdown+LaTeX). context: the shared problem
  statement that precedes the sub-questions (verbatim). Do not paraphrase.
- points: exactly as printed on the exam. The Parts of a Problem must sum to the Problem points
  and the Problems to total_points (from the cover table).
- gold_answer: for MC the correct letter (from the solution). For a computed result, kind
  "expression" with value = LaTeX of the final result only (no "r_S ="), symbol = the quantity;
  if the question is numeric use kind "number" with value and unit. If the sub-question asks for
  an explanation, a sketch, a name, or a qualitative statement, kind "none" and explain in note.
  If a part has several asked quantities, put the main/last one in value and list the others in note.
- reference_solution: the official solution text for that part, verbatim, point marks removed.
- rubric: one step per grading mark in the official solution, in order. Grading marks appear as
  "⟦P 1⟧", "⟦P 1/2⟧", "[0.5 Punkte]" or similar; plain "(1)", "(2)" at the right margin of an
  equation are equation numbers, NOT points. description = the step
  that earns it; points = the mark's value; kind = result for the step that states the final
  answer, method for derivation steps, other for explanations/sketches. If the solution has
  NO step marks for a part, create a minimal rubric: one "result" step with all the points
  (or for MC one step of 1 point) and say so in transcription_notes.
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


def render_pages(pdf: Path, out_dir: Path, prefix: str, dpi: int) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf)
    paths = []
    for i, page in enumerate(doc, 1):
        p = out_dir / f"{prefix}_p{i:02d}.png"
        if not p.exists():
            page.get_pixmap(dpi=dpi).save(p)
        paths.append(p)
    return paths


def looks_degenerate(text: str) -> bool:
    """Repetition loop detector: a page transcript should never be mostly one repeated token."""
    words = text.split()
    if len(words) < 200:
        return False
    unique_ratio = len(set(words)) / len(words)
    longest_run = max_run = 1
    for a, b in zip(words, words[1:]):
        longest_run = longest_run + 1 if a == b else 1
        max_run = max(max_run, longest_run)
    return unique_ratio < 0.15 or max_run > 40


def transcribe_page(png: Path, md_path: Path, force: bool) -> dict:
    if md_path.exists() and not force:
        return {"page": png.name, "cached": True}
    content = [image_part(png.read_bytes()), {"type": "text", "text": PAGE_PROMPT}]
    for attempt, (max_tokens, temperature) in enumerate([(6000, 0.0), (3000, 0.3)]):
        reply = chat(MODELS["vision"], [{"role": "user", "content": content}], max_tokens=max_tokens,
                     temperature=temperature, timeout=240)
        text = re.sub(r"^```(?:markdown)?\s*|\s*```$", "", reply.text.strip())  # strip fences if any
        if not looks_degenerate(text):
            break
        print(f"    {png.name}: degenerate output (repetition), retry {attempt + 1}")
    else:
        text = f"[TRANSCRIPTION FAILED: repetition loop on {png.name}]"
    md_path.write_text(text, encoding="utf-8")
    return {"page": png.name, "cached": False, "in": reply.input_tokens, "out": reply.output_tokens, "s": reply.seconds,
            "degenerate": text.startswith("[TRANSCRIPTION FAILED")}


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
    parts = [f"<!-- page {i} -->\n{md.read_text(encoding='utf-8').strip()}\n" for i, (_, md) in enumerate(jobs, 1)]
    combined.write_text("\n".join(parts), encoding="utf-8")
    return combined, stats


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
For each problem give its id (UNIQUE within the exam: if the exam has sections with their own
numbering, use labels like "O1", "S1", "Q1" or "A1", "B1"), its total points if known, and the heading
line copied VERBATIM (exactly as the line appears, so it can be found by string search).
Return JSON: {"problems": [...]}."""


def split_problems(md: str, out: Path, tag: str) -> tuple[str, dict[str, str]]:
    """Split a transcript into top-level problems. The table of contents (verbatim heading lines) comes
    from a small model call; the text is cut at those lines. Falls back to 'Aufgabe N:' regex."""
    cache = out / f"toc_{tag}.json"
    if cache.exists():
        toc = Toc.model_validate_json(cache.read_text(encoding="utf-8"))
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
    for i, (start, pid) in enumerate(positions):
        end = positions[i + 1][0] if i + 1 < len(positions) else len(md)
        chunks[pid] = chunks.get(pid, "") + md[start:end]
    return front, chunks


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
# GLM 5.3 is fast but elides long text; Qwen 3.5 is reliable but ~10 min per problem.
STRUCTURE_CHAIN = ["RCP-AIaaS/openai/gpt-oss-120b", MODELS["structure"], MODELS["structure_alt"]]
ATTEMPTS_PER_MODEL = 2


def ask_json(model_cls, system: str, user: str, out: Path, tag: str, max_tokens: int):
    """Call a structuring model, validate against a pydantic class; on repeated invalid output
    (e.g. GLM eliding long texts with '...') fall back to the next model in STRUCTURE_CHAIN."""
    n = 0
    for model in STRUCTURE_CHAIN:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        for attempt in range(ATTEMPTS_PER_MODEL):
            n += 1
            kw = {"thinking": False} if ("GLM" in model or "Qwen" in model) else {}
            if "gpt-oss" in model:
                kw = {"extra_body": {"reasoning_effort": "low"}}
            reply = chat(model, messages, max_tokens=max_tokens, temperature=0.0,
                         response_format={"type": "json_object"}, timeout=900, **kw)
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", reply.text.strip())
            stats = {"model": model, "in": reply.input_tokens, "out": reply.output_tokens, "s": reply.seconds, "attempts": n}
            try:
                return model_cls.model_validate(unwrap(json.loads(raw), model_cls)), stats
            except (json.JSONDecodeError, ValidationError) as exc:
                err = str(exc)[:1500]
                print(f"  {tag}: {model.split('/')[-1]} attempt {attempt + 1} invalid ({type(exc).__name__})")
                (out / f"debug_{tag}_attempt{n}.txt").write_text(raw, encoding="utf-8")
                messages += [{"role": "assistant", "content": raw},
                             {"role": "user", "content": f"Your JSON was invalid:\n{err}\nReturn the complete corrected JSON object only."}]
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
    if set(exam_probs) != set(sol_probs):
        print(f"  WARNING: problem ids differ between exam and solution; unmatched solution text is passed whole")
        missing = [p for p in exam_probs if p not in sol_probs]
        if missing and sol_probs:
            whole = sol_md.read_text(encoding="utf-8")
            for p in missing:
                sol_probs[p] = whole  # let the structuring model find the right part
    schema_problem = json.dumps(Problem.model_json_schema(), ensure_ascii=False)
    schema_header = json.dumps(_Header.model_json_schema(), ensure_ascii=False)

    # Header (cover sheet): metadata and total points.
    hdr_user = (f"Metadata: {json.dumps(meta, ensure_ascii=False)}\n\nJSON SCHEMA:\n{schema_header}\n\n"
                f"Fill exam_id, course, semester, professor, language, exam_title, allowed_aids, total_points "
                f"(the MAXIMUM a student can obtain, from the cover points table), selection_rule (verbatim, if "
                f"students answer only a subset of the problems; else null) and transcription_notes. "
                f"Set problems to an empty list.\n\n"
                f"===== EXAM COVER PAGES =====\n{exam_front}")
    header, hs = ask_json(_Header, STRUCTURE_PROMPT, hdr_user, out, "header", 4000)

    def one(n: str):
        cache = out / f"problem_{n}.json"
        if cache.exists() and not force:
            return Problem.model_validate_json(cache.read_text(encoding="utf-8")), {"cached": True}
        user = (f"Metadata: {json.dumps(meta, ensure_ascii=False)}\n\nJSON SCHEMA (one Problem):\n{schema_problem}\n\n"
                f"Structure ONLY Aufgabe {n}. Return one Problem object.\n\n"
                f"===== EXAM, Aufgabe {n} (transcribed) =====\n{exam_probs[n]}\n\n"
                f"===== OFFICIAL SOLUTION, Aufgabe {n} (transcribed) =====\n{sol_probs.get(n, '(no solution found for this problem)')}")
        prob, st = ask_json(Problem, STRUCTURE_PROMPT, user, out, f"problem_{n}", 16000)
        prob.problem_id = n  # the table-of-contents id is authoritative (unique across sections)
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
    items = ExamItems(**{**header.model_dump(), "problems": problems})
    mc_stats = apply_pdf_mc_answers(items, sol_md.parent)
    items_path.write_text(items.model_dump_json(indent=1), encoding="utf-8")
    return items_path, {"header": hs, "problems": {n: r[1] for n, r in zip(order, results)}, "mc_from_pdf": mc_stats}


def apply_pdf_mc_answers(items: ExamItems, out: Path) -> dict:
    """Override MC gold answers with the deterministic bold-font extraction from the solution PDF."""
    pdf = Path(json.loads((out / "provenance.json").read_text(encoding="utf-8"))["solution_pdf_path"]) \
        if (out / "provenance.json").exists() and "solution_pdf_path" in (out / "provenance.json").read_text(encoding="utf-8") \
        else None
    if pdf is None or not pdf.exists():
        return {"applied": 0, "note": "no solution pdf path"}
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
    a = p.parse_args()

    exam_pdf = RAW / a.course / f"{a.exam}.pdf"
    sol_pdf = RAW / a.course / f"{a.exam}.solution.pdf"
    meta_file = RAW / a.course / f"{a.exam}.json"
    for f in (exam_pdf, sol_pdf):
        if not f.exists():
            raise SystemExit(f"missing {f}")
    out = ITEMS / a.course / a.exam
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
