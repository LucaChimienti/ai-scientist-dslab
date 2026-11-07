"""Answering runner: a model sits the exams in data/items/ (questions only) and writes raw answers.

Dataset v0 / exact-match evaluation only. Text benchmarks on dataset v1, graded by the two judges,
run through src/baseline_multimodal_harness/run_benchmark.py --input text (same per-problem design).

One call per problem (context + all its parts, as a student sees it). The model must end with a
"### FINAL ANSWERS" block, one line per part id; src/score_answers.py scores that block.
Only exam QUESTIONS are sent, never solutions or rubrics, so this runner is the one place where a
closed model could be used later. Default endpoint: Swiss AI (open-weight models).

Results: data/results/runs/<run>/<course>/<stem>/problem_<id>.json (+ run.json). Problems already
answered are skipped (cache), failed ones are retried on rerun; --force redoes everything.

Usage:
  python -X utf8 src/answer_exams.py --model RCP-AIaaS/openai/gpt-oss-120b --all --reasoning-effort low
  python -X utf8 src/answer_exams.py --model CSCS-Inference/google/gemma-4-31B-it --course PhysikI --exam wq2npp8i
  python -X utf8 src/answer_exams.py --model CSCS-Inference/zai-org/GLM-5.3 --all --thinking off --run glm53-nothink
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from item_schema import ExamItems, Part, Problem  # noqa: E402
from swissai import chat, image_part  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ITEMS = ROOT / "data" / "items"
RUNS = ROOT / "data" / "results" / "runs"
PROMPT_VERSION = "a1.1"

SYSTEM_PROMPT = """You are sitting a written physics exam at ETH Zürich. Solve the problem below as a strong student would: \
state the physics, derive the result, check units and limits. You may answer in the language of the exam or in English.

Figures are not shown; where the text contains a bracketed figure description, rely on it and on the problem text, \
make the most reasonable assumption if something is missing, and still answer.

You MUST end your response with a block in exactly this format (one line per part id, in the given order, \
never omit a part even if you are unsure):

### FINAL ANSWERS
<part id>: <final answer>
<part id>: <final answer>

Format of a final answer:
- Multiple choice: only the option key(s), e.g. `B`, or `A,C` if several options are correct.
- Symbolic result: ONE LaTeX expression for the quantity asked, in terms of the quantities given in the problem \
and physical constants, without "<symbol> =" and without units, e.g. `\\sqrt{GM/\\omega^2}`. Never list \
alternative forms or alternative answers for one quantity; commit to one.
- Numerical result: the number with its unit, e.g. `2.2 cm` or `3.0 \\times 10^8 m/s`; use the unit the question \
asks for, otherwise SI units. Give 3 significant figures.
- Several quantities asked in one part: give each as `<symbol> = <expression>`, separated by `;`, \
e.g. `v_0 = \\sqrt{2gh}; t = \\sqrt{2h/g}`.
- Equation asked (e.g. an equation of motion): the LaTeX equation with `=`.
- Explanation, sketch, proof or naming: a one-sentence summary of your answer (no LaTeX needed).
Write nothing after the block."""

_TASK_LINE = "Write your solution, then the FINAL ANSWERS block for the part ids: {ids}."


def problem_prompt(ex: ExamItems, pr: Problem) -> str:
    lines = [f"Exam: {ex.exam_title or ex.course} ({ex.course}, {ex.semester or ''}, language: {ex.language})",
             f"Problem {pr.problem_id}: {pr.title} ({pr.points:g} points)", ""]
    if pr.context.strip():
        lines += [pr.context.strip(), ""]
    for pt in pr.parts:
        lines.append(f"Part [{pt.part_id}] ({pt.points:g} point{'s' if pt.points != 1 else ''}):")
        lines.append(pt.question.strip())
        if pt.type == "multiple_choice" and pt.options:
            for k, v in pt.options.items():
                lines.append(f"  ({k}) {v}")
        lines.append("")
    lines.append(_TASK_LINE.format(ids=", ".join(pt.part_id for pt in pr.parts)))
    return "\n".join(lines)


def figure_images(ex_dir: Path, pr: Problem) -> list[dict]:
    pages = sorted(set(pr.figure_pages) | {p for pt in pr.parts for p in pt.figure_pages})
    parts = []
    for n in pages:
        f = ex_dir / "pages" / f"exam_p{n:02d}.png"
        if f.exists():
            parts.append(image_part(f.read_bytes()))
    return parts


def _norm_id(s: str) -> str:
    return re.sub(r"[\s.()\[\]*_`:]", "", s).lower()


_BLOCK_RE = re.compile(r"(?:#+\s*)?\**\s*final\s+answers?\s*\**\s*:?\s*\n", re.IGNORECASE)


def parse_final_answers(text: str, part_ids: list[str]) -> dict[str, str | None]:
    """Return {part_id: answer or None}. Takes the LAST 'FINAL ANSWERS' block; falls back to scanning the
    whole text for '<id>: ...' lines if no block exists."""
    want = {_norm_id(p): p for p in part_ids}
    blocks = list(_BLOCK_RE.finditer(text))
    region = text[blocks[-1].end():] if blocks else text
    found: dict[str, str] = {}
    for line in region.splitlines():
        line = line.strip().lstrip("-*• ").strip()
        if not line:
            continue
        m = re.match(r"^\**\s*(?:part\s*)?\[?\s*([^\]:]{1,12}?)\s*\]?\s*\**\s*[:：]\s*(.+)$", line, re.IGNORECASE)
        if not m:
            continue
        key = _norm_id(m.group(1))
        if key in want and want[key] not in found:
            found[want[key]] = clean_answer(m.group(2))
    return {p: found.get(p) for p in part_ids}


def clean_answer(s: str) -> str:
    s = s.strip().strip("*").strip()
    s = re.sub(r"^`+|`+$", "", s).strip()
    m = re.fullmatch(r"\$+(.*?)\$+", s, re.DOTALL)
    if m:
        s = m.group(1).strip()
    s = re.sub(r"^\\\[(.*)\\\]$|^\\\((.*)\\\)$", lambda m: (m.group(1) or m.group(2)).strip(), s, flags=re.DOTALL)
    m = re.fullmatch(r"\\boxed\{(.*)\}", s, re.DOTALL)
    if m:
        s = m.group(1).strip()
    return s


def parse_record(text: str, reasoning: str | None, part_ids: list[str]) -> dict:
    """Answers + status from a reply. A model that puts its final block into the hidden reasoning
    (Qwen 3.8 does this) is accepted only if that block is explicit; loose 'id: ...' lines from a
    truncated reasoning trace are not answers (checked: 0/43 of those were correct)."""
    answers = parse_final_answers(text, part_ids)
    out: dict = {}
    if not any(answers.values()) and reasoning and _BLOCK_RE.search(reasoning):
        answers = parse_final_answers(reasoning, part_ids)
        out["answers_from_reasoning"] = True
    out["answers"] = answers
    out["status"] = ("empty" if not text.strip() and not out.get("answers_from_reasoning") else
                     "ok" if all(answers.values()) else
                     "partial" if any(answers.values()) else "unparsed")
    return out


def reparse_run(run_dir: Path) -> dict:
    """Re-extract answers from the stored replies of a run (no API calls), e.g. after parser changes."""
    counts: dict[str, int] = {}
    for pf in run_dir.glob("*/*/problem_*.json"):
        rec = json.loads(pf.read_text(encoding="utf-8"))
        if rec.get("status") == "error":
            continue
        rec.pop("answers_from_reasoning", None)
        rec.update(parse_record(rec.get("text") or "", rec.get("reasoning"), rec["part_ids"]))
        pf.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
        counts[rec["status"]] = counts.get(rec["status"], 0) + 1
    return counts


def model_kwargs(model: str, thinking: str, reasoning_effort: str | None) -> dict:
    kw: dict = {}
    if thinking != "default" and any(k in model for k in ("GLM", "Qwen", "Apertus", "DeepSeek", "Nemotron", "Kimi")):
        kw["thinking"] = thinking == "on"
    if reasoning_effort:  # gpt-oss: low/medium/high; GLM 5.x: low/high/max (default = max), verified 2026-10-18
        kw["extra_body"] = {"reasoning_effort": reasoning_effort}
    return kw


def answer_problem(ex: ExamItems, ex_dir: Path, pr: Problem, out: Path, cfg: dict) -> dict:
    user = problem_prompt(ex, pr)
    content: list[dict] | str = user
    if cfg["images"]:
        imgs = figure_images(ex_dir, pr)
        if imgs:
            content = [{"type": "text", "text": user}] + imgs
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]
    rec = {"exam_id": ex.exam_id, "problem_id": pr.problem_id, "part_ids": [p.part_id for p in pr.parts],
           "model": cfg["model"], "prompt_version": PROMPT_VERSION, "prompt_sha": hashlib.sha1(user.encode()).hexdigest()[:10],
           "images": cfg["images"] and content is not user, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        reply = chat(cfg["model"], messages, max_tokens=cfg["max_tokens"], temperature=cfg["temperature"],
                     timeout=cfg["timeout"], retries=cfg["retries"], allow_empty=True, **cfg["kw"])
        rec.update(text=reply.text, reasoning=reply.reasoning, finish_reason=reply.finish_reason,
                   input_tokens=reply.input_tokens, output_tokens=reply.output_tokens, seconds=reply.seconds)
        rec.update(parse_record(reply.text, reply.reasoning, rec["part_ids"]))
    except Exception as exc:
        rec.update(status="error", error=f"{type(exc).__name__}: {str(exc)[:500]}", trace=traceback.format_exc()[-1500:])
    out.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
    return rec


def select_exams(course: str | None, exam: str | None, limit: int | None) -> list[Path]:
    files = sorted(ITEMS.glob(f"{course or '*'}/{exam or '*'}/items.json"))
    return files[:limit] if limit else files


def default_run_name(model: str, thinking: str, effort: str | None, images: bool) -> str:
    name = model.split("/")[-1]
    if thinking != "default":
        name += f"__think-{thinking}"
    if effort:
        name += f"__effort-{effort}"
    if images:
        name += "__img"
    return name


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="model id on the endpoint")
    p.add_argument("--run", help="run name (default: derived from model + options)")
    p.add_argument("--all", action="store_true", help="all validated exams in data/items/")
    p.add_argument("--course")
    p.add_argument("--exam", help="file stem, e.g. wq2npp8i")
    p.add_argument("--limit", type=int, help="first N exams only")
    p.add_argument("--thinking", choices=["default", "on", "off"], default="default",
                   help="chat_template_kwargs.enable_thinking for GLM/Qwen/Apertus/DeepSeek/Nemotron/Kimi")
    p.add_argument("--reasoning-effort", choices=["low", "medium", "high", "max"],
                   help="gpt-oss: low/medium/high; GLM 5.x: low/high/max (their default is max)")
    p.add_argument("--images", action="store_true", help="attach exam page PNGs for figure_pages (multimodal models only)")
    p.add_argument("--max-tokens", type=int, default=16000)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--retries", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--force", action="store_true", help="re-answer cached problems too")
    p.add_argument("--retry-empty", action="store_true",
                   help="also re-answer problems whose cached reply was empty (thinking budget exhausted); use with a larger --max-tokens")
    p.add_argument("--reparse", action="store_true", help="only re-extract answers from the cached replies of this run")
    a = p.parse_args()
    if not (a.all or a.course or a.exam or a.reparse):
        p.error("give --all, --course or --exam")

    run = a.run or default_run_name(a.model, a.thinking, a.reasoning_effort, a.images)
    run_dir = RUNS / run
    if a.reparse:
        print(f"reparse {run}: {reparse_run(run_dir)}")
        return 0
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = {"model": a.model, "thinking": a.thinking, "reasoning_effort": a.reasoning_effort, "images": a.images,
           "max_tokens": a.max_tokens, "temperature": a.temperature, "timeout": a.timeout, "retries": a.retries,
           "prompt_version": PROMPT_VERSION, "kw": model_kwargs(a.model, a.thinking, a.reasoning_effort)}
    (run_dir / "run.json").write_text(json.dumps({**cfg, "system_prompt": SYSTEM_PROMPT,
                                                   "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1), encoding="utf-8")

    tasks = []
    skipped = 0
    for f in select_exams(a.course, a.exam, a.limit):
        ex = ExamItems.model_validate(json.loads(f.read_text(encoding="utf-8")))
        ex_dir = f.parent
        out_dir = run_dir / ex_dir.parent.name / ex_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        for pr in ex.problems:
            out = out_dir / f"problem_{pr.problem_id}.json"
            if out.exists() and not a.force:
                prev = json.loads(out.read_text(encoding="utf-8"))
                redo = {"error"} | ({"empty"} if a.retry_empty else set())
                if prev.get("status") not in redo:
                    skipped += 1
                    continue
            tasks.append((ex, ex_dir, pr, out))
    print(f"run {run}: {len(tasks)} problems to answer, {skipped} cached, model {a.model}, workers {a.workers}")
    if not tasks:
        return 0

    counts: dict[str, int] = {}
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(answer_problem, ex, ex_dir, pr, out, cfg): (ex, pr) for ex, ex_dir, pr, out in tasks}
        for i, fut in enumerate(as_completed(futs), 1):
            ex, pr = futs[fut]
            rec = fut.result()
            counts[rec["status"]] = counts.get(rec["status"], 0) + 1
            extra = f" {rec.get('seconds', '?')}s out={rec.get('output_tokens')}" if rec["status"] != "error" else f" {rec['error'][:80]}"
            print(f"[{i}/{len(tasks)}] {ex.exam_id} P{pr.problem_id}: {rec['status']}{extra}", flush=True)
    print(f"done in {round((time.monotonic() - t0) / 60, 1)} min: {counts}")
    return 1 if counts.get("error") else 0


if __name__ == "__main__":
    sys.exit(main())
