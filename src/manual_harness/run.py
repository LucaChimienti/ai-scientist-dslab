"""Run the manual post-stage candidates on a saved meta-harness run, independently of the search loop.

  python -u src/manual_harness/run.py --candidate m001_verify_decide --model MODEL [MODEL ...] [--screen N]
  python src/manual_harness/run.py --candidate m001_verify_decide m002_tools_only m003_verifier_only --dry-run
  python src/manual_harness/run.py --summary

A candidate is src/manual_harness/candidates/<id>/harness.py with
    META = {"name": ..., "parent": ..., "source_run": <loop candidate>, "author": "manual", ...}
    def revise_problem(ctx, prior) -> {"answers": [...], "verify": {...}}
It gets the same api.Context as a loop candidate, plus that problem's saved answers from the source run
(read-only, data/meta_harness/runs/<source_run>/<model>/). The source run's calls count against the same
24-call cap: ctx starts with them already recorded, so a candidate has 24 minus those left.

Output (never under data/meta_harness/):
  data/manual_harness/runs/<candidate>/<model>/candidate.json      code + tools hashes, source run, policy
  data/manual_harness/runs/<candidate>/<model>/<exam>/problems/<p>/{calls/, trace.jsonl, problem.json, verify.json}
  data/manual_harness/runs/<candidate>/<model>/<exam>/{answers.json, provenance.json, grades/}
  data/manual_harness/runs/<candidate>/<model>/score.json          per exam: source and new percentage
  data/manual_harness/summary.md                                   comparison table (also --summary)

Grading is the loop's (runner.grade_with_retries: unchanged grader, Kimi alone). Before grading an exam, the
source run's saved per-problem grades are copied in for every problem whose grading request is identical to
the saved one, so only problems with a changed answer are sent to the judge again.

Lint is the loop's (lint.check_source + check_common) with one exception: candidates may import
manual_harness.tools (deterministic SymPy checks, no files, network or models). Recorded in candidate.json.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import threading
import time
import traceback

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swissai import ROOT
from baseline_multimodal_harness import batch_common as common
from baseline_multimodal_harness import per_problem, rubrics
from baseline_multimodal_harness.baseline_png_harness import exam_pages, validate_answers
from baseline_multimodal_harness.eval import exam_label
from baseline_multimodal_harness.eval_helpers.evaluate_exam import build_request, judge_settings, problem_groups
from baseline_multimodal_harness.models import MULTIMODAL_MODELS
from baseline_multimodal_harness.output_paths import model_slug
from baseline_multimodal_harness.run_benchmark import JUDGE_DEFAULTS, preflight
from meta_harness import api, lint, runner

HERE = Path(__file__).resolve().parent
CANDIDATES = HERE / "candidates"
TOOLS = HERE / "tools.py"
RUNS = ROOT / "data/manual_harness/runs"
SUMMARY = ROOT / "data/manual_harness/summary.md"
NOTES_MARKER = "<!-- analysis: kept when --summary rebuilds the table above -->"
LOOP_DATA = ROOT / "data/meta_harness"
EXTRA_IMPORTS = frozenset({"manual_harness.tools"})
DEFAULT_INFLIGHT = {"CSCS-Inference": 1, "RCP-AIaaS": 1}
DONE = {"completed", "partial", "failed"}
JUDGE_SETTING_KEYS = ("glm_reasoning_effort", "deepseek_reasoning_effort", "gpt_oss_reasoning_effort",
                      "max_tokens", "timeout", "max_seconds")


# -- candidates ---------------------------------------------------------------------------------
def candidate_path(cid: str) -> Path:
    return CANDIDATES / cid / "harness.py"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lint_candidate(cid: str) -> list[str]:
    """The loop's checks, with manual_harness.tools added to the allowed imports (this process only)."""
    path = candidate_path(cid)
    if not path.is_file():
        return [f"missing {path}"]
    source = path.read_text(encoding="utf-8")
    allowed = lint.ALLOWED_IMPORTS
    lint.ALLOWED_IMPORTS = allowed | EXTRA_IMPORTS
    try:
        problems = lint.check_source(source)
    finally:
        lint.ALLOWED_IMPORTS = allowed
    return problems or lint.check_common(source)


def load_candidate(cid: str):
    path = candidate_path(cid)
    if not path.is_file():
        raise ValueError(f"No candidate {cid} ({path})")
    spec = importlib.util.spec_from_file_location(f"manual_harness_candidate_{cid}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    meta = getattr(module, "META", None)
    if not isinstance(meta, dict) or meta.get("name") != cid or not callable(getattr(module, "revise_problem", None)):
        raise ValueError(f"{cid}: needs META with name '{cid}' and revise_problem(ctx, prior)")
    if not meta.get("source_run"):
        raise ValueError(f"{cid}: META needs source_run (the saved loop run it revises)")
    if meta.get("helpers"):
        raise ValueError(f"{cid}: manual candidates run target_only (no helpers)")
    for key, values in (meta.get("settings") or {}).items():
        if set(values) - runner.SETTINGS_FIELDS:
            raise ValueError(f"{cid}: unknown settings {sorted(set(values) - runner.SETTINGS_FIELDS)} for {key}")
    return module


def source_pair(module, model: str) -> Path:
    pair = runner.RUNS / module.META["source_run"] / model_slug(model)
    if not (pair / "candidate.json").is_file():
        raise ValueError(f"No saved run of {module.META['source_run']} on {model} ({pair})")
    return pair


def claim_folder(pair: Path, cid: str, model: str, source: Path) -> None:
    """Bind the pair folder to the candidate's code, the tools module and the source run."""
    pair.mkdir(parents=True, exist_ok=True)
    marker = pair / "candidate.json"
    source_marker = json.loads((source / "candidate.json").read_text(encoding="utf-8"))
    record = {"candidate": cid, "model": model, "code_sha256": sha(candidate_path(cid)), "tools_sha256": sha(TOOLS),
              "api_policy": api.POLICY, "judges": list(runner.JUDGES_USED),
              "source_run": str(source.relative_to(ROOT)), "source_code_sha256": source_marker["code_sha256"],
              "lint_exception": sorted(EXTRA_IMPORTS)}
    if marker.exists():
        saved = json.loads(marker.read_text(encoding="utf-8"))
        for key in ("code_sha256", "tools_sha256", "api_policy", "judges", "source_run", "source_code_sha256"):
            if saved.get(key) != record[key]:
                raise ValueError(f"{pair}: {key} changed since this folder was run; use a new candidate ID "
                                 f"(or archive the folder)")
        return
    common.save_json(marker, {**record, "created_utc": datetime.now(timezone.utc).isoformat()})
    shutil.copy2(candidate_path(cid), pair / "harness.py")
    shutil.copy2(TOOLS, pair / "tools.py")


# -- one problem --------------------------------------------------------------------------------
def read_trace(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def prior_context(problem: dict, source_problem: Path, **kwargs) -> tuple[api.Context, dict]:
    """A Context whose call list starts with the source run's calls (marked prior), so the 24-call cap
    covers both stages; and the saved problem record."""
    record = json.loads((source_problem / "problem.json").read_text(encoding="utf-8"))
    calls = [{**c, "prior": True} for c in read_trace(source_problem / "trace.jsonl")]
    return api.Context(problem=problem, _calls=calls, **kwargs), record


def new_calls(ctx: api.Context) -> list[dict]:
    return [c for c in ctx.call_records() if not c.get("prior")]


def run_problem(module, ctx: api.Context, prior: dict) -> dict:
    folder = ctx.out
    record_path = folder / "problem.json"
    if record_path.exists():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record.get("status") in DONE:
            return {**record, "reused": True}
    if folder.exists():  # an interrupted attempt: keep it aside, start clean
        folder.rename(folder.with_name(f"{folder.name}.stale_{common.run_id()}"))
    folder.mkdir(parents=True)
    started, error, report = time.monotonic(), None, None
    saved = {a["question_id"]: a for a in prior.get("answers", [])}
    result = None
    if saved:
        try:
            result = module.revise_problem(ctx, [dict(a) for a in saved.values()])
            report = result.get("verify") if isinstance(result, dict) else None
        except Exception as exc:
            error = {"type": type(exc).__name__, "message": str(exc)[:500], "traceback": traceback.format_exc()[-3000:]}
    kept, _ = runner.accept(result, ctx.problem)
    revised = {a["question_id"]: a for a in kept}
    # Every saved answer stays unless the candidate returned a valid replacement for it.
    answers = [revised.get(qid, a) for qid, a in saved.items()]
    order = [p["question_id"] for p in ctx.problem["parts"]]
    answers.sort(key=lambda a: order.index(a["question_id"]))
    changed = [a["question_id"] for a in answers if a["answer"] != saved[a["question_id"]]["answer"]]
    if report is not None:
        common.save_json(folder / "verify.json", runner.clean(report))
    calls = new_calls(ctx)
    record = {"problem_id": ctx.problem_id, "status": prior.get("status", "failed") if saved else "failed",
              "answers": answers, "missing_question_ids": prior.get("missing_question_ids", []),
              "changed_question_ids": changed, "error": error, "skipped": (report or {}).get("skipped"),
              "seconds": round(time.monotonic() - started, 2), "calls": runner.summarize_calls(calls),
              "prior_calls": len(ctx.call_records()) - len(calls),
              "helper_used": False, "fallback_used": any(c.get("role") == "target_fallback" for c in calls),
              "dataset_text_used": ctx.used_dataset_text}
    if not saved:
        record["skipped"] = "no saved answers in the source run"
    record = runner.clean(record)
    common.save_json(record_path, record)
    return record


# -- grading ------------------------------------------------------------------------------------
def judge_kwargs() -> dict:
    return {k: JUDGE_DEFAULTS[k] for k in JUDGE_SETTING_KEYS}


def problem_requests(answers_path: Path, solution_path: Path, judge: str) -> dict[str, dict]:
    """The grader's per-problem requests for these answers (as eval.grade_with_judge builds them)."""
    rubric_path = rubrics.rubric_path(solution_path, judge)
    identity = exam_label(solution_path)
    rubric = rubrics.load_rubric(rubric_path, solution_path, exam_id=identity)
    settings = judge_settings(judge, **judge_kwargs())
    args = (identity, rubric_path.read_bytes(), answers_path.read_bytes(), judge, settings)
    return {pid: build_request(*args, only=ids) for pid, ids in problem_groups(rubric["answers"])}


def seed_grades(source_exam: Path, answers_path: Path, solution_path: Path, grades: Path) -> dict:
    """Copy the source run's saved problem grades whose request equals the new one. Returns counts."""
    counts = {"reused": 0, "to_grade": 0}
    for judge in runner.JUDGES_USED:
        saved_root = source_exam / "grades" / model_slug(judge) / "problems"
        target_root = grades / model_slug(judge) / "problems"
        for pid, request in problem_requests(answers_path, solution_path, judge).items():
            saved, target = saved_root / pid, target_root / pid
            if target.exists():
                continue
            same = (saved / "grades.json").is_file() and (saved / "request.json").is_file() and \
                json.loads((saved / "request.json").read_text(encoding="utf-8")) == request
            if same:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(saved, target, ignore=shutil.ignore_patterns("attempts"))
                counts["reused"] += 1
            else:
                counts["to_grade"] += 1
    return counts


# -- one exam -----------------------------------------------------------------------------------
def exam_problems(snapshot: dict):
    folder = ROOT / "data/items" / snapshot["exam_id"]
    references = json.loads(Path(snapshot["solution_path"]).read_text(encoding="utf-8"))["answers"]
    page_map, names = per_problem.exam_problems(folder, references, "pages")
    return folder, references, page_map, names


def run_exam(module, cid: str, model: str, snapshot: dict, pair: Path, source: Path, *, answer_workers: int,
             grade_lock: threading.Semaphore, grade: bool = True) -> dict:
    exam = snapshot["exam_id"]
    folder, references, page_map, names = exam_problems(snapshot)
    source_exam, out = source / exam, pair / exam
    if not (source_exam / "answers.json").is_file():
        raise ValueError(f"The source run has no answers for {exam}")
    pages = exam_pages(folder)
    excluded = per_problem.EXCLUDED_PAGES.get(exam, frozenset())
    allowed = {n: p for n, p in enumerate(pages, 1) if n not in excluded}
    settings = runner.target_settings(module, model)

    def one(item):
        problem, name = item
        ctx, prior = prior_context(problem, source_exam / "problems" / name, exam_id=exam, pages=allowed,
                                   page_count=len(pages), target=model, out=out / "problems" / name,
                                   helpers=frozenset(), settings=settings)
        return run_problem(module, ctx, prior)

    started = time.monotonic()
    with ThreadPoolExecutor(max(1, min(answer_workers, len(names)))) as pool:
        records = list(pool.map(one, zip(page_map["problems"], names)))
    answers = [a for r in records for a in r["answers"]]
    calls = {role: {k: sum(r["calls"][role][k] for r in records) for k in records[0]["calls"][role]}
             for role in runner.ROLES}
    source_score = json.loads((source / "score.json").read_text(encoding="utf-8"))["exams"].get(exam, {})
    entry = {"exam_id": exam, "max_points": snapshot["max_points"], "problems": len(records),
             "problems_completed": sum(r["status"] == "completed" for r in records),
             "problems_partial": sum(r["status"] == "partial" for r in records),
             "problems_failed": sum(r["status"] == "failed" for r in records),
             "problems_skipped": sum(bool(r.get("skipped")) for r in records),
             "missing_question_ids": [q for r in records for q in r["missing_question_ids"]],
             "changed_question_ids": [q for r in records for q in r.get("changed_question_ids", [])],
             "answered_parts": len(answers), "parts": len(references), "calls": calls,
             "prior_calls": sum(r.get("prior_calls", 0) for r in records),
             "answer_wall_seconds": round(time.monotonic() - started, 2),
             "fallback_problems": sum(bool(r.get("fallback_used")) for r in records), "condition": "target_only",
             "errors": sorted({r["error"]["type"] for r in records if r.get("error")}),
             "source_percentage": source_score.get("percentage")}
    if not answers:
        return {**entry, "status": "scored", "percentage": 0.0, "graded": False,
                "note": "no problem answered: every part scores 0"}
    answers_path = out / "answers.json"
    value = {"answers": answers}
    validate_answers(value)
    text = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    if not answers_path.exists() or answers_path.read_text(encoding="utf-8") != text:
        common.atomic_write(answers_path, text)
        if (out / "grades").exists():  # answers changed: earlier grades no longer apply
            (out / "grades").rename(out / f"grades.stale_{common.run_id()}")
    common.save_json(out / "provenance.json", {
        "candidate": cid, "code_sha256": sha(candidate_path(cid)), "tools_sha256": sha(TOOLS), "model": model,
        "settings": settings.record(model), "source_exam": str(source_exam.relative_to(ROOT)),
        "answers_sha256": common.digest(answers_path),
        "problems": [{k: v for k, v in r.items() if k != "answers"} for r in records]})
    if not grade:
        return {**entry, "status": "answered"}
    evaluation = out / "grades" / "evaluation.json"
    if evaluation.exists():
        report = json.loads(evaluation.read_text(encoding="utf-8"))
    else:
        entry["grade_cache"] = seed_grades(source_exam, answers_path, Path(snapshot["solution_path"]), out / "grades")
        report = runner.grade_with_retries(answers_path, Path(snapshot["solution_path"]), out / "grades", grade_lock,
                                           label=f"{cid} | {model.rsplit('/', 1)[-1]} | {exam}")
    return {**entry, "status": "scored", "graded": True, "percentage": report["percentage"],
            "per_judge_percentage": {m: r["percentage"] for m, r in report["per_judge"].items()},
            "provisional": report.get("provisional", False), "evaluation_path": str(evaluation)}


# -- one candidate × model pair -------------------------------------------------------------------
def aggregate(score: dict) -> None:
    runner.aggregate(score)
    scored = [e for e in score["exams"].values() if e.get("status") == "scored"]
    sources = [e["source_percentage"] for e in scored if e.get("source_percentage") is not None]
    score["source_mean_percent"] = sum(sources) / len(sources) if len(sources) == len(scored) and scored else None
    score["changed_parts"] = sum(len(e.get("changed_question_ids", [])) for e in scored)
    score["problems_skipped"] = sum(e.get("problems_skipped", 0) for e in scored)


def run_pair(cid: str, model: str, snapshots: list[dict], root: Path, *, exam_workers: int, answer_workers: int,
             grade_lock: threading.Semaphore, grade: bool = True) -> dict:
    module = load_candidate(cid)
    source = source_pair(module, model)
    pair = root / cid / model_slug(model)
    claim_folder(pair, cid, model, source)
    score_path = pair / "score.json"
    score = json.loads(score_path.read_text(encoding="utf-8")) if score_path.exists() else {
        "candidate": cid, "model": model, "exams": {}}
    score.update(code_sha256=sha(candidate_path(cid)), tools_sha256=sha(TOOLS), source_run=module.META["source_run"],
                 rationale=module.META.get("rationale"), settings=runner.target_settings(module, model).record(model))
    lock = threading.Lock()

    def one(snapshot):
        exam = snapshot["exam_id"]
        try:
            entry = run_exam(module, cid, model, snapshot, pair, source, answer_workers=answer_workers,
                             grade_lock=grade_lock, grade=grade)
        except Exception as exc:
            entry = {"exam_id": exam, "status": "error", "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
            traceback.print_exc()
        with lock:
            score["exams"][exam] = entry
            score["updated_utc"] = datetime.now(timezone.utc).isoformat()
            aggregate(score)
            common.save_json(score_path, score)
        shown = (f"{entry['source_percentage']:.1f} -> {entry['percentage']:.1f} %"
                 if entry.get("percentage") is not None and entry.get("source_percentage") is not None
                 else entry["status"])
        print(f"[{cid} | {model.rsplit('/', 1)[-1]}] {exam}: {shown}", flush=True)

    with ThreadPoolExecutor(max(1, exam_workers)) as pool:
        list(pool.map(one, snapshots))
    return score


# -- summary ------------------------------------------------------------------------------------
def part_points(evaluation_dir: Path) -> dict[str, float]:
    """question_id -> awarded points (mean over the judges graded)."""
    totals: dict[str, list[float]] = {}
    for judge in runner.JUDGES_USED:
        path = evaluation_dir / model_slug(judge) / "grades.json"
        if not path.is_file():
            return {}
        for g in json.loads(path.read_text(encoding="utf-8"))["grades"]:
            totals.setdefault(g["rubric_item"], []).append(float(g["awarded_points"]))
    return {k: sum(v) / len(v) for k, v in totals.items()}


def pair_summary(pair: Path) -> dict | None:
    score_path, marker = pair / "score.json", pair / "candidate.json"
    if not score_path.is_file() or not marker.is_file():
        return None
    score = json.loads(score_path.read_text(encoding="utf-8"))
    source = ROOT / json.loads(marker.read_text(encoding="utf-8"))["source_run"]
    row = {"candidate": score["candidate"], "model": score["model"], "exams": score.get("scored_exams", 0),
           "source": score.get("source_mean_percent"), "new": score.get("mean_percent"),
           "flagged": 0, "parts": 0, "keep": 0, "revise": 0, "revert": 0, "na_tools": 0, "fr_parts": 0,
           "changed": 0, "up": 0, "down": 0, "same": 0, "points_delta": 0.0, "problems": 0, "skipped": 0,
           "new_calls": 0, "new_tokens": 0}
    for exam, entry in score["exams"].items():
        if entry.get("status") != "scored":
            continue
        for role in runner.ROLES:
            c = entry["calls"].get(role, {})
            row["new_calls"] += c.get("calls", 0)
            row["new_tokens"] += c.get("prompt_tokens", 0) + c.get("completion_tokens", 0)
        row["problems"] += entry.get("problems", 0)
        row["skipped"] += entry.get("problems_skipped", 0)
        for verify in sorted((pair / exam / "problems").glob("*/verify.json")):
            report = json.loads(verify.read_text(encoding="utf-8"))
            for part in report.get("parts", {}).values():
                row["parts"] += 1
                row["flagged"] += bool(part.get("flagged"))
                outcome = part.get("outcome", "")
                row["keep"] += outcome.startswith("keep")
                row["revise"] += outcome == "revise"
                row["revert"] += outcome.startswith("revert")
                if part.get("checks"):
                    row["fr_parts"] += 1
                    row["na_tools"] += all(r["status"] != "fail" and r["status"] != "pass"
                                           for k, r in part["checks"].items() if k != "parse")
        changed = entry.get("changed_question_ids", [])
        row["changed"] += len(changed)
        before, after = part_points(source / exam / "grades"), part_points(pair / exam / "grades")
        for qid in changed:
            if qid in before and qid in after:
                delta = after[qid] - before[qid]
                row["points_delta"] += delta
                row["up" if delta > 0 else "down" if delta < 0 else "same"] += 1
    return row


def write_summary(root: Path) -> str:
    rows = [r for pair in sorted(root.glob("*/*")) if pair.is_dir() for r in [pair_summary(pair)] if r]
    lines = [f"# Manual post-stage runs ({datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M')} UTC)", "",
             "Mean exam % graded by the loop's search judge; source = the saved run that was revised (same answers "
             "before the post-stage). Changed parts: graded before → after, by points (up / down / same).", "",
             "| candidate | model | exams | source % | new % | Δ | flagged / parts | keep | revise | reverted "
             "| tools n/a (FR) | changed: up / down / same | Δ points on changed | skipped problems "
             "| new calls / problem | new tokens / problem |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        fmt = lambda v: "" if v is None else f"{v:.1f}"
        delta = r["new"] - r["source"] if r["new"] is not None and r["source"] is not None else None
        per = max(r["problems"], 1)
        lines.append(f"| {r['candidate']} | {r['model'].rsplit('/', 1)[-1]} | {r['exams']} | {fmt(r['source'])} | "
                     f"{fmt(r['new'])} | {'' if delta is None else f'{delta:+.1f}'} | {r['flagged']} / {r['parts']} | "
                     f"{r['keep']} | {r['revise']} | {r['revert']} | {r['na_tools']} / {r['fr_parts']} | "
                     f"{r['up']} / {r['down']} / {r['same']} | {r['points_delta']:+.1f} | {r['skipped']} | "
                     f"{r['new_calls'] / per:.1f} | {r['new_tokens'] / per:.0f} |")
    text = "\n".join(lines) + "\n"
    if root == RUNS:
        # Hand-written analysis below NOTES_MARKER survives a rebuild of the table.
        notes = ""
        if SUMMARY.is_file():
            old = SUMMARY.read_text(encoding="utf-8")
            if NOTES_MARKER in old:
                notes = "\n" + old[old.index(NOTES_MARKER):]
        common.atomic_write(SUMMARY, text + notes)
    return text


# -- dry run ------------------------------------------------------------------------------------
class Stop(Exception):
    pass


def dry_run(cid: str, model: str, snapshots: list[dict]) -> None:
    """Local only: source run present for every exam, call budget left per problem, the grade cache
    reproduces the source run's requests, and the first prompt the candidate would send."""
    module = load_candidate(cid)
    source = source_pair(module, model)
    needed = 4 if getattr(module, "MODE", {}).get("verifier", True) else 3
    problems = short = no_answers = reusable = total = 0
    for snapshot in snapshots:
        exam = snapshot["exam_id"]
        folder, references, page_map, names = exam_problems(snapshot)
        for name in names:
            src = source / exam / "problems" / name
            problems += 1
            record = json.loads((src / "problem.json").read_text(encoding="utf-8"))
            no_answers += not record.get("answers")
            short += api.MAX_CALLS_PER_PROBLEM - len(read_trace(src / "trace.jsonl")) < needed
        answers_path = source / exam / "answers.json"
        for judge in runner.JUDGES_USED:
            saved_root = source / exam / "grades" / model_slug(judge) / "problems"
            for pid, request in problem_requests(answers_path, Path(snapshot["solution_path"]), judge).items():
                total += 1
                saved = saved_root / pid / "request.json"
                reusable += saved.is_file() and json.loads(saved.read_text(encoding="utf-8")) == request
    print(f"{cid} | {model.rsplit('/', 1)[-1]}: source {source.relative_to(ROOT)}; {problems} problems, "
          f"{no_answers} without saved answers, {short} with fewer than {needed} calls left; "
          f"grade cache: {reusable}/{total} saved problem requests reproduced for unchanged answers")

    import tempfile
    snapshot = snapshots[0]
    exam = snapshot["exam_id"]
    folder, references, page_map, names = exam_problems(snapshot)
    pages = exam_pages(folder)

    class Preview(api.Context):
        def call(self, prompt, images=(), **kw):
            print(f"--- {cid} -> {kw.get('model') or self.target} ({kw.get('label', 'call')}); "
                  f"images {[i if isinstance(i, int) else 'bytes' for i in images]}; "
                  f"{len(self.call_records())} calls already used\n{prompt[:4000]}\n---")
            raise Stop

    with tempfile.TemporaryDirectory() as tmp:
        problem, name = page_map["problems"][0], names[0]
        src = source / exam / "problems" / name
        record = json.loads((src / "problem.json").read_text(encoding="utf-8"))
        ctx = Preview(exam_id=exam, problem=problem, pages=dict(enumerate(pages, 1)), page_count=len(pages),
                      target=model, out=Path(tmp), settings=runner.target_settings(module, model),
                      _calls=[{**c, "prior": True} for c in read_trace(src / "trace.jsonl")])
        try:
            module.revise_problem(ctx, record.get("answers", []))
        except Stop:
            pass


# -- main ---------------------------------------------------------------------------------------
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--candidate", nargs="+")
    p.add_argument("--model", nargs="+", default=list(runner.TARGETS))
    p.add_argument("--exams", type=Path, default=runner.SEARCH_SET)
    p.add_argument("--screen", type=int, help="Only the first N exams of the list")
    p.add_argument("--out-root", type=Path, default=RUNS)
    p.add_argument("--exam-workers", type=int, default=1)
    p.add_argument("--answer-workers", type=int, default=1)
    p.add_argument("--grade-workers", type=int, default=2)
    p.add_argument("--judge-workers", type=int, default=runner.JUDGE_WORKERS)
    p.add_argument("--max-inflight", nargs="*", default=[f"{k}={v}" for k, v in DEFAULT_INFLIGHT.items()],
                   metavar="PROVIDER=N", help="Answer requests in flight per provider (default 1 each: the loop "
                                              "shares the endpoints)")
    p.add_argument("--no-grade", action="store_true")
    p.add_argument("--skip-lint", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summary", action="store_true", help="Only rebuild and print the summary table")
    args = p.parse_args()
    root = args.out_root.resolve()
    if root == LOOP_DATA.resolve() or LOOP_DATA.resolve() in root.parents:
        p.error("--out-root must be outside data/meta_harness (the loop's folder)")
    if args.summary:
        print(write_summary(root))
        return 0
    if not args.candidate:
        p.error("--candidate is required")
    for model in args.model:
        if model not in MULTIMODAL_MODELS:
            p.error(f"Not a reviewed multimodal model: {model}")
    runner.JUDGE_WORKERS = args.judge_workers
    api.configure_limits({k: int(v) for k, v in (item.split("=", 1) for item in args.max_inflight)})
    ids = common.read_manifest(args.exams)[: args.screen or None]
    snapshots = preflight(ROOT, ids)
    for cid in args.candidate:
        problems = [] if args.skip_lint else lint_candidate(cid)
        if problems:
            print(f"{cid}: lint failed:\n  " + "\n  ".join(problems))
            return 2
        load_candidate(cid)
        print(f"{cid}: lint ok (with the manual_harness.tools exception)")
    if args.dry_run:
        for cid in args.candidate:
            for model in args.model:
                dry_run(cid, model, snapshots)
        return 0
    grade_lock = threading.Semaphore(args.grade_workers)
    pairs = [(c, m) for c in args.candidate for m in args.model]
    print(f"{len(pairs)} candidate × model pairs on {len(ids)} exams ({args.exams.name}), in parallel", flush=True)
    with ThreadPoolExecutor(len(pairs)) as pool:
        futures = {pair: pool.submit(run_pair, *pair, snapshots, root, exam_workers=args.exam_workers,
                                     answer_workers=args.answer_workers, grade_lock=grade_lock,
                                     grade=not args.no_grade) for pair in pairs}
    failed = 0
    for (cid, model), future in futures.items():
        try:
            score = future.result()
            print(f"{cid} | {model}: {score.get('source_mean_percent')} -> {score.get('mean_percent')} % over "
                  f"{score['scored_exams']} exams; {score['changed_parts']} parts changed")
        except Exception as exc:
            failed += 1
            print(f"{cid} | {model}: ERROR {type(exc).__name__}: {exc}")
    print(write_summary(root))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
