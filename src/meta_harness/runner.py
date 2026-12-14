"""Evaluate candidate harnesses × target models on an exam list; all pairs run in parallel.

  python -u src/meta_harness/runner.py --candidate c000_baseline c001_x --model MODEL [MODEL ...] [--screen 4]
  python -u src/meta_harness/runner.py --candidate c000_baseline --model MODEL --screen 1 --dry-run

Default exams: data/prepared_solutions/validation_set_v1.txt (the search set). Output:
  data/meta_harness/runs/<candidate>/<model>/candidate.json      code hash (an evaluated candidate is immutable)
  data/meta_harness/runs/<candidate>/<model>/<exam>/problems/<p>/{calls/NNN_*/, trace.jsonl, problem.json}
  data/meta_harness/runs/<candidate>/<model>/<exam>/{answers.json, provenance.json, grades/evaluation.json}
  data/meta_harness/runs/<candidate>/<model>/score.json          per-exam records + aggregate
META_HARNESS_MODE=text (mode.py): the same with src/meta_harness/candidates_text/, data/meta_harness_text/
and the text input (per_problem.problem_text) instead of page images.
Grading is the unchanged benchmark grader (eval.grade_exam, three judges, run_benchmark.JUDGE_DEFAULTS),
so scores compare with the baseline batches. Reruns reuse finished problems and grades.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import sys
import threading
import time
import traceback

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swissai import ROOT
from baseline_multimodal_harness import batch_common as common
from baseline_multimodal_harness import per_problem
from baseline_multimodal_harness.baseline_png_harness import exam_pages, validate_answers
from baseline_multimodal_harness.eval import grade_exam
from baseline_multimodal_harness.models import KIMI, MODEL_KINDS, MULTIMODAL_MODELS, Settings
from baseline_multimodal_harness.output_paths import model_slug
from baseline_multimodal_harness.run_benchmark import JUDGE_DEFAULTS, preflight
from meta_harness import api, lint, mode

CANDIDATES = mode.CANDIDATES          # pages: candidates/; text: candidates_text/ (mode.py)
RUNS = mode.BASE / "runs"             # pages: data/meta_harness/runs; text: data/meta_harness_text/runs
SEARCH_SET = ROOT / "data/prepared_solutions/validation_set_v1.txt"
# The search models (user, 2026-11-28): the two weak ones. Apertus thinks (time limits fall back to the
# non-thinking version, api.THINKING_FALLBACK); Mistral has no thinking control. Gemma (iteration 1) is history.
TARGETS = (api.APERTUS_THINKING, api.MISTRAL)
if mode.TEXT:  # text setup (user, 2026-12-05): Apertus 1.5 70B without thinking, and Mistral
    TARGETS = (api.APERTUS, api.MISTRAL)
SETTINGS_FIELDS = set(Settings.__dataclass_fields__)
# Problem requests in flight per judge per graded exam (JUDGE_DEFAULTS has 4). Parallelism only: grades
# are the same. 4 with several exams grading flooded the shared ~15 requests/minute (2026-11-27).
JUDGE_WORKERS = 2
# Judges for the search (user, 2026-11-30): Kimi K3.1 Pro alone, with the rubric it derived itself, instead of
# the benchmark's mean of three judges; a third of the grading requests. Recorded with every run folder.
# test_heldout.py grades with all three benchmark judges, so its scores compare with the baseline batches.
JUDGES_USED: tuple[str, ...] = (KIMI,)
ROLES = ("target", "target_fallback", "helper")
# Whole-exam grading attempts (2026-12-03): the judge hits its 880 s request budget on some large problems
# even after the grader's own single time-limit retry, which left 11 screen exams ungraded and blocked their
# candidates from promotion. A retry reuses every problem grade already saved (eval.grade_request caches them
# per problem, checked against the identical request), so only the failed problems are sent again.
GRADE_ATTEMPTS = 3
GRADE_RETRY_WAIT_SECONDS = 60


# -- candidates ---------------------------------------------------------------------------------
def candidate_path(cid: str) -> Path:
    return CANDIDATES / cid / "harness.py"


def code_sha(cid: str) -> str:
    return hashlib.sha256(candidate_path(cid).read_bytes()).hexdigest()


def load_candidate(cid: str):
    path = candidate_path(cid)
    if not path.is_file():
        raise ValueError(f"No candidate {cid} ({path})")
    spec = importlib.util.spec_from_file_location(f"meta_harness_candidate_{cid}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    meta = getattr(module, "META", None)
    if not isinstance(meta, dict) or meta.get("name") != cid or not callable(getattr(module, "answer_problem", None)):
        raise ValueError(f"{cid}: needs META with name '{cid}' and answer_problem(ctx)")
    for helper in meta.get("helpers", []):
        if helper not in MODEL_KINDS:
            raise ValueError(f"{cid}: helper {helper} is not in the reviewed model registry")
    for key, values in (meta.get("settings") or {}).items():
        if set(values) - SETTINGS_FIELDS:
            raise ValueError(f"{cid}: unknown settings {sorted(set(values) - SETTINGS_FIELDS)} for {key}")
    return module


def target_settings(module, model: str) -> Settings:
    """Settings(), then the setup's starting values api.SETUP_DEFAULTS[model] (temperature 1.0), then
    META.settings["default"], then META.settings[model] (only the seed c000 has per-model entries; lint
    forbids them now), then api.SETUP_FIXED[model] (thinking), which META cannot change."""
    table = module.META.get("settings") or {}
    return replace(Settings(), **{**api.SETUP_DEFAULTS.get(model, {}), **table.get("default", {}),
                                 **table.get(model, {}), **api.SETUP_FIXED.get(model, {})})


def claim_folder(pair: Path, cid: str, model: str) -> None:
    """Bind the pair folder to the candidate's code hash; a changed candidate must get a new ID."""
    pair.mkdir(parents=True, exist_ok=True)
    marker, sha = pair / "candidate.json", code_sha(cid)
    if marker.exists():
        recorded = json.loads(marker.read_text(encoding="utf-8"))
        if recorded["code_sha256"] != sha:
            raise ValueError(f"{cid} changed after it was evaluated on {model}; copy it to a new candidate ID")
        if recorded.get("judges", list(JUDGES_USED)) != list(JUDGES_USED):
            raise ValueError(f"{pair} was graded by {recorded.get('judges')}, not {list(JUDGES_USED)}")
        if recorded.get("api_policy") != api.POLICY:
            raise ValueError(f"{pair} was run under another setup rule (api.POLICY); archive that folder first")
        return
    common.save_json(marker, {"candidate": cid, "model": model, "code_sha256": sha, "api_policy": api.POLICY, "judges": list(JUDGES_USED),
                              "created_utc": datetime.now(timezone.utc).isoformat()})
    shutil.copy2(candidate_path(cid), pair / "harness.py")  # the exact code that produced these runs


# -- one problem --------------------------------------------------------------------------------
LONE_SURROGATE = re.compile(r"[\ud800-\udfff]")


def clean(value):
    """Replace lone UTF-16 surrogates (a model's escaped output such as "\\udccd") with U+FFFD: they cannot be
    written as UTF-8, and one in an answer crashed saving a whole exam (c043, 2026-12-04)."""
    if isinstance(value, str):
        return LONE_SURROGATE.sub("\ufffd", value)
    if isinstance(value, dict):
        return {clean(k): clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return value


def accept(answers, problem: dict) -> tuple[list[dict], list[str]]:
    """Keep the valid entries for listed (ID, type) pairs, first occurrence; return them and the missing IDs."""
    listed = {p["question_id"]: p["type"] for p in problem["parts"]}
    entries = answers.get("answers", []) if isinstance(answers, dict) else []
    kept, seen = [], set()
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict):
            continue
        qid = entry.get("question_id")
        if qid in seen or listed.get(qid) != entry.get("type") or not isinstance(entry.get("answer"), str):
            continue
        item = {"question_id": qid, "type": entry["type"], "answer": clean(entry["answer"])}
        try:
            validate_answers({"answers": [item]})
        except Exception:
            continue
        kept.append(item)
        seen.add(qid)
    order = [p["question_id"] for p in problem["parts"]]
    kept.sort(key=lambda a: order.index(a["question_id"]))
    return kept, [q for q in order if q not in seen]


def summarize_calls(calls: list[dict]) -> dict:
    out = {}
    for role in ROLES:
        mine = [c for c in calls if c.get("role") == role]
        usage = [c.get("usage") or {} for c in mine]
        out[role] = {"calls": len(mine), "completed": sum(c.get("status") == "completed" for c in mine),
                     "prompt_tokens": sum(u.get("prompt_tokens") or 0 for u in usage),
                     "completion_tokens": sum(u.get("completion_tokens") or 0 for u in usage),
                     "seconds": round(sum(c.get("seconds") or 0 for c in mine), 2)}
    return out


def run_problem(module, ctx: api.Context) -> dict:
    folder = ctx.out
    record_path = folder / "problem.json"
    if record_path.exists():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record.get("status") in {"completed", "partial", "failed"}:
            return {**record, "reused": True}
    if folder.exists():  # an interrupted attempt: keep it aside, start clean
        folder.rename(folder.with_name(f"{folder.name}.stale_{common.run_id()}"))
    folder.mkdir(parents=True)
    started, error = time.monotonic(), None
    try:
        answers = module.answer_problem(ctx)
    except Exception as exc:
        answers, error = None, {"type": type(exc).__name__, "message": str(exc)[:500],
                                "traceback": traceback.format_exc()[-3000:]}
    kept, missing = accept(answers, ctx.problem)
    calls = ctx.call_records()
    record = {"problem_id": ctx.problem_id, "status": "completed" if not missing else ("partial" if kept else "failed"),
              "answers": kept, "missing_question_ids": missing, "error": error,
              "seconds": round(time.monotonic() - started, 2), "calls": summarize_calls(calls),
              "helper_used": any(c.get("role") == "helper" for c in calls),
              "fallback_used": any(c.get("role") == "target_fallback" for c in calls),
              "dataset_text_used": ctx.used_dataset_text}
    record = clean(record)
    common.save_json(record_path, record)
    return record


# -- one exam -----------------------------------------------------------------------------------
def condition(helper_used: bool, dataset_text: bool) -> str:
    return "helper_assisted" if helper_used else "dataset_text" if dataset_text else "target_only"


def run_exam(module, cid: str, model: str, snapshot: dict, pair: Path, *, answer_workers: int,
             grade_lock: threading.Semaphore, grade: bool = True) -> dict:
    exam = snapshot["exam_id"]
    folder = ROOT / "data/items" / exam
    out = pair / exam
    references = json.loads(Path(snapshot["solution_path"]).read_text(encoding="utf-8"))["answers"]
    page_map, names = per_problem.exam_problems(folder, references, mode.MODE)
    pages = exam_pages(folder)
    excluded = per_problem.EXCLUDED_PAGES.get(exam, frozenset())
    # Text mode shows no page images: the problem text (ctx.problem_text()) is the input.
    allowed = {} if mode.TEXT else {n: p for n, p in enumerate(pages, 1) if n not in excluded}
    settings = target_settings(module, model)
    helpers = frozenset(module.META.get("helpers", []))

    def one(item):
        problem, name = item
        ctx = api.Context(exam_id=exam, problem=problem, pages=allowed, page_count=len(pages), target=model,
                          out=out / "problems" / name, helpers=helpers, settings=settings)
        return run_problem(module, ctx)

    started = time.monotonic()
    with ThreadPoolExecutor(max(1, min(answer_workers, len(names)))) as pool:
        records = list(pool.map(one, zip(page_map["problems"], names)))
    answers = [a for r in records for a in r["answers"]]
    missing = [q for r in records for q in r["missing_question_ids"]]
    calls = {role: {k: sum(r["calls"][role][k] for r in records) for k in records[0]["calls"][role]}
             for role in ROLES}
    entry = {"exam_id": exam, "max_points": snapshot["max_points"], "problems": len(records),
             "problems_completed": sum(r["status"] == "completed" for r in records),
             "problems_partial": sum(r["status"] == "partial" for r in records),
             "problems_failed": sum(r["status"] == "failed" for r in records),
             "missing_question_ids": missing, "answered_parts": len(answers), "parts": len(references),
             "calls": calls, "answer_wall_seconds": round(time.monotonic() - started, 2),
             "fallback_problems": sum(bool(r.get("fallback_used")) for r in records),
             "condition": condition(any(r["helper_used"] for r in records), any(r["dataset_text_used"] for r in records)),
             "errors": sorted({r["error"]["type"] for r in records if r.get("error")})}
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
    common.save_json(out / "provenance.json", {"candidate": cid, "code_sha256": code_sha(cid), "model": model,
                                               "settings": settings.record(model), "helpers": sorted(helpers),
                                               "answers_sha256": common.digest(answers_path),
                                               "problems": [{k: v for k, v in r.items() if k != "answers"} for r in records]})
    if not grade:
        return {**entry, "status": "answered"}
    return grade_answered(entry, cid, model, snapshot, pair, grade_lock=grade_lock)


def grade_answered(entry: dict, cid: str, model: str, snapshot: dict, pair: Path, *,
                   grade_lock: threading.Semaphore) -> dict:
    """The scored record of an exam whose answers.json is written; grades already on disk are reused."""
    exam = snapshot["exam_id"]
    out = pair / exam
    answers_path = out / "answers.json"
    evaluation = out / "grades" / "evaluation.json"
    if evaluation.exists():
        report = json.loads(evaluation.read_text(encoding="utf-8"))
    else:
        report = grade_with_retries(answers_path, Path(snapshot["solution_path"]), out / "grades", grade_lock,
                                    label=f"{cid} | {model.rsplit('/', 1)[-1]} | {exam}")
    return {**entry, "status": "scored", "graded": True, "percentage": report["percentage"],
            "per_judge_percentage": {m: r["percentage"] for m, r in report["per_judge"].items()},
            "percentage_mc_exact": report.get("percentage_mc_exact"),
            "judge_disagreement_flag": report.get("judge_disagreement_flag"),
            "provisional": report.get("provisional", False), "evaluation_path": str(evaluation)}


def grade_with_retries(answers_path: Path, solution_path: Path, grades: Path, grade_lock, *, label: str) -> dict:
    """Grade one exam with the unchanged grader; on a failure, grade again up to GRADE_ATTEMPTS times.
    Grades saved by an earlier or interrupted attempt are kept: the grader reuses a problem's grade only for
    the identical request, and refuses a folder whose answers, rubric or settings differ (then it is set aside)."""
    for attempt in range(1, GRADE_ATTEMPTS + 1):
        try:
            with grade_lock:
                return grade_exam(answers_path, solution_path, grades, judges=JUDGES_USED,
                                  **{**JUDGE_DEFAULTS, "workers": JUDGE_WORKERS})
        except Exception as exc:
            changed = isinstance(exc, ValueError) and ("changed" in str(exc) or "differs" in str(exc))
            if changed and grades.exists():  # saved grades belong to other inputs: start this exam afresh
                grades.rename(grades.with_name(f"grades.stale_{common.run_id()}"))
            if attempt == GRADE_ATTEMPTS:
                raise
            print(f"[{label}] grading failed ({type(exc).__name__}: {str(exc)[:120]}); "
                  f"attempt {attempt + 1}/{GRADE_ATTEMPTS} in {GRADE_RETRY_WAIT_SECONDS} s", flush=True)
            time.sleep(GRADE_RETRY_WAIT_SECONDS)
    raise AssertionError("unreachable")


# -- one candidate × model pair -------------------------------------------------------------------
def aggregate(score: dict) -> None:
    scored = [e for e in score["exams"].values() if e.get("status") == "scored"]
    score["scored_exams"] = len(scored)
    score["mean_percent"] = sum(e["percentage"] for e in scored) / len(scored) if scored else None
    observed = {e["condition"] for e in scored}
    score["condition"] = ("helper_assisted" if "helper_assisted" in observed else
                          "dataset_text" if "dataset_text" in observed else "target_only") if scored else None
    for role in ROLES:
        score[f"{role}_calls"] = {k: sum(e["calls"].get(role, {}).get(k, 0) for e in scored) for k in
                                  ("calls", "prompt_tokens", "completion_tokens", "seconds")} if scored else None
    score["problems"] = sum(e["problems"] for e in scored)
    score["problems_failed"] = sum(e["problems_failed"] for e in scored)
    score["fallback_problems"] = sum(e.get("fallback_problems", 0) for e in scored)
    score["problems_partial"] = sum(e["problems_partial"] for e in scored)
    score["missing_parts"] = sum(len(e["missing_question_ids"]) for e in scored)


def run_pair(cid: str, model: str, snapshots: list[dict], root: Path, *, exam_workers: int, answer_workers: int,
             grade_lock: threading.Semaphore, grade: bool = True) -> dict:
    module = load_candidate(cid)
    pair = root / cid / model_slug(model)
    claim_folder(pair, cid, model)
    score_path = pair / "score.json"
    score = json.loads(score_path.read_text(encoding="utf-8")) if score_path.exists() else {
        "candidate": cid, "model": model, "exams": {}}
    score.update(code_sha256=code_sha(cid), parent=module.META.get("parent"),
                 rationale=module.META.get("rationale"), declared_helpers=module.META.get("helpers", []),
                 settings=target_settings(module, model).record(model))
    lock = threading.Lock()

    def record(exam, step):
        try:
            entry = step()
        except Exception as exc:
            entry = {"exam_id": exam, "status": "error", "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
            traceback.print_exc()
        with lock:
            score["exams"][exam] = entry
            score["updated_utc"] = datetime.now(timezone.utc).isoformat()
            aggregate(score)
            common.save_json(score_path, score)
        shown = f"{entry['percentage']:.1f} %" if entry.get("percentage") is not None else entry["status"]
        print(f"[{cid} | {model.rsplit('/', 1)[-1]}] {exam}: {shown}", flush=True)
        return entry

    # Grading has its own threads: an answered exam waiting for grade_lock must not hold an answering worker.
    with ThreadPoolExecutor(max(1, len(snapshots))) as graders:
        def one(snapshot):
            exam = snapshot["exam_id"]
            entry = record(exam, lambda: run_exam(module, cid, model, snapshot, pair, answer_workers=answer_workers,
                                                  grade_lock=grade_lock, grade=False))
            if grade and entry["status"] == "answered":
                return graders.submit(record, exam, lambda: grade_answered(entry, cid, model, snapshot, pair,
                                                                           grade_lock=grade_lock))

        with ThreadPoolExecutor(max(1, exam_workers)) as pool:
            for queued in list(pool.map(one, snapshots)):
                if queued is not None:
                    queued.result()
    return score


def dry_run(cid: str, model: str, snapshots: list[dict]) -> None:
    """Local only: load and lint the candidate, check page maps, show the first request it would send."""
    import tempfile
    module = load_candidate(cid)
    snapshot = snapshots[0]
    folder = ROOT / "data/items" / snapshot["exam_id"]
    references = json.loads(Path(snapshot["solution_path"]).read_text(encoding="utf-8"))["answers"]
    page_map, names = per_problem.exam_problems(folder, references, mode.MODE)
    pages = exam_pages(folder)

    class Stop(Exception):
        pass

    class Preview(api.Context):
        def call(self, prompt, images=(), **kw):
            model = kw.get("model") or self.target
            base = kw.get("settings") or self.settings
            overrides = {k: v for k, v in kw.items() if k in SETTINGS_FIELDS}
            try:  # as api.Context.call: a thinking switch is dropped on a model without thinking control
                options = replace(base, **overrides).record(model)["request_options"]
            except ValueError:
                overrides.pop("thinking", None)
                options = replace(base, **overrides).record(model)["request_options"]
            print(f"--- {cid} -> {model} ({kw.get('label', 'call')}); images "
                  f"{[i if isinstance(i, int) else 'bytes' for i in images]}; settings {options}\n{prompt}\n---")
            raise Stop

    with tempfile.TemporaryDirectory() as tmp:
        problem = page_map["problems"][0]
        ctx = Preview(exam_id=snapshot["exam_id"], problem=problem, pages={} if mode.TEXT else dict(enumerate(pages, 1)),
                      page_count=len(pages), target=model, out=Path(tmp), settings=target_settings(module, model),
                      helpers=frozenset(module.META.get("helpers", [])))
        try:
            module.answer_problem(ctx)
        except Stop:
            pass
    for s in snapshots:
        pm, _ = per_problem.exam_problems(ROOT / "data/items" / s["exam_id"],
                                          json.loads(Path(s["solution_path"]).read_text(encoding="utf-8"))["answers"], mode.MODE)
        print(f"{s['exam_id']}: {len(pm['problems'])} problems, pages {[p['pages'] for p in pm['problems']]}")


def main() -> int:
    global JUDGE_WORKERS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--candidate", nargs="+", required=True)
    p.add_argument("--model", nargs="+", default=list(TARGETS))
    p.add_argument("--exams", type=Path, default=SEARCH_SET)
    p.add_argument("--screen", type=int, help="Only the first N exams of the list (cheap first pass)")
    p.add_argument("--out-root", type=Path, default=RUNS, help=argparse.SUPPRESS)  # test_heldout.py sets this
    p.add_argument("--exam-workers", type=int, default=2, help="Exams in parallel per candidate × model pair")
    p.add_argument("--answer-workers", type=int, default=2, help="Problems in parallel per exam")
    p.add_argument("--grade-workers", type=int, default=2, help="Exams graded at the same time (whole process)")
    p.add_argument("--judge-workers", type=int, default=JUDGE_WORKERS,
                   help="Problem requests in flight per judge per graded exam (default 2)")
    p.add_argument("--max-inflight", nargs="*", default=[], metavar="PROVIDER=N",
                   help="Answer requests in flight per provider, e.g. CSCS-Inference=8 (defaults in api._LIMITS)")
    p.add_argument("--no-grade", action="store_true", help="Answer only (inspect traces before paying for judges)")
    p.add_argument("--skip-lint", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    for model in args.model:
        if model not in (MODEL_KINDS if mode.TEXT else MULTIMODAL_MODELS):
            p.error(f"Not a reviewed {'' if mode.TEXT else 'multimodal '}model: {model}")
    JUDGE_WORKERS = args.judge_workers
    api.configure_limits({k: int(v) for k, v in (item.split("=", 1) for item in args.max_inflight)})
    ids = common.read_manifest(args.exams)[: args.screen or None]
    snapshots = preflight(ROOT, ids)
    for cid in args.candidate:
        problems = [] if args.skip_lint else lint.check(cid)
        if problems:
            print(f"{cid}: lint failed:\n  " + "\n  ".join(problems))
            return 2
        load_candidate(cid)
    if args.dry_run:
        for cid in args.candidate:
            for model in args.model:
                dry_run(cid, model, snapshots)
        return 0
    grade_lock = threading.Semaphore(args.grade_workers)
    pairs = [(c, m) for c in args.candidate for m in args.model]
    print(f"{len(pairs)} candidate × model pairs on {len(ids)} exams ({args.exams.name}), in parallel", flush=True)
    with ThreadPoolExecutor(len(pairs)) as pool:
        futures = {pair: pool.submit(run_pair, *pair, snapshots, args.out_root, exam_workers=args.exam_workers,
                                     answer_workers=args.answer_workers, grade_lock=grade_lock,
                                     grade=not args.no_grade) for pair in pairs}
    failed = 0
    for (cid, model), future in futures.items():
        try:
            score = future.result()
            mean = score["mean_percent"]
            print(f"{cid} | {model}: {mean if mean is None else round(mean, 2)} % over {score['scored_exams']} exams "
                  f"({score['condition']}; {score['problems_failed']} failed problems)")
        except Exception as exc:
            failed += 1
            print(f"{cid} | {model}: ERROR {type(exc).__name__}: {exc}")
    if args.out_root == RUNS:
        from meta_harness import frontier
        frontier.rebuild()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
