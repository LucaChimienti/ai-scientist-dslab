"""Answer an exam one problem per request, with optional code execution (copy of per_problem.py).

Copied from src/baseline_multimodal_harness/per_problem.py on 2026-12-07; the baseline is never edited.
Differences from the copy's source, all in this file and converse.py:
  - Each attempt is converse.converse() instead of run_pngs. With code_rounds=0 (--code-exec off) the prompt
    and the request are the baseline's (tests check the prompt), so "off" reproduces the baseline.
  - With code_rounds>0 (--code-exec on) the prompt gets CODE_NOTE, and the model may run up to that many
    Python blocks in the sandbox (sandbox.py, helpers.py) before it returns the JSON answers.
  - answer_seconds is the whole conversation (model turns + code runs); time limits are still judged on the
    last request, as the endpoint cut-off applies per request.
  - Provenance records code_exec (rounds, timeout, backend, helpers hash) and per-problem code-run counts.

Baseline description follows.


The page map data/items/<course>/<stem>/problem_pages.json (written by prepare_from_dataset.py)
holds question-side data only: problem titles, page numbers, part IDs, types and points, and the
problem as transcribed in the dataset (context, questions, options, figure pages, figure
descriptions). Input modes:
  pages  front matter (all pages before the first problem) + the problem's pages as images
  text   the transcribed problem with its figure descriptions, no images (any model, text-only included)
(text+figures was dropped on 2026-11-14.) Both modes share the answer instructions, the JSON answer
format and the checks, so their scores differ only by input. Each problem is a separate run_pngs
request, several at a time, and must answer exactly the listed IDs with the listed types, so answers
carry the dataset's IDs.

Failures: rate limits and server errors are retried after waits. A time or token limit (the
endpoint's ~900 s cut-off, our time budget, or output cut at max_tokens) is retried once at
reasoning effort low when the model has an effort control (models.lower_effort); if that also hits
a limit, the problem is left unanswered. A stream that CSCS-Inference drops at its ~300 s cut-off counts
as a time limit (STREAM_CUTOFF_SECONDS, v5); before v5 only drops after max_seconds / 2 did. A model
without an effort control that runs with thinking on (Gemma 4) gets, once all its attempts have failed for
any reason, up to MAX_ATTEMPTS more with thinking off (thinking_off_fill, v5): the baseline's
fill_unanswered.py --thinking-off, done within the run. Models without an effort control, and format or transport
failures, get up to MAX_ATTEMPTS attempts. An unanswered problem scores 0 (the judges award 0 for its
parts) and is recorded. Every problem records the effort that produced its answer, its answer time
and its total time, so a batch can report the fallback rate and a strict score without fallbacks.

Output of one exam run: problems/<problem>/<attempt>/ (as run_pngs writes it), the merged
answers.json and provenance.json. Completed problems in the same run folder are reused on resume.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import re
import statistics
import time

from jsonschema import ValidationError

from baseline_multimodal_harness import batch_common as common
from baseline_multimodal_harness.baseline_png_harness import ANSWER_SCHEMA, exam_pages, validate_answers, write_json
from dataclasses import replace
from baseline_multimodal_harness.models import LOW_EFFORT_KINDS, MODEL_KINDS, Settings, lower_effort
from baseline_multimodal_harness.recovery import retryable_api_error

from code_exec_harness import sandbox
from code_exec_harness.converse import converse

INPUT_MODES = ("pages", "text")
INTRO = {
    "pages": """Answer Problem {problem} of the physics exam shown in the attached page images.
The images are the exam's opening pages (cover, instructions and any formula sheet, up to the
first problem) and the pages of this problem, in original page order; they may also show parts of
other problems, which you must not answer. Read the text, equations, diagrams, and answer options
directly from the images.""",
    "text": """Answer Problem {problem} of a physics exam, transcribed below.
Figures are not shown; where the text contains a bracketed figure description, rely on it and on
the problem text, make the most reasonable assumption if something is missing, and still answer.""",
}
INSTRUCTIONS = r"""Return one JSON object with an "answers" array containing exactly these entries, in this order,
with each question_id and type copied exactly:
{parts}

Each entry has:
- "question_id" and "type" as listed above.
- "answer": for multiple choice, ONLY the selected option label in lowercase,
  as printed ("a", "b", "iii", etc.), with no explanation; if the question asks
  for every correct option, give all selected labels comma-separated ("a,c").
  For free response, provide the answer in the exam's language, including the
  derivation or justification requested, final expressions and units. Express
  mathematics using LaTeX strings with backslashes properly escaped for JSON.
  For a requested sketch, describe its geometry, axes, labels, and essential
  features precisely in words.

Do not include grades, rubrics, or copied questions.
Return valid JSON only, without Markdown fences or commentary.
"""
CODE_NOTE = r"""

You can run Python to calculate, check algebra or convert units before you answer. To run code, reply
with one ```python code block and nothing else; you will get its printed output back. Each run starts fresh
(re-define what you need), has a {timeout:g} s limit and no files or network. You have at most {rounds}
runs for this problem. Preloaded: sp (SymPy), math, Fraction; u (units: u.m, u.s, u.kg, u.N, u.J, u.eV,
u.cm, u.nm, u.K, u.V, u.T ...); const (constants with units: const.g, c, h, hbar, e, m_e, m_p, k_B, N_A, R,
eps0, mu0, G, sigma_SB); to_unit(q, unit) -> float; dims(q) -> dimension; num(x, digits); nsolve.
numpy and scipy are not installed: use SymPy and math.
Example: print(to_unit(sp.sqrt(2*const.g*2*u.m), u.m/u.s)). Use print() to see results.
Code is optional: use it only where a calculation helps. When you are done, reply with the JSON
answers only (no code block), as specified above; the answers must be complete on their own, since the
code and its output are not graded.
"""
RETRY_NOTE = """
Your previous reply could not be used. Return exactly the listed entries, each question_id once
with its listed type, as one valid JSON object. Double every LaTeX backslash inside JSON strings.
"""
MAX_ATTEMPTS = 3
# Seconds, for HTTP 429 and 5xx, each varied by +-25 %; not counted as attempts (see eval.TRANSIENT_WAITS).
TRANSIENT_WAITS = (30, 60, 120, 240, 300, 300, 300, 300)
POLICY = {"version": 3, "max_attempts": MAX_ATTEMPTS, "transient_waits": list(TRANSIENT_WAITS),
          "time_limit": "one retry at reasoning effort low when the model has an effort control, else attempts",
          "unanswered_fill": "no effort control + thinking on: after the last attempt, up to max_attempts more "
                             "with thinking off, recorded as a fallback (v5)",
          "failed_problem": "left unanswered; the judges award 0 for its parts",
          "pages_input": "front matter (every page before the first problem's first page) + the problem's pages"
                         " + a formula appendix printed after the problems (APPENDIX_PAGES)"}
# Formula appendices printed AFTER the last problem (pages of a textbook's formula tables). The page
# map gives them only to the last problem; every problem should see them, like the front matter.
# Found 2026-11-08 by viewing every page that only the last problem sees, in all 86 exams.
APPENDIX_PAGES = {"PhysikII/o5o8kxpx": [15, 16, 17], "PhysikII/mryagt1e": [12, 13, 14]}
# Pages that must never reach a model: the exam PDF itself contains the official solutions. In
# MathematischeMethodenderPhysikI/ui0tqriu pages 6-23 are "MMP 1 - Lösungsvorschlag", the correction
# schemes and the grade scale (the exam is pages 1-5). Applied per problem and to whole-exam requests.
EXCLUDED_PAGES = {"MathematischeMethodenderPhysikI/ui0tqriu": frozenset(range(6, 24))}
POLICY["excluded_pages"] = {k: sorted(v) for k, v in EXCLUDED_PAGES.items()}
# Providers that drop a stream at a fixed cut-off (no finish reason). A drop after 80 % of it is that
# cut-off, a time limit. Gemma 4 31B on benchmark v2 code-on (2026-12-08): 239 of 240 such failures at 300-345 s.
STREAM_CUTOFF_SECONDS = {"CSCS-Inference/": 300}
POLICY["stream_cutoff_seconds"] = STREAM_CUTOFF_SECONDS


def model_pages(exam_id: str, pages: list[Path]) -> list[Path]:
    """The exam's page images (exam_pNN.png, in order) without EXCLUDED_PAGES, for whole-exam requests."""
    excluded = EXCLUDED_PAGES.get(exam_id, frozenset())
    return [p for n, p in enumerate(pages, 1) if n not in excluded]


def front_pages(page_map: dict) -> list[int]:
    """Pages 1 .. (first problem's first page - 1): cover, instructions, formula sheets.

    The page map gives each problem page 1 (cover) + its heading page through the next heading's page
    + its figure pages, so the first problem starts at the smallest page other than 1 in any problem.
    Figure pages count: in 13 exams problem 1's own pages are all figure pages. On dataset v1 (86
    exams) this shows every page with content to at least one request (PhysikII/af8o4a86 p3, a formula
    sheet, was shown to none before). At least page 1 is returned."""
    starts = [min(set(p["pages"]) - {1}) for p in page_map["problems"] if set(p["pages"]) - {1}]
    return list(range(1, max(2, min(starts, default=2))))


def prompt_template(mode: str = "pages") -> str:
    """Fixed text of a mode's prompt (fingerprinted by run_benchmark)."""
    return INTRO[mode] + ("\n\n{problem_text}" if mode != "pages" else "") + "\n\n" + INSTRUCTIONS


def map_path(folder: Path) -> Path:
    return folder / "problem_pages.json"


def load_map(folder: Path, references: list[dict], mode: str = "pages") -> dict:
    """The page map, checked against the reference's IDs and types; only those two fields are compared."""
    data = json.loads(map_path(folder).read_text(encoding="utf-8"))
    parts = [(p["question_id"], p["type"]) for problem in data["problems"] for p in problem["parts"]]
    if parts != [(r["question_id"], r["type"]) for r in references]:
        raise ValueError("Page map parts differ from the prepared reference")
    count = len(exam_pages(folder))
    if data["page_count"] != count or any(not problem["pages"] or not all(1 <= n <= count for n in problem["pages"])
                                          for problem in data["problems"]):
        raise ValueError("Page map does not fit the rendered exam pages")
    if mode != "pages" and any("question" not in p for problem in data["problems"] for p in problem["parts"]):
        raise ValueError("Page map has no problem text; rerun prepare_from_dataset.py")
    if mode != "pages" and any("figure_descriptions" not in problem for problem in data["problems"]):
        raise ValueError("Page map has no figure descriptions (map before m3); rerun prepare_from_dataset.py")
    return data


def problem_text(problem: dict) -> str:
    """The problem as a student reads it, from the dataset transcription."""
    points = sum(p["max_points"] for p in problem["parts"])
    lines = [f"Problem {problem['problem_id']}" + (f": {problem['title']}" if problem.get("title") else "")
             + f" ({points:g} points)", ""]
    if problem.get("context", "").strip():
        lines += [problem["context"].strip(), ""]
    if problem.get("figure_descriptions"):
        lines += ["Figures of this problem (described in words):"] + problem["figure_descriptions"] + [""]
    for part in problem["parts"]:
        lines.append(f"Part [{part['question_id']}] ({part['max_points']:g} points):")
        lines.append(part["question"].strip())
        lines += [f"  ({key}) {text}" for key, text in (part.get("options") or {}).items()]
        lines.append("")
    return "\n".join(lines).strip()


def problem_prompt(problem: dict, mode: str = "pages", code_rounds: int = 0,
                   exec_timeout: float = sandbox.DEFAULT_TIMEOUT) -> str:
    title = f" ({problem['title']})" if problem.get("title") else ""
    parts = "\n".join(f'- "{p["question_id"]}": {p["type"]}, {p["max_points"]:g} points' for p in problem["parts"])
    text = prompt_template(mode).replace("{problem}", problem["problem_id"] + title).replace("{parts}", parts)
    text = text.replace("{problem_text}", problem_text(problem)) if mode != "pages" else text
    return text + code_note(code_rounds, exec_timeout) if code_rounds else text


def code_note(code_rounds: int, exec_timeout: float = sandbox.DEFAULT_TIMEOUT) -> str:
    return CODE_NOTE.replace("{rounds}", str(code_rounds)).replace("{timeout:g}", f"{exec_timeout:g}")


ENTRY_FIELDS = {"question_id", "type", "answer"}


def problem_validator(problem: dict):
    expected = sorted((p["question_id"], p["type"]) for p in problem["parts"])
    def validate(value, *, exam_id: str = "") -> None:
        # Entries keyed by question ID instead of an "answers" array (Apertus 1.5 70B, text runs
        # 2026-11-08) become the array when every value is a complete entry. Extra fields in an entry
        # (GLM 5.3 Flash copied the listed "points") are dropped. The answers themselves are not
        # changed; run_pngs saves the value after this call, so the saved answers are normalised.
        if isinstance(value, dict) and "answers" not in value and value and all(
                isinstance(v, dict) and ENTRY_FIELDS <= set(v) for v in value.values()):
            entries = list(value.values())
            value.clear()
            value["answers"] = entries
        for entry in value.get("answers", []) if isinstance(value, dict) else []:
            if isinstance(entry, dict):
                for key in set(entry) - ENTRY_FIELDS:
                    del entry[key]
        validate_answers(value, exam_id=exam_id)
        if sorted((a["question_id"], a["type"]) for a in value["answers"]) != expected:
            raise ValueError("Answers must cover exactly the listed question IDs with the listed types")
    return validate


def attempt_seconds(attempt: Path, key: str = "elapsed_seconds") -> float | None:
    """The last request's seconds (elapsed_seconds) or the whole conversation's (conversation_seconds)."""
    try:
        return json.loads((attempt / "provenance.json").read_text(encoding="utf-8")).get(key)
    except (OSError, ValueError):
        return None


def code_runs(attempt: Path) -> int | None:
    try:
        return json.loads((attempt / "provenance.json").read_text(encoding="utf-8")).get("code_run_count")
    except (OSError, ValueError):
        return None


def thinking_off_fill(model: str, settings: Settings) -> Settings | None:
    """Thinking off, for a model without an effort control that runs with thinking on: used once all its
    attempts have failed (as baseline fill_unanswered.py --thinking-off, but within the run)."""
    if MODEL_KINDS[model] in LOW_EFFORT_KINDS or settings.thinking != "on":
        return None
    return replace(settings, thinking="off")


def fallback_settings(model: str, settings: Settings) -> Settings | None:
    """The settings a problem may fall back to (recorded in the batch fingerprint)."""
    return lower_effort(model, settings) or thinking_off_fill(model, settings)


def stream_cutoff(model: str) -> float | None:
    return next((v for k, v in STREAM_CUTOFF_SECONDS.items() if model.startswith(k)), None)


def time_limited(exc: Exception, elapsed: float | None, settings: Settings, model: str = "") -> bool:
    """The endpoint cut-off, our time budget, or output cut at max_tokens; not invalid content."""
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, ValueError) and str(exc).startswith("Incomplete response") and "finish_reason=None" not in str(exc):
        return True  # output cut at max_tokens
    # The endpoint's ~900 s cut-off arrives as a dropped connection, a read timeout or a stream
    # closed without a finish reason; a quick one (a request queued or dropped under load) is transport.
    dropped = type(exc).__name__ in {"APIConnectionError", "APITimeoutError"} or (
        isinstance(exc, ValueError) and "finish_reason=None" in str(exc))
    cutoff = stream_cutoff(model)
    threshold = min(settings.max_seconds / 2, 0.8 * cutoff) if cutoff else settings.max_seconds / 2
    return dropped and (elapsed or 0) >= threshold


def completed_attempt(base: Path, validate) -> Path | None:
    for path in sorted(base.glob("*/answers.json")):
        try:
            if json.loads(path.with_name("provenance.json").read_text(encoding="utf-8"))["status"] == "completed":
                validate(json.loads(path.read_text(encoding="utf-8")))
                return path
        except (OSError, KeyError, ValueError, ValidationError):
            continue
    return None


def answer_problem(folder: Path, problem: dict, base: Path, *, model: str, settings: Settings,
                   mode: str = "pages", effort_fallback: bool = True, code_rounds: int = 0,
                   exec_timeout: float = sandbox.DEFAULT_TIMEOUT, backend: str = "auto") -> dict:
    """One problem's answers, or a failure record, with its timing and the effort that answered it."""
    validate = problem_validator(problem)
    previous = completed_attempt(base, validate)
    if previous:
        record = json.loads((base / "problem.json").read_text(encoding="utf-8")) if (base / "problem.json").exists() else {}
        return {**record, "status": "completed", "reused": True,
                "answers": json.loads(previous.read_text(encoding="utf-8"))["answers"]}
    pages = exam_pages(folder)
    shown = {"pages": problem["pages"], "text": []}[mode]
    chosen = [pages[n - 1] for n in shown]
    labels = [f"Exam page {n}/{len(pages)}" for n in shown]
    prompt, waits, failures, attempts = problem_prompt(problem, mode, code_rounds, exec_timeout), list(TRANSIENT_WAITS), 0, []
    fallback = lower_effort(model, settings) if effort_fallback else None
    fill = thinking_off_fill(model, settings) if effort_fallback else None
    current, fell_back, started = settings, None, time.monotonic()
    def outcome(status: str, **extra) -> dict:
        record = {"status": status, "effort": current.record(model)["effective_reasoning"],
                  "fallback": fell_back, "attempt_count": len(attempts), "attempts": attempts,
                  "total_seconds": round(time.monotonic() - started, 2), **extra}
        base.mkdir(parents=True, exist_ok=True)
        write_json(base / "problem.json", record)
        return record
    while True:
        attempt = base / f"{common.run_id()}_{len(attempts) + 1}"  # numbered: the Windows clock is coarse
        attempts.append(str(attempt))
        try:
            result = converse(folder, chosen, attempt, model=model, settings=current, validator=validate,
                              prompt=prompt + (RETRY_NOTE if failures else ""), page_labels=labels,
                              require_pages=mode == "pages", answer_schema=ANSWER_SCHEMA,
                              code_rounds=code_rounds, exec_timeout=exec_timeout, backend=backend)
            return {**outcome("completed", answer_seconds=attempt_seconds(attempt, "conversation_seconds"),
                              code_runs=code_runs(attempt)),
                    "answers": json.loads(result.read_text(encoding="utf-8"))["answers"]}
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if status is not None and (status == 429 or status >= 500) and waits:
                wait = round(waits.pop(0) * random.uniform(0.75, 1.25))
                print(f"  Problem {problem['problem_id']}: HTTP {status}; retrying in {wait} s", flush=True)
                time.sleep(wait)
                continue
            if fallback and time_limited(exc, attempt_seconds(attempt), current, model):
                if fell_back:
                    print(f"  Problem {problem['problem_id']}: {type(exc).__name__} at low effort; left unanswered", flush=True)
                    return outcome("failed", error_type=type(exc).__name__)
                fell_back = {"from_effort": current.record(model)["effective_reasoning"],
                             "error_type": type(exc).__name__, "attempt": str(attempt)}
                current = fallback
                print(f"  Problem {problem['problem_id']}: {type(exc).__name__}; retrying at reasoning effort low", flush=True)
                continue
            # A connection that fails or drops quickly never reached the model (endpoint outage,
            # 2026-11-08 13:00: every run lost problems in seconds): wait like a rate limit instead
            # of using up attempts.
            if (type(exc).__name__ in {"APIConnectionError", "APITimeoutError", "APIError"}
                    and (attempt_seconds(attempt) or 0) < current.max_seconds / 2 and waits):
                wait = round(waits.pop(0) * random.uniform(0.75, 1.25))
                print(f"  Problem {problem['problem_id']}: {type(exc).__name__}; retrying in {wait} s", flush=True)
                time.sleep(wait)
                continue
            failures += 1
            if failures >= MAX_ATTEMPTS or not (isinstance(exc, (ValueError, ValidationError)) or retryable_api_error(exc)):
                if fill and not fell_back:
                    fell_back = {"from_effort": current.record(model)["effective_reasoning"],
                                 "error_type": type(exc).__name__, "attempt": str(attempt), "to": "thinking off",
                                 "reason": "unanswered with thinking on; thinking-off fill within the run (v5)"}
                    current, failures = fill, 0
                    print(f"  Problem {problem['problem_id']}: {type(exc).__name__}; unanswered with thinking on, "
                          f"retrying with thinking off", flush=True)
                    continue
                print(f"  Problem {problem['problem_id']}: failed ({type(exc).__name__}); left unanswered", flush=True)
                return outcome("failed", error_type=type(exc).__name__)
            print(f"  Problem {problem['problem_id']}: {type(exc).__name__}; attempt {failures + 1}/{MAX_ATTEMPTS}", flush=True)


def code_exec_record(code_rounds: int, exec_timeout: float, backend: str = "auto") -> dict:
    """What identifies the code-execution condition (also part of the batch fingerprint)."""
    if not code_rounds:
        return {"enabled": False}
    return {"enabled": True, "rounds": code_rounds, "exec_timeout": exec_timeout,
            "backend": sandbox.choose_backend(backend), "helpers_sha256": sandbox.helpers_sha256(),
            "code_note_sha256": common.object_hash(CODE_NOTE),
            # v2 (2026-12-07): no-numpy line in CODE_NOTE; control characters in strings tolerated (converse.parse_answers)
            # v3 (2026-12-07): rate limits / 5xx on later turns are waited out within the conversation (converse.TURN_WAITS)
            # v4 (2026-12-07): an unusable final reply gets one JSON repair turn with the JSON response format (converse.REPAIR_TURN)
            # v5 (2026-12-09): CSCS ~300 s stream drops count as time limits; no effort control + thinking on ->
            #                  a thinking-off fill after the last failed attempt
            "harness_version": 5, "unanswered_fill": "thinking_off_without_effort_control", "json_control_characters": "tolerated", "turn_retries": "rate_limit_and_5xx",
            "repair_turn": "json_response_format"}


def timing_summary(records: list[dict]) -> dict:
    """Answer times of the answered problems and fallback/failure counts of one exam or batch."""
    times = sorted(r["answer_seconds"] for r in records if r.get("status") == "completed" and r.get("answer_seconds") is not None)
    return {"problems": len(records), "answered": sum(r.get("status") == "completed" for r in records),
            "unanswered": sum(r.get("status") != "completed" for r in records),
            "fallback": sum(bool(r.get("fallback")) for r in records),
            "fallback_answered": sum(bool(r.get("fallback")) and r.get("status") == "completed" for r in records),
            "answer_seconds_median": statistics.median(times) if times else None,
            "answer_seconds_p90": times[min(len(times) - 1, int(0.9 * len(times)))] if times else None,
            "answer_seconds_max": times[-1] if times else None,
            "answer_seconds_total": round(sum(times), 2),
            "total_seconds_sum": round(sum(r.get("total_seconds") or 0 for r in records), 2),
            "problems_with_code": sum(bool(r.get("code_runs")) for r in records),
            "code_runs_total": sum(r.get("code_runs") or 0 for r in records)}


def exam_problems(folder: Path, references: list[dict], mode: str = "pages") -> tuple[dict, list[str]]:
    """The exam's page map with the pages each problem request shows, and the problems' folder names."""
    if mode not in INPUT_MODES:
        raise ValueError(f"Unknown input mode: {mode}")
    page_map = load_map(folder, references, mode)
    if mode == "pages":  # every request also shows the front matter and any appendix (POLICY["pages_input"])
        front = set(front_pages(page_map)) | set(APPENDIX_PAGES.get(page_map["exam_id"], []))
        page_map = {**page_map, "problems": [{**p, "pages": sorted(front | set(p["pages"]))}
                                             for p in page_map["problems"]]}
    excluded = EXCLUDED_PAGES.get(page_map["exam_id"], frozenset())  # solution pages: never shown (any mode)
    page_map = {**page_map, "problems": [{**p, "pages": [n for n in p["pages"] if n not in excluded],
                                          "figure_pages": [n for n in p.get("figure_pages", []) if n not in excluded]}
                                         for p in page_map["problems"]]}
    names = [re.sub(r"[^\w.-]+", "_", p["problem_id"]) for p in page_map["problems"]]
    if len(set(names)) != len(names):
        raise ValueError("Problem IDs collide as folder names")
    return page_map, names


def answer_exam(folder: Path, references: list[dict], run_dir: Path, *, model: str, settings: Settings,
                workers: int = 4, mode: str = "pages", effort_fallback: bool = True, code_rounds: int = 0,
                exec_timeout: float = sandbox.DEFAULT_TIMEOUT, backend: str = "auto", retry_failed: bool = True) -> Path:
    """Answer every problem (`workers` at a time) and merge into run_dir/answers.json.

    retry_failed=False keeps a problem that already failed (problem.json) as failed instead of asking it
    again: retry tools use it to merge and regrade an exam without retrying its other failures."""
    page_map, names = exam_problems(folder, references, mode)
    settings.request_options(model)
    run_dir.mkdir(parents=True, exist_ok=True)
    started, clock = datetime.now(timezone.utc).isoformat(), time.monotonic()
    def one(item):
        problem, name = item
        shown = {"pages": problem["pages"], "text": []}[mode]
        base = run_dir / "problems" / name
        if not retry_failed and (base / "problem.json").exists() and not completed_attempt(base, problem_validator(problem)):
            record = json.loads((base / "problem.json").read_text(encoding="utf-8"))
            if record.get("status") == "failed":
                return record
        print(f"  Problem {problem['problem_id']}: {len(problem['parts'])} parts, pages {shown}", flush=True)
        return answer_problem(folder, problem, run_dir / "problems" / name, model=model, settings=settings,
                              mode=mode, effort_fallback=effort_fallback, code_rounds=code_rounds,
                              exec_timeout=exec_timeout, backend=backend)
    with ThreadPoolExecutor(max(1, min(workers, len(names)))) as pool:
        results = list(pool.map(one, zip(page_map["problems"], names)))
    answers = [a for r in results if r["status"] == "completed" for a in r["answers"]]
    failed = [p for p, r in zip(page_map["problems"], results) if r["status"] != "completed"]
    records = [{"problem_id": p["problem_id"], "pages": p["pages"],
                "question_ids": [part["question_id"] for part in p["parts"]],
                **{k: v for k, v in r.items() if k != "answers"}} for p, r in zip(page_map["problems"], results)]
    provenance = {"run_id": run_dir.name, "mode": "per_problem", "input": mode, "requested_model": model,
                  "settings": settings.record(model), "effort_fallback": effort_fallback, "policy": POLICY,
                  "code_exec": code_exec_record(code_rounds, exec_timeout, backend),
                  "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
                  "wall_seconds": round(time.monotonic() - clock, 2),
                  "page_map_sha256": common.digest(map_path(folder)), "problems": records,
                  "timing": timing_summary(records),
                  "failed_problems": [p["problem_id"] for p in failed],
                  "unanswered_question_ids": [part["question_id"] for p in failed for part in p["parts"]],
                  "fallback_problems": [r["problem_id"] for r in records if r.get("fallback")],
                  "fallback_question_ids": [q for r in records if r.get("fallback") and r["status"] == "completed"
                                            for q in r["question_ids"]],
                  "answer_count": len(answers)}
    if not answers:
        write_json(run_dir / "provenance.json", {**provenance, "status": "failed"})
        raise ValueError("No problem was answered")
    value = {"answers": answers}
    validate_answers(value)
    write_json(run_dir / "answers.json", value)
    write_json(run_dir / "provenance.json", {**provenance, "status": "completed"})
    timing = provenance["timing"]
    print(f"Saved {len(answers)} answers from {timing['answered']}/{timing['problems']} problems "
          f"({timing['fallback']} at fallback effort; median {timing['answer_seconds_median'] or 0:.0f} s per problem): "
          f"{run_dir / 'answers.json'}", flush=True)
    return run_dir / "answers.json"
