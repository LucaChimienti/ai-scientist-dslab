"""The meta-harness loop (decisions 2026-11-28): Kimi K3.1 Pro proposes harness files from the workspace's
history; each candidate is evaluated on the search exams for the target models and added to the history.

Usage:
  # seeds as candidates 000-004, evaluated (Phase 1)
  python src/meta_harness/loop.py --workspace data/meta_harness/search_v1 --init
  # proposer iterations (Phase 3); stops after --iterations or at --deadline (UTC)
  python src/meta_harness/loop.py --workspace data/meta_harness/search_v1 --iterations 20 --deadline 2026-12-08T17:00

Workspace (git-ignored, everything the proposer may read):
  README.md                     the task, interface, budget, objective and rules (TASK below)
  index.json                    one row per candidate: scores per model, objective, cost, failures
  problems.json                 per model and search problem: points of every candidate (mean of the judges)
  notes.md                      the proposer's own notes across iterations
  candidates/<NNN_name>/        harness.py, rationale.md, scores/<model slug>.json, eval/<model slug>/<course>/
                                <exam>/problems/<id>/ (calls, tools, result, feedback.json), smoke/
  proposer/iter_NN/             the proposer's conversation (messages.json) and tool log
Only search-set exams are ever run here; selection and test exams never enter the workspace.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fnmatch
import json
from pathlib import Path
import random
import re
import shutil
import statistics
import sys
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swissai import ROOT
from baseline_multimodal_harness import batch_common as common
from baseline_multimodal_harness.batch_common import save_json
from baseline_multimodal_harness.models import KIMI
from baseline_multimodal_harness.output_paths import model_slug
from meta_harness import interface, runner, static_check

TARGETS = ("CSCS-Inference/swiss-ai/Apertus-v1.5-70B", "RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506")
SEARCH_LIST = ROOT / "data" / "prepared_solutions" / "meta_search_v1.txt"
SEEDS = ("baseline", "majority_vote", "self_check", "plan_solve", "sympy_tool")
SMOKE_MODEL = TARGETS[1]  # Mistral: fast
MAX_STEPS = 40            # proposer tool calls per iteration
MAX_CANDIDATES = 2        # new candidates per iteration
READ_LIMIT = 20_000       # characters per read_file result
CONTEXT_CHARS = 500_000   # older tool results are blanked beyond this conversation size (~125k tokens)
PROPOSER = {"temperature": 1.0, "max_tokens": 65536, "timeout": 900}
TRANSIENT_WAITS = (30, 60, 120, 240, 300, 300, 300, 300)

TASK = """# Task: improve a harness for weak models on physics exam problems

You design the *harness*: the Python code that turns one exam problem into answers using a weak language
model. Target models: Apertus 1.5 70B and Mistral Small 3.2 24B (open-weight, weak at physics: about 25 %
and 50 % of the points with the baseline). Problems come from written ETH physics exams (BSc, mostly in
German): mechanics, electrodynamics, mathematical methods, Physik I/II. Each problem has parts
(free response or multiple choice) with points.

## Objective
Mean exam score (percentage of points, mean of two LLM judges that grade every part against the official
solution and a rubric) on the 10 search exams, averaged over the two target models. Higher is better; for
equal scores the cheaper harness (fewer calls/tokens) wins. A different, hidden set of exams decides at the
end, so only *general* improvements count: anything tuned to particular problems will not carry over.

## Interface
A harness is one Python file with a top-level function `solve(problem, model, tools)` returning
`{"answers": [{"question_id": ..., "type": ..., "answer": ...}, ...]}` with exactly the problem's parts
(the IDs and types given in `problem["parts"]`). Multiple-choice answers are the lowercase option label(s)
only ("b" or "a,c"); free-response answers contain the derivation and final result (LaTeX allowed).

- `problem`: dict with `problem_id`, `title`, `context`, `figure_descriptions` (figures are only described
  in words, some figures have no description), `parts` (each: `question_id`, `type` "free_response" or
  "multiple_choice", `max_points`, `question`, `options` {label: text}).
- `model.chat(messages, temperature=None, max_tokens=None, json=False) -> str`: one request to the target
  model. `messages` is a string or a list of {"role": "system"|"user"|"assistant", "content": str}.
  temperature 0..1 (default 0); `json=True` asks for a JSON object reply. Returns the reply text.
  Raises an exception when the call fails or the reply is cut off, and BudgetExceeded when the budget is
  used up. `model.calls_left`, `model.tokens_left`, `model.seconds_left` show what remains. The model is
  thread-safe: you may run calls in parallel with concurrent.futures.
- `tools.python(code, timeout=30) -> {"ok", "stdout", "stderr", "timed_out", "seconds"}` runs Python
  (sympy, numpy, scipy available) in an isolated process with no file or network access.
- `tools.parse_json(text)`: JSON from a reply (fences removed, LaTeX backslash escapes repaired), else ValueError.
- `tools.validate(answers)`: None if the answers would be accepted, else the reason.
- `tools.default_prompt()`: the baseline prompt for this problem; `tools.problem_text()`: the problem as
  text; `tools.answer_format()`: the required JSON format with this problem's IDs.

Budget per problem: 8 model calls, 200000 tokens (prompt + output, all calls), 900 s of model time,
20 python runs. If solve() raises, returns invalid answers, or runs out of budget, the problem scores 0
— so always keep a valid fallback answer. Rate limits are handled for you.

## Rules (enforced by a static check before anything runs)
- Imports only from: json, re, math, fractions, decimal, collections, itertools, functools, statistics,
  typing, dataclasses, string, textwrap, random, concurrent (futures).
- No file, OS or network access; no open/exec/eval/compile/__import__/getattr/setattr/globals/vars;
  no attributes or names starting with an underscore.
- No exam-specific content: no text copied from problems, solutions, judge explanations or rubrics, and no
  code that recognises particular problems (titles, IDs, phrases) to treat them specially. Use what you learn
  from the traces as *general* strategy (prompting, decomposition, checking, sampling, tools, formatting).
- At most 60000 characters per file.

## Workspace (read with the tools)
- `index.json`: every candidate so far with its scores per model (`score_percent`, `per_judge_percent`,
  `mc_exact_percent`), `objective`, cost per problem and failure counts.
- `problems.json`: for each model and search problem, the points of every candidate (and the maximum).
- `candidates/<id>/harness.py` and `rationale.md`; `candidates/<id>/scores/<model>.json` per exam and problem.
- `candidates/<id>/eval/<model>/<course>/<exam>/problems/<problem>/`: `calls/NN.json` (every message sent
  and the reply), `tools/NN.json` (python runs), `result.json` (status, cost, error type),
  `feedback.json` (each part: the answer, and each judge's points and explanation).
- `notes.md`: your notes from earlier iterations. Keep them short and useful.

## Each iteration
Study the history (what helped, where each model loses points, typical failure modes in the traces and the
judges' explanations), then write up to 2 new candidates with `write_candidate` (a full file and a short
rationale naming the parent candidate and the hypothesis tested), check each with `smoke_test` and fix it
if it fails, add what you learned to notes.md with `append_notes`, and call `finish`. The candidates are then
evaluated on all search exams for both models and appear in the index for the next iteration.
"""

TOOL_SPECS = [
    {"type": "function", "function": {"name": "list_dir", "description": "List a workspace folder (names, sizes).",
     "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Relative to the workspace; '' for its root"}},
                    "required": ["path"]}}},
    {"type": "function", "function": {"name": "read_file", "description": f"Read a workspace text file (at most {READ_LIMIT} characters per call).",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer", "description": "Start character, default 0"}},
                    "required": ["path"]}}},
    {"type": "function", "function": {"name": "grep", "description": "Search workspace files for a regular expression; returns path:line matches.",
     "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string", "description": "Folder or file, default the whole workspace"},
                                                     "glob": {"type": "string", "description": "File name filter, e.g. feedback.json"},
                                                     "max_results": {"type": "integer"}}, "required": ["pattern"]}}},
    {"type": "function", "function": {"name": "write_candidate", "description": "Save a new harness candidate (static check runs at once).",
     "parameters": {"type": "object", "properties": {"name": {"type": "string", "description": "short snake_case name"},
                                                     "code": {"type": "string", "description": "the complete harness.py"},
                                                     "rationale": {"type": "string", "description": "parent candidate and the hypothesis tested"}},
                    "required": ["name", "code", "rationale"]}}},
    {"type": "function", "function": {"name": "smoke_test", "description": "Run a saved candidate on 2 search problems with Mistral (not graded): validity, errors, cost.",
     "parameters": {"type": "object", "properties": {"candidate": {"type": "string"}}, "required": ["candidate"]}}},
    {"type": "function", "function": {"name": "append_notes", "description": "Append text to notes.md.",
     "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}},
    {"type": "function", "function": {"name": "finish", "description": "End this iteration (after writing and smoke-testing your candidates).",
     "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}}},
]


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


class Workspace:
    def __init__(self, path: Path, exams: list[str], *, root: Path = ROOT, backend=None, grade_fn=None,
                 use_index: bool = True):
        self.path = Path(path).resolve()
        self.candidates = self.path / "candidates"
        self.exams, self.root, self.backend = list(exams), root, backend  # backend/grade_fn: tests only
        self.use_index = use_index  # the exam-text check (off only in tests with fake exams)
        self.run_options = {"root": root, "use_index": use_index, **({"backend": backend} if backend else {}),
                            **({"grade_fn": grade_fn} if grade_fn else {})}

    def inside(self, relative: str) -> Path:
        target = (self.path / (relative or "")).resolve()
        if target != self.path and not target.is_relative_to(self.path):
            raise ValueError("path outside the workspace")
        return target

    def candidate_ids(self) -> list[str]:
        return sorted(p.name for p in self.candidates.iterdir() if p.is_dir()) if self.candidates.exists() else []

    def new_candidate(self, name: str, code: str, rationale: str, origin: str) -> Path:
        name = re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_")
        name = re.sub(r"^\d+_", "", name)[:40] or "candidate"  # the proposer sometimes adds its own number
        number = len(self.candidate_ids())
        folder = self.candidates / f"{number:03d}_{name}"
        folder.mkdir(parents=True)
        # newline="\n": no CRLF translation on Windows, so the copy hashes like its source
        (folder / "harness.py").write_text(code, encoding="utf-8", newline="\n")
        (folder / "rationale.md").write_text(rationale.strip() + "\n", encoding="utf-8", newline="\n")
        save_json(folder / "candidate.json", {"id": folder.name, "origin": origin, "created_utc": utc(),
                                              "harness_sha256": runner.sha256(folder / "harness.py"), "status": "new"})
        return folder

    def evaluated(self, folder: Path) -> bool:
        return all((folder / "scores" / f"{model_slug(m)}.json").exists() for m in TARGETS)


def evaluate(ws: Workspace, folder: Path, **options) -> dict:
    """Both target models in parallel on the search exams; scores copied to candidates/<id>/scores/."""
    meta = json.loads((folder / "candidate.json").read_text(encoding="utf-8"))
    problems = static_check.check_file(folder / "harness.py", use_index=ws.use_index)
    if problems:
        meta.update(status="rejected", static_check=problems)
        save_json(folder / "candidate.json", meta)
        return meta

    def one(model):
        summary = runner.run(folder / "harness.py", model, ws.exams, folder / "eval", **ws.run_options, **options)
        scores = json.loads((folder / "eval" / model_slug(model) / "scores.json").read_text(encoding="utf-8"))
        save_json(folder / "scores" / f"{model_slug(model)}.json", scores)
        return model, summary
    meta["status"] = "evaluating"
    save_json(folder / "candidate.json", meta)
    with ThreadPoolExecutor(len(TARGETS)) as pool:
        results = dict(pool.map(one, TARGETS))
    complete = all(s["complete"] for s in results.values())
    meta.update(status="evaluated" if complete else "incomplete", evaluated_utc=utc())
    save_json(folder / "candidate.json", meta)
    refresh_index(ws)
    return meta


def refresh_index(ws: Workspace) -> list[dict]:
    rows, per_problem = [], {model_slug(m): {} for m in TARGETS}
    for cid in ws.candidate_ids():
        folder = ws.candidates / cid
        meta = json.loads((folder / "candidate.json").read_text(encoding="utf-8"))
        row = {"id": cid, "status": meta["status"],
               "rationale": (folder / "rationale.md").read_text(encoding="utf-8").strip().splitlines()[0][:300]
               if (folder / "rationale.md").exists() else ""}
        if meta.get("static_check"):
            row["static_check"] = meta["static_check"]
        scores = {}
        for model in TARGETS:
            path = folder / "scores" / f"{model_slug(model)}.json"
            if not path.exists():
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            s = data["summary"]
            scores[model_slug(model)] = {k: s[k] for k in ("score_percent", "per_judge_percent", "mc_exact_percent",
                                                           "complete", "failed_problems", "unanswered_parts",
                                                           "calls_per_problem", "tokens_per_problem",
                                                           "model_seconds_per_problem", "failures_by_type")}
            for exam in data["exams"]:
                for pid, record in exam["problems"].items():
                    key = f"{exam['exam_id']}#{pid}"
                    slot = per_problem[model_slug(model)].setdefault(key, {})
                    awarded = record.get("awarded_points")
                    slot[cid] = round(statistics.mean(awarded.values()), 2) if awarded else 0.0
        row["scores"] = scores
        if len(scores) == len(TARGETS) and all(v["complete"] for v in scores.values()):
            row["objective"] = round(statistics.mean(v["score_percent"] for v in scores.values()), 2)
            row["calls_per_problem"] = round(statistics.mean(v["calls_per_problem"] for v in scores.values()), 2)
        rows.append(row)
    save_json(ws.path / "index.json", rows)
    maxima = {}
    for exam in ws.exams:
        _, problems = runner.load_exam(exam, ws.root)
        for p in problems:
            maxima[f"{exam}#{p['problem_id']}"] = sum(part["max_points"] for part in p["parts"])
    save_json(ws.path / "problems.json", {m: {k: {"max_points": maxima.get(k), **v} for k, v in sorted(d.items())}
                                          for m, d in per_problem.items()})
    return rows


def smoke_problems(ws: Workspace) -> list[tuple[str, dict]]:
    """Two fixed search problems: the first problem of the two exams with the fewest parts."""
    loaded = [(e, runner.load_exam(e, ws.root)[1]) for e in ws.exams]
    loaded.sort(key=lambda item: (sum(len(p["parts"]) for p in item[1]), item[0]))
    return [(e, problems[0]) for e, problems in loaded[:2]]


def smoke_test(ws: Workspace, folder: Path) -> dict:
    harness = runner.load_harness(folder / "harness.py", use_index=ws.use_index)
    out = []
    for exam, problem in smoke_problems(ws):
        base = folder / "smoke" / common.run_id() / runner.folder_name(problem["problem_id"])
        record = runner.solve_problem(harness, problem, base, model_id=SMOKE_MODEL, settings=runner.Settings(),
                                      backend=ws.backend)
        error = base / "error.json"
        out.append({"exam": exam, "problem": problem["problem_id"], "status": record["status"],
                    "error_type": record.get("error_type"), "calls": record["calls"], "tokens": record["tokens"],
                    "python_runs": record["python_runs"], "seconds": record["wall_seconds"],
                    "error": json.loads(error.read_text(encoding="utf-8"))["message"][:1500] if error.exists() else None,
                    "trace": str(base.relative_to(folder.parent.parent))})
    return {"problems": out, "valid": all(p["status"] == "completed" for p in out)}


class Proposer:
    """One Kimi conversation per iteration with the workspace tools."""

    def __init__(self, ws: Workspace, iteration: int, *, chat=None):
        self.ws, self.iteration = ws, iteration
        self.log = ws.path / "proposer" / f"iter_{iteration:02d}"
        self.written: list[Path] = []
        self.finished = None
        self.chat = chat or kimi_chat

    def call(self, name: str, args: dict) -> str:
        try:
            if name == "list_dir":
                target = self.ws.inside(args.get("path", ""))
                return "\n".join(f"{p.name}{'/' if p.is_dir() else ''}\t{p.stat().st_size if p.is_file() else ''}"
                                 for p in sorted(target.iterdir())) or "(empty)"
            if name == "read_file":
                text = self.ws.inside(args["path"]).read_text(encoding="utf-8", errors="replace")
                start = max(0, int(args.get("offset") or 0))
                chunk = text[start:start + READ_LIMIT]
                rest = len(text) - start - len(chunk)
                return chunk + (f"\n[... {rest} more characters; read again with offset={start + len(chunk)}]" if rest > 0 else "")
            if name == "grep":
                pattern = re.compile(args["pattern"])
                base = self.ws.inside(args.get("path", ""))
                files = [base] if base.is_file() else sorted(base.rglob("*"))
                hits, limit = [], min(int(args.get("max_results") or 100), 300)
                for f in files:
                    if not f.is_file() or (args.get("glob") and not fnmatch.fnmatch(f.name, args["glob"])):
                        continue
                    if f.suffix not in {".json", ".md", ".py", ".txt"}:
                        continue
                    for n, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                        if pattern.search(line):
                            hits.append(f"{f.relative_to(self.ws.path)}:{n}: {line.strip()[:300]}")
                            if len(hits) >= limit:
                                return "\n".join(hits) + "\n[result limit reached]"
                return "\n".join(hits) or "(no matches)"
            if name == "write_candidate":
                if len(self.written) >= MAX_CANDIDATES:
                    return f"Limit of {MAX_CANDIDATES} new candidates per iteration reached; call finish."
                problems = static_check.check_source(args["code"], static_check.exam_index() if self.ws.use_index else frozenset())
                if problems:
                    return "REJECTED by the static check (not saved):\n- " + "\n- ".join(problems)
                folder = self.ws.new_candidate(args["name"], args["code"], args["rationale"], f"proposer iter {self.iteration}")
                self.written.append(folder)
                return f"Saved as candidate {folder.name}. Run smoke_test on it."
            if name == "smoke_test":
                folder = self.ws.inside(f"candidates/{args['candidate']}")
                if folder not in self.written:
                    return "Only candidates written in this iteration can be smoke-tested."
                return json.dumps(smoke_test(self.ws, folder), indent=1)
            if name == "append_notes":
                with (self.ws.path / "notes.md").open("a", encoding="utf-8") as f:
                    f.write(f"\n## Iteration {self.iteration}\n{args['text'].strip()}\n")
                return "Appended."
            if name == "finish":
                self.finished = args.get("summary", "")
                return "Iteration finished."
            return f"Unknown tool {name}"
        except Exception as exc:  # noqa: BLE001 - reported to the proposer
            return f"Error: {type(exc).__name__}: {str(exc)[:500]}"

    def run(self) -> list[Path]:
        self.log.mkdir(parents=True, exist_ok=True)
        rows = json.loads((self.ws.path / "index.json").read_text(encoding="utf-8"))
        ranked = sorted((r for r in rows if "objective" in r), key=lambda r: -r["objective"])
        table = "\n".join(f"- {r['id']}: objective {r['objective']:.2f} | "
                          + " | ".join(f"{m.split('__')[-1]} {v['score_percent']:.2f}" for m, v in r["scores"].items())
                          + f" | calls/problem {r['calls_per_problem']}" for r in ranked)
        messages = [{"role": "system", "content": (self.ws.path / "README.md").read_text(encoding="utf-8")},
                    {"role": "user", "content": f"Iteration {self.iteration}. Candidates so far, best first:\n{table}\n\n"
                     f"Read notes.md first if it exists. Then study the workspace, write up to {MAX_CANDIDATES} new "
                     "candidates, smoke-test them, append your notes and call finish."}]
        steps = 0
        while self.finished is None and steps < MAX_STEPS:
            prune(messages)
            reply = self.chat(messages)
            messages.append(reply)
            calls = reply.get("tool_calls") or []
            if not calls:
                messages.append({"role": "user", "content": "Use the tools; call finish when your candidates are written and smoke-tested."})
                steps += 1
                continue
            for call in calls:
                steps += 1
                try:
                    args = json.loads(call["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    args, result = {}, "Error: arguments are not valid JSON"
                else:
                    result = self.call(call["function"]["name"], args)
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
                with (self.log / "tools.log").open("a", encoding="utf-8") as f:
                    f.write(f"{utc()} {call['function']['name']} {len(result)} chars\n")
            save_json(self.log / "messages.json", messages)
            if steps >= MAX_STEPS - 3 and self.finished is None:
                messages.append({"role": "user", "content": "Step limit almost reached: finish now."})
        save_json(self.log / "messages.json", messages)
        save_json(self.log / "result.json", {"steps": steps, "finished": self.finished is not None,
                                             "candidates": [p.name for p in self.written], "utc": utc()})
        return self.written


def prune(messages: list[dict], limit: int = CONTEXT_CHARS) -> None:
    """Blank the oldest tool results until the conversation fits (the files stay readable again)."""
    size = lambda: sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)
    for m in messages:
        if size() <= limit:
            return
        if m["role"] == "tool" and not m["content"].startswith("[removed"):
            m["content"] = "[removed to save context; read the file again if needed]"


def kimi_chat(messages: list[dict]) -> dict:
    """One Kimi request with tools: effort high, one retry at low on a time limit; waits on 429/5xx."""
    from swissai import client
    waits, effort = list(TRANSIENT_WAITS), "high"
    while True:
        try:
            with client().with_options(timeout=PROPOSER["timeout"], max_retries=0) as c:
                r = c.chat.completions.create(model=KIMI, messages=messages, tools=TOOL_SPECS,
                                              temperature=PROPOSER["temperature"], max_tokens=PROPOSER["max_tokens"],
                                              reasoning_effort=effort)
            message = r.choices[0].message.model_dump(exclude_none=True)
            if r.choices[0].finish_reason == "length" and effort == "high":
                effort = "low"
                continue
            return message
        except Exception as exc:  # noqa: BLE001
            status = getattr(exc, "status_code", None)
            if ((status is not None and (status == 429 or status >= 500)) or type(exc).__name__ == "APIConnectionError") and waits:
                time.sleep(round(waits.pop(0) * random.uniform(0.75, 1.25)))
                continue
            if type(exc).__name__ in {"APITimeoutError", "TimeoutError"} and effort == "high":
                effort = "low"
                continue
            raise


def init(ws: Workspace, **options) -> None:
    ws.path.mkdir(parents=True, exist_ok=True)
    (ws.path / "README.md").write_text(TASK, encoding="utf-8")
    (ws.path / "notes.md").touch()
    seeds = Path(__file__).with_name("seeds")
    # compare source text (universal newlines), so a rerun never adds a seed twice
    existing = {(ws.candidates / c / "harness.py").read_text(encoding="utf-8") for c in ws.candidate_ids()}
    for name in SEEDS:
        source = (seeds / f"{name}.py").read_text(encoding="utf-8")
        if source not in existing:
            ws.new_candidate(name, source, source.split('"""')[1].strip().replace("\n", " "), "seed")
    refresh_index(ws)
    for cid in ws.candidate_ids():
        folder = ws.candidates / cid
        if not ws.evaluated(folder) or json.loads((folder / "candidate.json").read_text(encoding="utf-8"))["status"] != "evaluated":
            print(f"{utc()} evaluating {cid}", flush=True)
            meta = evaluate(ws, folder, **options)
            print(f"{utc()} {cid}: {meta['status']}", flush=True)


SETTLE_WAIT = 1800       # seconds between retries of incomplete candidates (judge outage)
SETTLE_MAX = 8 * 3600    # per candidate over the whole run; then propose without it
WAITED_FILE = "settle_waited_seconds.txt"


def settle(ws: Workspace, deadline: datetime, *, sleep=time.sleep, **options) -> None:
    """Finish unevaluated candidates; while a judge outage leaves some incomplete, retry every SETTLE_WAIT
    (saved answers and grades are reused), so the proposer sees complete scores. The waiting time is kept per
    candidate on disk, so a candidate that never completes (e.g. a judge that keeps returning invalid grades)
    delays the run by at most SETTLE_MAX in total, not once per iteration; it is still retried once per iteration."""
    def unfinished(states):
        return [cid for cid in ws.candidate_ids()
                if json.loads((ws.candidates / cid / "candidate.json").read_text(encoding="utf-8"))["status"] in states]

    def waited(cid) -> int:
        f = ws.candidates / cid / WAITED_FILE
        return int(f.read_text(encoding="utf-8").strip() or 0) if f.exists() else 0

    for cid in unfinished({"new", "evaluating", "incomplete"}):
        evaluate(ws, ws.candidates / cid, **options)
    while (left := [c for c in unfinished({"incomplete"}) if waited(c) < SETTLE_MAX]) \
            and datetime.now(timezone.utc) < deadline:
        print(f"{utc()} waiting for judges: {len(left)} incomplete ({', '.join(left)}); retry in {SETTLE_WAIT} s",
              flush=True)
        sleep(SETTLE_WAIT)
        for cid in left:
            (ws.candidates / cid / WAITED_FILE).write_text(str(waited(cid) + SETTLE_WAIT), encoding="utf-8")
            print(f"{utc()} {cid}: {evaluate(ws, ws.candidates / cid, **options)['status']}", flush=True)


def loop(ws: Workspace, iterations: int, deadline: datetime, *, chat=None, sleep=time.sleep, **options) -> None:
    done = len(list((ws.path / "proposer").glob("iter_*/result.json"))) if (ws.path / "proposer").exists() else 0
    for iteration in range(done + 1, iterations + 1):
        if datetime.now(timezone.utc) >= deadline:
            print(f"{utc()} deadline reached", flush=True)
            break
        settle(ws, deadline, sleep=sleep, **options)  # finish candidates of an interrupted iteration first
        print(f"{utc()} iteration {iteration}: proposer", flush=True)
        written = Proposer(ws, iteration, chat=chat).run()
        for folder in written:
            print(f"{utc()} iteration {iteration}: evaluating {folder.name}", flush=True)
            meta = evaluate(ws, folder, **options)
            print(f"{utc()} {folder.name}: {meta['status']}", flush=True)
        best = max((r for r in refresh_index(ws) if "objective" in r), key=lambda r: r["objective"], default=None)
        if best:
            print(f"{utc()} best so far: {best['id']} objective {best['objective']:.2f}", flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--init", action="store_true", help="Add the seeds and evaluate every unevaluated candidate")
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--deadline", default="2026-12-08T17:00", help="UTC; no new iteration starts after it")
    p.add_argument("--exam-workers", type=int, default=2)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    ws = Workspace(args.workspace, common.read_manifest(SEARCH_LIST))
    options = {"exam_workers": args.exam_workers, "workers": args.workers}
    if args.init:
        init(ws, **options)
    else:
        deadline = datetime.fromisoformat(args.deadline).replace(tzinfo=timezone.utc)
        loop(ws, args.iterations, deadline, **options)
    return 0


if __name__ == "__main__":
    sys.exit(main())
