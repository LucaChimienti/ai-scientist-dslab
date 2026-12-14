"""Open-model proposer for the meta-harness loop: Kimi K3.1 Pro writes the candidates (no Claude).

  python -u src/meta_harness/proposer.py --iteration K [--models ID ID] [--model KIMI] [--max-turns 80]

The same job loop.sh gave `claude -p`, done by an open model through tool calls on the SwissAI endpoint
(the judges' Kimi deployment). PROPOSER.md is the system prompt. The model gets a fixed tool set and
nothing else:
  list_dir, read_file, grep         read only under src/meta_harness/ and data/meta_harness/ (never the
                                    reference solutions, the dataset or the archives)
  copy_candidate, write_file,       create and edit NEW candidates only (src/meta_harness/candidates/<id>/
  edit_file                         harness.py of a candidate without runs; never c000)
  run_lint                          lint.py on a candidate
  log_iteration                     frontier.py log + iterations/K/candidates.txt
  finish                            end the session
Output in data/meta_harness/iterations/K/: proposer_transcript.jsonl (every turn: the model's text, reasoning
size, tool calls and results) and the printed log. Exit status 0 when log_iteration was called.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import re
import shutil
import sys
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swissai import ROOT, client
from baseline_multimodal_harness.models import KIMI, Settings
from meta_harness import frontier, lint, mode, runner

HERE = Path(__file__).resolve().parent
CANDIDATES = mode.CANDIDATES                   # pages: candidates/; text: candidates_text/ (mode.py)
READ_ROOTS = (HERE, mode.BASE)                 # pages: data/meta_harness; text: data/meta_harness_text
# The other search's candidates (text vs pages) are never shown, so the two searches stay independent.
HIDDEN = (mode.OTHER_CANDIDATES,)
ID_PATTERN = re.compile(r"^c\d{3}_[a-z0-9_]{1,40}$")
MAX_RESULT_CHARS = 30000
SOFT_CONTEXT_TOKENS = 150_000   # ask the model to wrap up
HARD_CONTEXT_TOKENS = 190_000   # stop
WAITS = (30, 60, 120, 240, 300, 300)

TOOLS = [
    {"name": "list_dir", "description": "List a directory (names, '/' marks folders). Paths are relative to the "
     "repository root, e.g. 'data/meta_harness/runs' or 'src/meta_harness/candidates'.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
    {"name": "read_file", "description": "Read a text file with line numbers. Use offset/limit (lines) for "
     "long files.", "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}, "offset": {"type": "integer", "description": "first line, 1-based"},
        "limit": {"type": "integer", "description": "number of lines (default 400)"}}, "required": ["path"]}},
    {"name": "grep", "description": "Search files under a directory for a regular expression; returns "
     "path:line:text (at most max_results lines).", "parameters": {"type": "object", "properties": {
        "pattern": {"type": "string"}, "path": {"type": "string"},
        "glob": {"type": "string", "description": "file name filter, e.g. '*.json' (default all text files)"},
        "max_results": {"type": "integer"}}, "required": ["pattern", "path"]}},
    {"name": "copy_candidate", "description": "Start a new candidate as a copy of an existing one: copies "
     "src/meta_harness/candidates/<source>/harness.py to src/meta_harness/candidates/<new_id>/harness.py. "
     "new_id must look like c016_short_name and not exist yet.", "parameters": {"type": "object", "properties": {
        "source": {"type": "string"}, "new_id": {"type": "string"}}, "required": ["source", "new_id"]}},
    {"name": "write_file", "description": "Write the whole harness.py of a NEW candidate (one you created in this "
     "session, without runs). path: src/meta_harness/candidates/<id>/harness.py.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"]}},
    {"name": "edit_file", "description": "Replace one exact, unique piece of text in a NEW candidate's harness.py.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"},
                                                     "new": {"type": "string"}}, "required": ["path", "old", "new"]}},
    {"name": "run_lint", "description": "Run the linter on a candidate; returns 'ok' or the problems to fix.",
     "parameters": {"type": "object", "properties": {"candidate": {"type": "string"}}, "required": ["candidate"]}},
    {"name": "log_iteration", "description": "Record this iteration: the candidate IDs to evaluate (each must "
     "pass lint) and a note with your diagnosis and what each candidate tests. Call once, at the end.",
     "parameters": {"type": "object", "properties": {"candidates": {"type": "array", "items": {"type": "string"}},
                                                     "note": {"type": "string"}}, "required": ["candidates", "note"]}},
    {"name": "finish", "description": "End the session after log_iteration, with a short summary.",
     "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}},
]
for _tool in TOOLS:  # text mode: name its own folders (mode.paths is the identity in pages mode)
    _tool["description"] = mode.paths(_tool["description"])


class ToolError(Exception):
    pass


def resolve_readable(path: str) -> Path:
    target = (ROOT / path).resolve()
    if not any(target == r or r in target.parents for r in READ_ROOTS) or             any(target == h or h in target.parents for h in HIDDEN):
        raise ToolError(mode.paths("Only src/meta_harness/ (without the other search's candidates) and "
                                   "data/meta_harness/ can be read"))
    if not target.exists():
        raise ToolError(f"No such path: {path}")
    return target


def cut(text: str, limit: int = MAX_RESULT_CHARS) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n[... cut: {len(text) - limit} more characters]"


class Session:
    def __init__(self, iteration: int, models: list[str]):
        self.iteration, self.models = iteration, models
        self.dir = mode.BASE / "iterations" / str(iteration)
        self.created: set[str] = set()
        self.logged: list[str] | None = None
        self.finished = False

    # -- tools ----------------------------------------------------------------------------------
    def list_dir(self, path: str) -> str:
        target = resolve_readable(path)
        if not target.is_dir():
            raise ToolError(f"Not a directory: {path}")
        names = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir() if p not in HIDDEN)
        return cut("\n".join(names) or "(empty)")

    def read_file(self, path: str, offset: int = 1, limit: int = 400) -> str:
        target = resolve_readable(path)
        if target.is_dir():
            raise ToolError("That is a directory; use list_dir")
        if target.suffix.lower() in {".png", ".jpg", ".jpeg", ".pdf"}:
            raise ToolError("Binary file")
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, int(offset or 1))
        chosen = lines[start - 1:start - 1 + max(1, min(int(limit or 400), 2000))]
        body = "\n".join(f"{start + i:6d}\t{line}" for i, line in enumerate(chosen))
        return cut(f"[{path}: lines {start}-{start + len(chosen) - 1} of {len(lines)}]\n{body}")

    def grep(self, pattern: str, path: str, glob: str = "*", max_results: int = 100) -> str:
        target = resolve_readable(path)
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            raise ToolError(f"Bad regular expression: {exc}") from None
        files = [target] if target.is_file() else sorted(p for p in target.rglob(glob or "*") if p.is_file()
                                                         and not any(h in p.parents for h in HIDDEN))
        out, limit = [], max(1, min(int(max_results or 100), 500))
        for f in files:
            if f.suffix.lower() in {".png", ".jpg", ".jpeg", ".pdf"}:
                continue
            try:
                for n, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    if regex.search(line):
                        out.append(f"{f.relative_to(ROOT)}:{n}:{line[:300]}")
                        if len(out) >= limit:
                            return cut("\n".join(out) + "\n[max_results reached]")
            except OSError:
                continue
        return cut("\n".join(out) or "(no matches)")

    def _own_candidate(self, path: str) -> Path:
        target = (ROOT / path).resolve()
        cid = target.parent.name
        if target.name != "harness.py" or target.parent.parent != CANDIDATES or cid not in self.created:
            raise ToolError(mode.paths("You can only write src/meta_harness/candidates/<id>/harness.py of a "
                                       "candidate you created in this session with copy_candidate"))
        return target

    def copy_candidate(self, source: str, new_id: str) -> str:
        if not ID_PATTERN.match(new_id):
            raise ToolError("new_id must look like c016_short_name (lowercase, digits, underscores)")
        number = int(new_id[1:4])
        taken = [int(p.name[1:4]) for p in CANDIDATES.iterdir() if p.is_dir() and re.match(r"c\d{3}_", p.name)]
        if (CANDIDATES / new_id).exists() or number in taken:
            raise ToolError(f"Number c{number:03d} is taken; the next free number is c{max(taken) + 1:03d}")
        src = CANDIDATES / source / "harness.py"
        if not src.is_file():
            raise ToolError(f"No candidate {source}")
        (CANDIDATES / new_id).mkdir()
        shutil.copy2(src, CANDIDATES / new_id / "harness.py")
        self.created.add(new_id)
        return mode.paths(f"Created src/meta_harness/candidates/{new_id}/harness.py as a copy of {source}. Set "
                          f"META name to '{new_id}' and parent to '{source}'.")

    def write_file(self, path: str, content: str) -> str:
        target = self._own_candidate(path)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} characters to {path}."

    def edit_file(self, path: str, old: str, new: str) -> str:
        target = self._own_candidate(path)
        text = target.read_text(encoding="utf-8")
        count = text.count(old)
        if count != 1:
            raise ToolError(f"The old text occurs {count} times; it must occur exactly once")
        target.write_text(text.replace(old, new), encoding="utf-8")
        return f"Edited {path}."

    def run_lint(self, candidate: str) -> str:
        problems = lint.check(candidate)
        if not problems:
            try:
                runner.load_candidate(candidate)
            except Exception as exc:  # syntax or META errors the linter does not see
                problems = [f"loading failed: {type(exc).__name__}: {str(exc)[:500]}"]
        return "ok" if not problems else "FAILED:\n" + "\n".join(problems)

    def log_iteration(self, candidates: list[str], note: str) -> str:
        bad = {c: self.run_lint(c) for c in candidates}
        bad = {c: r for c, r in bad.items() if r != "ok"}
        if bad:
            raise ToolError("Fix lint first: " + json.dumps(bad)[:3000])
        if not candidates:
            raise ToolError("No candidates")
        frontier.log_iteration(self.iteration, candidates, note)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "candidates.txt").write_text("\n".join(candidates) + "\n", encoding="utf-8")
        self.logged = list(candidates)
        return f"Logged iteration {self.iteration} with {len(candidates)} candidates. Now call finish."

    def finish(self, summary: str) -> str:
        self.finished = True
        return "Session finished."

    def run_tool(self, name: str, arguments: str) -> str:
        if name not in {t["name"] for t in TOOLS}:
            return f"ERROR: unknown tool {name}"
        try:
            args = json.loads(arguments or "{}")
            return getattr(self, name)(**args)
        except ToolError as exc:
            return f"ERROR: {exc}"
        except (TypeError, ValueError) as exc:
            return f"ERROR: bad arguments for {name}: {exc}"
        except OSError as exc:
            return f"ERROR: {type(exc).__name__}: {exc}"


def system_prompt() -> str:
    return (mode.PROPOSER_DOC.read_text(encoding="utf-8") + mode.paths("""

## Your tools (this session)
You work only through these tools: list_dir, read_file, grep (read under src/meta_harness/ and
data/meta_harness/), copy_candidate, write_file, edit_file (only new candidates you create), run_lint,
log_iteration, finish. You cannot run Python or the runner. The API a candidate uses is in
src/meta_harness/api.py; the seed is src/meta_harness/candidates/c000_baseline/harness.py.
Work in this order: read the frontier and history, diagnose from traces and grades, create 3-6 candidates
(copy_candidate, then write_file or edit_file; set META name and parent), run_lint each until ok,
log_iteration once, then finish. Keep tool outputs small: use offset/limit and grep."""))


def user_prompt(iteration: int, models: list[str]) -> str:
    return mode.paths(f"You are the proposer of the meta-harness search, iteration {iteration}.\n"
            "Goal: ONE common harness that improves every target model; the same code and settings run on all of them.\n"
            f"Target models: {' '.join(models)}.\n"
            "Start with data/meta_harness/frontier.md (the 'Common harness' table) and data/meta_harness/history.jsonl,\n"
            "then the traces and grades under data/meta_harness/runs/. Then create, lint and log your candidates.")


def chat(c, messages: list[dict], settings: Settings, model: str):
    waits = list(WAITS)
    while True:
        try:
            return c.chat.completions.create(model=model, messages=messages, tools=[{"type": "function", "function": t}
                                                                                    for t in TOOLS],
                                             **settings.request_options(model))
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            text = str(exc).lower()
            if status == 400 and ("context" in text or "maximum" in text or "too long" in text):
                raise
            if (status in {408, 409, 429} or (status or 0) >= 500 or type(exc).__name__ in
                    {"APIConnectionError", "APITimeoutError"}) and waits:
                wait = round(waits.pop(0) * random.uniform(0.75, 1.25))
                print(f"  proposer request: {status or type(exc).__name__}; retrying in {wait} s", flush=True)
                time.sleep(wait)
                continue
            raise


def trim_old_results(messages: list[dict]) -> bool:
    """Shorten the oldest long tool results (keeps the last 6 messages); False if nothing left to trim."""
    for m in messages[:-6]:
        if m.get("role") == "tool" and len(m["content"]) > 600:
            m["content"] = m["content"][:500] + "\n[... trimmed to save context]"
            return True
    return False


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--iteration", type=int, required=True)
    p.add_argument("--models", nargs="+", default=list(runner.TARGETS))
    p.add_argument("--model", default=KIMI, help="Proposer model (default Kimi K3.1 Pro, the judges' deployment)")
    p.add_argument("--max-turns", type=int, default=80)
    p.add_argument("--max-tokens", type=int, default=32000, help="Per reply, reasoning included")
    args = p.parse_args()
    session = Session(args.iteration, args.models)
    session.dir.mkdir(parents=True, exist_ok=True)
    transcript = session.dir / "proposer_transcript.jsonl"
    settings = Settings(max_tokens=args.max_tokens, temperature=1.0, timeout=880, max_seconds=880)
    c = client(timeout=880)
    messages = [{"role": "system", "content": system_prompt()},
                {"role": "user", "content": user_prompt(args.iteration, args.models)}]
    print(f"Proposer {args.model}, iteration {args.iteration}, up to {args.max_turns} turns", flush=True)
    nudges, warned = 0, False
    for turn in range(1, args.max_turns + 1):
        try:
            response = chat(c, messages, settings, args.model)
        except Exception as exc:
            if getattr(exc, "status_code", None) == 400 and trim_old_results(messages):
                print("  context too long: trimmed an old tool result", flush=True)
                continue
            print(f"Proposer request failed: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
            break
        choice = response.choices[0]
        message = choice.message
        reasoning = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None) or ""
        calls = message.tool_calls or []
        entry = {"role": "assistant", "content": message.content or ""}
        if reasoning:
            entry["reasoning_content"] = reasoning  # kept for the model's own multi-step tool use
        if calls:
            entry["tool_calls"] = [{"id": tc.id, "type": "function",
                                    "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                                   for tc in calls]
        messages.append(entry)
        usage = response.usage.model_dump() if response.usage else {}
        results = []
        for tc in calls:
            result = session.run_tool(tc.function.name, tc.function.arguments)
            results.append(result)
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
            print(f"  turn {turn}: {tc.function.name}({tc.function.arguments[:150]}) -> {result[:120]!r}", flush=True)
        with transcript.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "turn": turn,
                                "finish_reason": choice.finish_reason, "content": message.content or "",
                                "reasoning_chars": len(reasoning), "usage": usage,
                                "tool_calls": [{"name": tc.function.name, "arguments": tc.function.arguments,
                                                "result": r[:4000]} for tc, r in zip(calls, results)]},
                               ensure_ascii=False) + "\n")
        if session.finished:
            break
        if not calls:
            nudges += 1
            if nudges > 3:
                print("  no tool calls after 3 reminders; stopping", flush=True)
                break
            messages.append({"role": "user", "content": "Continue with the tools. When your candidates pass "
                             "run_lint, call log_iteration once and then finish."})
        prompt_tokens = usage.get("prompt_tokens") or 0
        if prompt_tokens > HARD_CONTEXT_TOKENS:
            print(f"  context {prompt_tokens} tokens: stopping", flush=True)
            break
        if prompt_tokens > SOFT_CONTEXT_TOKENS and not warned:
            warned = True
            messages.append({"role": "user", "content": "Your context is nearly full. Stop reading: finish your "
                             "candidates, run_lint them, call log_iteration and finish."})
    print(f"Proposer done: logged {session.logged or 'nothing'}; created {sorted(session.created)}", flush=True)
    return 0 if session.logged else 1


if __name__ == "__main__":
    raise SystemExit(main())
