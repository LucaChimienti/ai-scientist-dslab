"""Checks a harness file before it runs (decisions 2026-11-28).

- AST rules: imports only from ALLOWED_IMPORTS, no file/OS/network access, no exec/eval/__import__ and
  similar builtins, no `_private` or dunder attributes, a top-level solve(problem, model, tools).
- No exam text: no run of NGRAM words (3+ letters each) that also occurs in any prepared exam's questions,
  solutions, rubrics or page maps, so a harness cannot carry exam-specific content into the test.
Violations are returned as short messages (no exam text) for the proposer.
"""
from __future__ import annotations

import ast
from functools import lru_cache
import json
from pathlib import Path
import re
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swissai import ROOT

ALLOWED_IMPORTS = {"json", "re", "math", "fractions", "decimal", "collections", "itertools", "functools",
                   "statistics", "typing", "dataclasses", "string", "textwrap", "random",
                   "concurrent"}  # concurrent.futures: parallel samples (Model is thread-safe)
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr",
                   "setattr", "delattr", "input", "breakpoint", "exit", "quit", "help", "memoryview"}
MAX_CHARACTERS = 60_000
NGRAM = 8
WORD = re.compile(r"[^\W\d_]{3,}")


def words(text: str) -> list[str]:
    return WORD.findall(text.lower())


def shingles(text: str) -> set[int]:
    w = words(text)
    return {hash(tuple(w[i:i + NGRAM])) for i in range(len(w) - NGRAM + 1)}


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def _allowed_text() -> str:
    """Our own prompt texts, which harnesses may reuse."""
    from baseline_multimodal_harness import per_problem
    return "\n".join([*per_problem.INTRO.values(), per_problem.INSTRUCTIONS, per_problem.RETRY_NOTE])


@lru_cache(maxsize=4)
def exam_index(root: Path = ROOT) -> frozenset[int]:
    """Shingles of every prepared exam's answers.json (questions, solutions), rubrics and page map."""
    files = [*(root / "data" / "prepared_solutions").glob("*/*/answers.json"),
             *(root / "data" / "prepared_solutions").glob("*/*/rubrics/*/answers.json"),
             *(root / "data" / "items").glob("*/*/problem_pages.json")]
    index: set[int] = set()
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for text in _strings(data):
            index |= shingles(text)
    return frozenset(index - shingles(_allowed_text()))


def check_source(source: str, index: frozenset[int] | set[int] = frozenset()) -> list[str]:
    problems = []
    if len(source) > MAX_CHARACTERS:
        problems.append(f"file has {len(source)} characters; the limit is {MAX_CHARACTERS}")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return problems + [f"syntax error at line {exc.lineno}: {exc.msg}"]
    for node in ast.walk(tree):
        line = getattr(node, "lineno", "?")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    problems.append(f"line {line}: import of {alias.name} is not allowed")
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                problems.append(f"line {line}: import from {node.module or '.'} is not allowed")
        elif isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith("__")):
            problems.append(f"line {line}: name {node.id} is not allowed")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            problems.append(f"line {line}: attribute {node.attr} is not allowed")
        elif isinstance(node, (ast.Global, ast.Nonlocal)) and any(n.startswith("__") for n in node.names):
            problems.append(f"line {line}: dunder names are not allowed")
    solve = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "solve"]
    if not solve:
        problems.append("no top-level function solve(problem, model, tools)")
    elif len(solve[0].args.args) < 3:
        problems.append("solve must take (problem, model, tools)")
    if index:
        hits = len(shingles(source) & index)
        if hits:
            problems.append(f"{hits} passage(s) of {NGRAM}+ words match exam, solution or rubric text; "
                            "harnesses must not contain exam-specific content")
    return problems


def check_file(path: Path, *, root: Path = ROOT, use_index: bool = True) -> list[str]:
    return check_source(Path(path).read_text(encoding="utf-8"), exam_index(root) if use_index else frozenset())


def main() -> int:
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("harness", type=Path, nargs="+")
    args = p.parse_args()
    bad = 0
    for path in args.harness:
        problems = check_file(path)
        bad += bool(problems)
        print(f"{path}: {'ok' if not problems else 'REJECTED'}")
        for message in problems:
            print(f"  - {message}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
