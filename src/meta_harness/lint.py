"""Static checks on a candidate before it runs: only the ctx interface, no exam-specific content.

  python src/meta_harness/lint.py c001_example [c002 ...]

Rejected:
- imports outside ALLOWED_IMPORTS (no file system, network, subprocess or project data access);
- calls to open/exec/eval/compile/__import__/globals and file methods (read_text, write_bytes, ...);
- string literals naming a course or exam of the dataset, or a data/solution/rubric path;
- string literals sharing an 8-word run with the reference solutions, rubrics or question texts of
  the search set (copied exam content would turn the search into memorisation).
Candidates other than c000 must also be one harness for every model (check_common): no ctx.target, no model
names outside META helpers/rationale and docstrings, settings only under META["settings"]["default"]
(temperature, top_p, max_tokens, timeout, max_seconds; thinking is set by the setup).
The held-out benchmark (v2) is the second guard: it is never run during the search.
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
from meta_harness import mode

CANDIDATES = mode.CANDIDATES  # pages: candidates/; text: candidates_text/ (mode.py)
SEARCH_SET = ROOT / "data/prepared_solutions/validation_set_v1.txt"
ALLOWED_IMPORTS = {"__future__", "json", "re", "math", "statistics", "string", "textwrap", "itertools", "functools",
                   "collections", "dataclasses", "typing", "random", "time", "unicodedata", "fractions", "decimal",
                   "copy", "enum", "concurrent", "concurrent.futures", "meta_harness.api",
                   "baseline_multimodal_harness.mc_policy"}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "breakpoint",
                   "input", "setattr", "delattr"}
FORBIDDEN_ATTRIBUTES = {"read_text", "read_bytes", "write_text", "write_bytes", "open", "unlink", "rmdir",
                        "mkdir", "rename", "glob", "rglob", "iterdir", "system", "popen", "__dict__", "_calls",
                        "__globals__", "__builtins__", "__subclasses__", "_lock", "_png_crop"}
FORBIDDEN_TEXT = re.compile(r"prepared_solutions|rubrics/|data/|\w\.json\b|solution_p\d|\.png\b|\.pdf\b", re.I)
SHINGLE = 8
# One common harness for every model (user, 2026-11-28). The seed predates the rule (its per-model
# settings equal api.SETUP_FIXED). Iteration-1 candidates are archived in data/meta_harness_archive/ (packed: data/meta_harness_archive_20261210.tar.gz).
LEGACY_MODEL_SPECIFIC = {"c000_baseline"}
MODEL_WORDS = re.compile(r"apertus|gemma|mistral|qwen|kimi|deepseek|glm|gpt-oss|nemotron|swiss-ai|"
                         r"cscs-inference|rcp-aiaas|swissai-research", re.I)
SETTINGS_ALLOWED = {"temperature", "top_p", "max_tokens", "timeout", "max_seconds"}  # thinking: the setup (api.SETUP_FIXED)


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def shingles(text: str) -> set[tuple[str, ...]]:
    w = words(text)
    return {tuple(w[i:i + SHINGLE]) for i in range(len(w) - SHINGLE + 1)}


def strings_of(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in strings_of(v)]
    if isinstance(value, list):
        return [s for v in value for s in strings_of(v)]
    return []


@lru_cache(maxsize=1)
def reference_shingles() -> frozenset:
    """8-word runs of the search set's question, solution and rubric texts."""
    out = set()
    for exam in SEARCH_SET.read_text(encoding="utf-8").split():
        base = ROOT / "data/prepared_solutions" / exam
        for path in [base / "answers.json", *base.glob("rubrics/*/answers.json")]:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            for text in strings_of(data):
                out |= shingles(text)
    return frozenset(out)


@lru_cache(maxsize=1)
def dataset_names() -> frozenset:
    items = ROOT / "data/items"
    names = set()
    for course in items.iterdir() if items.is_dir() else []:
        if course.is_dir():
            names.add(course.name.lower())
            names |= {exam.name.lower() for exam in course.iterdir() if exam.is_dir()}
    return frozenset(n for n in names if len(n) >= 6)


def check_source(source: str, *, references: frozenset | None = None, names: frozenset | None = None) -> list[str]:
    problems = []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"syntax error: {exc}"]
    references = reference_shingles() if references is None else references
    names = dataset_names() if names is None else names
    for node in ast.walk(tree):
        where = f"line {getattr(node, 'lineno', '?')}"
        if isinstance(node, ast.Import):
            bad = [a.name for a in node.names if a.name not in ALLOWED_IMPORTS]
            if bad:
                problems.append(f"{where}: import {', '.join(bad)} not allowed")
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "") not in ALLOWED_IMPORTS:
                problems.append(f"{where}: from {node.module} import not allowed")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            problems.append(f"{where}: {node.id} not allowed")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRIBUTES:
            problems.append(f"{where}: .{node.attr} not allowed")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value
            if FORBIDDEN_TEXT.search(text):
                problems.append(f"{where}: string mentions project data paths ({FORBIDDEN_TEXT.search(text).group()})")
            hits = sorted(n for n in names if re.search(rf"\b{re.escape(n)}\b", text.lower()))
            if hits:
                problems.append(f"{where}: string names dataset courses/exams {hits[:5]}")
            overlap = shingles(text) & references
            if overlap:
                problems.append(f"{where}: string shares {len(overlap)} 8-word runs with search-set exam content, "
                                f"e.g. '{' '.join(next(iter(overlap)))}'")
    return problems


def meta_literal(tree: ast.Module):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "META" for t in node.targets):
            return node.value
    return None


def check_common(source: str) -> list[str]:
    """The harness must be the same for every model: no branching on the model, no model names in code
    or prompts, and settings only under META["settings"]["default"] (no thinking: the setup owns it).
    Model names are allowed in META["helpers"], META["rationale"] and docstrings."""
    tree = ast.parse(source)
    problems, exempt = [], set()
    meta = meta_literal(tree)
    if not isinstance(meta, ast.Dict):
        return ["META must be a dict literal"]
    for key, value in zip(meta.keys, meta.values):
        name = key.value if isinstance(key, ast.Constant) else None
        if name in {"helpers", "rationale", "name", "parent"}:
            exempt |= {id(n) for n in ast.walk(value)}
        if name == "settings":
            try:
                table = ast.literal_eval(value)
            except ValueError:
                problems.append("META settings must be a literal")
                continue
            if set(table) - {"default"}:
                problems.append(f"META settings may only have 'default' (one setting for all models), got {sorted(table)}")
            bad = set(table.get("default", {})) - SETTINGS_ALLOWED
            if bad:
                problems.append(f"META settings 'default' may not set {sorted(bad)} (thinking belongs to the setup)")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body \
                and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
            exempt.add(id(node.body[0].value))
    for node in ast.walk(tree):
        where = f"line {getattr(node, 'lineno', '?')}"
        if isinstance(node, ast.Attribute) and node.attr == "target":
            problems.append(f"{where}: ctx.target not allowed (one harness for every model)")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in exempt \
                and MODEL_WORDS.search(node.value):
            problems.append(f"{where}: string names a model ({MODEL_WORDS.search(node.value).group()}); "
                            "the harness must not depend on the model")
    return problems


def check(cid: str) -> list[str]:
    path = CANDIDATES / cid / "harness.py"
    if not path.is_file():
        return [f"missing {path}"]
    source = path.read_text(encoding="utf-8")
    problems = check_source(source)
    if cid not in LEGACY_MODEL_SPECIFIC and not problems:
        problems += check_common(source)
    return problems


def main() -> int:
    failed = 0
    for cid in sys.argv[1:] or sorted(p.name for p in CANDIDATES.iterdir() if (p / "harness.py").is_file()):
        problems = check(cid)
        failed += bool(problems)
        print(f"{cid}: " + ("ok" if not problems else "FAILED\n  " + "\n  ".join(problems)))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
