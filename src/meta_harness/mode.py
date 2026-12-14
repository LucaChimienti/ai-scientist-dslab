"""Input mode of the search: `pages` (the default, the page-image setup) or `text` (the text setup).

Set META_HARNESS_MODE=text in the environment of every meta_harness script (runner, frontier, lint,
proposer, test_heldout, loop.sh). The pages mode is unchanged by this switch: same folders, targets and
api.POLICY as before. The text mode is the same method on the benchmark's text input (the dataset
transcription with the figure descriptions of page map m5, per_problem.problem_text), with its own
candidates, runs, frontier and held-out results, so the two searches never read or write each other's
files (user, 2026-12-05: same search set, method and judges for text and pages).
"""
from __future__ import annotations

import os
from pathlib import Path

from swissai import ROOT

MODES = ("pages", "text")
MODE = os.environ.get("META_HARNESS_MODE", "pages").strip() or "pages"
if MODE not in MODES:
    raise ValueError(f"META_HARNESS_MODE must be one of {MODES}, got {MODE!r}")
TEXT = MODE == "text"

HERE = Path(__file__).resolve().parent
CANDIDATES = HERE / ("candidates_text" if TEXT else "candidates")
OTHER_CANDIDATES = HERE / ("candidates" if TEXT else "candidates_text")  # the other search's: never read
BASE = ROOT / ("data/meta_harness_text" if TEXT else "data/meta_harness")
HELDOUT_OUT = ROOT / ("data/benchmark_sets/benchmark_v2_meta_harness_text" if TEXT
                      else "data/benchmark_sets/benchmark_v2_meta_harness")
PROPOSER_DOC = HERE / ("PROPOSER_TEXT.md" if TEXT else "PROPOSER.md")


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def paths(text: str) -> str:
    """Rewrite the pages-mode paths named in prompts and messages to this mode's folders."""
    if not TEXT:
        return text
    return text.replace("src/meta_harness/candidates", rel(CANDIDATES)).replace("data/meta_harness", rel(BASE)) \
        .replace("PROPOSER.md", PROPOSER_DOC.name)
