"""Model-owned benchmark output paths (folder spelling is user-selected).

Runs of the main benchmark live under data/mulidmodal_hanress_benchmark/. A named run set (e.g. the
validation set) gets its own root data/benchmark_sets/<run_set>/ with the same inner layout.
"""
from pathlib import Path
import re

BENCHMARK_FOLDER = "mulidmodal_hanress_benchmark"
RUN_SETS_FOLDER = "benchmark_sets"


def model_slug(model: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model.replace("/", "__"))
    if not slug or slug in {".", ".."}:
        raise ValueError("Invalid model name")
    return slug


def benchmark_root(root: Path, run_set: str | None = None) -> Path:
    if run_set is None:
        return root.resolve() / "data" / BENCHMARK_FOLDER
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_set):
        raise ValueError(f"Invalid run set name: {run_set!r}")
    return root.resolve() / "data" / RUN_SETS_FOLDER / run_set


def model_root(root: Path, model: str, input_mode: str = "pages", run_set: str | None = None) -> Path:
    """Page-image runs keep the plain model folder; text runs get <model>__text."""
    return benchmark_root(root, run_set) / (model_slug(model) + ("" if input_mode == "pages" else f"__{input_mode}"))


def exam_runs(root: Path, model: str, exam_id: str, input_mode: str = "pages", run_set: str | None = None) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*/[A-Za-z0-9][A-Za-z0-9_-]*", exam_id):
        raise ValueError("Expected a Course/exam ID")
    return model_root(root, model, input_mode, run_set) / exam_id


def exam_id_from_folder(folder: Path) -> str:
    return f"{folder.parent.name}/{folder.name}"
