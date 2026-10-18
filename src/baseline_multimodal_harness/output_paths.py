"""Model-owned benchmark output paths (folder spelling is user-selected)."""
from pathlib import Path
import re

BENCHMARK_FOLDER = "mulidmodal_hanress_benchmark"


def model_slug(model: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model.replace("/", "__"))
    if not slug or slug in {".", ".."}:
        raise ValueError("Invalid model name")
    return slug


def benchmark_root(root: Path) -> Path:
    return root.resolve() / "data" / BENCHMARK_FOLDER


def model_root(root: Path, model: str) -> Path:
    return benchmark_root(root) / model_slug(model)


def exam_runs(root: Path, model: str, exam_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*/[A-Za-z0-9][A-Za-z0-9_-]*", exam_id):
        raise ValueError("Expected a Course/exam ID")
    return model_root(root, model) / exam_id


def exam_id_from_folder(folder: Path) -> str:
    return f"{folder.parent.name}/{folder.name}"
