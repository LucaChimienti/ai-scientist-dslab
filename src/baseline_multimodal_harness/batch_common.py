"""Local batch IDs, manifests, source hashes, and reproducible page rendering."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import pymupdf

from baseline_multimodal_harness.baseline_png_harness import exam_pages
from baseline_multimodal_harness.parse_solution_from_png import validate_solutions


def run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def object_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
        f.write(text)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path: Path, value) -> None:
    atomic_write(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def exam_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*/[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise ValueError(f"Invalid exam ID {value!r}; expected Course/exam-stem")
    return value


def unique_ids(values: list[str]) -> list[str]:
    return list(dict.fromkeys(exam_id(v) for v in values))


def read_manifest(path: Path) -> list[str]:
    return unique_ids([line.strip() for line in path.read_text(encoding="utf-8").splitlines()
                       if line.strip() and not line.lstrip().startswith("#")])


def append_manifest(path: Path, value: str) -> None:
    entries = read_manifest(path) if path.exists() else []
    atomic_write(path, "\n".join(unique_ids([*entries, value])) + "\n")


def source_paths(root: Path, value: str) -> dict[str, Path]:
    course, stem = exam_id(value).split("/")
    folder = root / "data/raw/vmp" / course
    paths = {"exam": folder / f"{stem}.pdf", "solution": folder / f"{stem}.solution.pdf"}
    for path in paths.values():
        if not path.is_file():
            raise ValueError(f"Missing PDF: {path}")
    return paths


def inspect_pdf(path: Path) -> dict:
    with pymupdf.open(path) as doc:
        if doc.needs_pass or len(doc) == 0:
            raise ValueError(f"Unreadable or empty PDF: {path}")
        return {"sha256": digest(path), "page_count": len(doc)}


def page_records(folder: Path, prefix: str) -> list[dict]:
    return [{"name": p.name, "sha256": digest(p)} for p in exam_pages(folder, prefix)]


def verify_render(folder: Path, prefix: str) -> dict:
    record = json.loads((folder / "pages" / f"{prefix}_render.json").read_text(encoding="utf-8"))
    images = page_records(folder, prefix)
    if len(images) != record["page_count"] or images != record["images"]:
        raise ValueError(f"Missing or modified {prefix} pages in {folder}")
    for p in exam_pages(folder, prefix):
        if p.read_bytes()[:8] != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"Invalid PNG: {p}")
    return record


def render_pdf(path: Path, folder: Path, prefix: str, dpi: int = 130) -> dict:
    """Render only when hashes/settings differ. Archive old generated pages first."""
    if prefix not in {"exam", "solution"} or dpi <= 0:
        raise ValueError("Invalid page prefix or DPI")
    source = inspect_pdf(path)
    expected = {**source, "dpi": dpi}
    try:
        cached = verify_render(folder, prefix)
        if all(cached.get(k) == v for k, v in expected.items()):
            return cached
    except (OSError, ValueError, KeyError, TypeError):
        pass
    folder.mkdir(parents=True, exist_ok=True)
    pages = folder / "pages"
    pages.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="render_", dir=folder) as temporary:
        stage = Path(temporary)
        images = []
        with pymupdf.open(path) as doc:
            for i, page in enumerate(doc, 1):
                image = stage / f"{prefix}_p{i:02d}.png"
                page.get_pixmap(dpi=dpi).save(image)
                images.append({"name": image.name, "sha256": digest(image)})
        if digest(path) != source["sha256"]:
            raise ValueError(f"PDF changed during rendering: {path}")
        old = [p for p in pages.glob(f"{prefix}_p*.png") if re.fullmatch(rf"{prefix}_p\d+\.png", p.name)]
        old_meta = pages / f"{prefix}_render.json"
        if old_meta.exists():
            old.append(old_meta)
        backup = pages / "render_history" / prefix / run_id()
        if old:
            backup.mkdir(parents=True)
        moved, installed = [], []
        try:
            for p in old:
                p.replace(backup / p.name)
                moved.append(p.name)
            for image in images:
                (stage / image["name"]).replace(pages / image["name"])
                installed.append(image["name"])
            record = {**expected, "images": images}
            save_json(old_meta, record)
        except BaseException:
            for name in installed:
                (pages / name).unlink(missing_ok=True)
            for name in moved:
                (backup / name).replace(pages / name)
            raise
    return record


def validate_prepared(value: dict, *, exam_id: str = "") -> None:
    validate_solutions(value, exam_id=exam_id)
    for entry in value["answers"]:
        if not isinstance(entry["question"], str) or not entry["question"].strip() or entry["max_points"] is None:
            raise ValueError(f"{entry['question_id']}: question text and known maximum points are required for benchmarking")


def prepared_path(root: Path, value: str) -> Path:
    return root / "data/prepared_solutions" / exam_id(value) / "answers.json"
