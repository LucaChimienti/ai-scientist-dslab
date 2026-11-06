"""Prepare a sequential batch: --exams PhysikI/wq2npp8i PhysikI/60x4y4xe."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from jsonschema import ValidationError

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swissai import ROOT
from baseline_multimodal_harness import batch_common as common
from baseline_multimodal_harness.baseline_png_harness import exam_pages, run_pngs
from baseline_multimodal_harness.models import DEFAULT_MODEL, add_generation_args, available_models, require_multimodal, settings_from_args, Settings
from baseline_multimodal_harness.parse_solution_from_png import PROMPT, SOLUTION_SCHEMA, solution_inputs


def preparation_key(sources: dict, model: str, settings: Settings, dpi: int) -> str:
    return common.object_hash({"sources": sources, "model": model, "settings": settings.record(model),
                               "dpi": dpi, "prompt": PROMPT, "schema": SOLUTION_SCHEMA})


def cached_preparation(root: Path, value: str, key: str, renders: dict) -> bool:
    path = common.prepared_path(root, value)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        metadata = json.loads(path.with_name("provenance.json").read_text(encoding="utf-8"))
        common.validate_prepared(data, exam_id=value)
        return (metadata["preparation_key"] == key and metadata["renders"] == renders
                and metadata["answers_sha256"] == common.digest(path))
    except (OSError, ValueError, KeyError, TypeError, ValidationError):
        return False


def prepare_batch(ids: list[str], *, root: Path = ROOT, model: str = DEFAULT_MODEL,
                  settings: Settings = Settings(), dpi: int = 130,
                  force: bool = False, dry_run: bool = False) -> dict:
    ids = common.unique_ids(ids)
    if not ids or dpi <= 0:
        raise ValueError("Supply at least one exam and a positive DPI")
    require_multimodal(model)
    settings.request_options(model)
    manifest = root / "data/prepared_solutions/benchmark_exams.txt"
    if manifest.exists():
        common.read_manifest(manifest)  # Reject malformed existing lists before inference.
    summary = {"batch_id": common.run_id(), "model": model, "settings": settings.record(model),
               "dpi": dpi, "dry_run": dry_run, "status": "running", "exams": []}
    summary_path = manifest.parent / "batches" / summary["batch_id"] / "summary.json"
    catalogue_checked = False
    if not dry_run:
        common.save_json(summary_path, summary)
    for index, value in enumerate(ids, 1):
        entry = {"exam_id": value, "status": "running"}
        summary["exams"].append(entry)
        print(f"Exam {value} — {index}/{len(ids)}", flush=True)
        try:
            paths = common.source_paths(root, value)
            sources = {kind: common.inspect_pdf(path) for kind, path in paths.items()}
            entry["sources"] = sources
            key = preparation_key(sources, model, settings, dpi)
            folder = root / "data/items" / value
            if dry_run:
                entry.update(status="would_prepare", exam_pages=sources["exam"]["page_count"],
                             solution_pages=sources["solution"]["page_count"], output=str(common.prepared_path(root, value)))
                print(f"  {entry['exam_pages']} exam / {entry['solution_pages']} solution pages; dry run")
                continue
            renders = {kind: common.render_pdf(path, folder, kind, dpi) for kind, path in paths.items()}
            entry["renders"] = renders
            if not force and cached_preparation(root, value, key, renders):
                entry["status"] = "cached"
                print("  Reusing matching prepared solution", flush=True)
            else:
                if not catalogue_checked:
                    if model not in available_models():
                        raise ValueError(f"Preparation model is not currently available: {model}")
                    catalogue_checked = True
                destination = common.prepared_path(root, value)
                attempt = destination.parent / "runs" / common.run_id()
                entry["attempt"] = str(attempt)
                pages, labels = solution_inputs(folder)
                result = run_pngs(folder, pages, attempt, model=model, page_labels=labels,
                                  settings=settings, page_prefix="solution", prompt=PROMPT,
                                  answer_schema=SOLUTION_SCHEMA, validator=common.validate_prepared)
                # Ensure files were not swapped during inference.
                if any(common.inspect_pdf(paths[k]) != sources[k] or common.verify_render(folder, k) != renders[k]
                       for k in paths):
                    raise ValueError("PDFs or rendered pages changed during preparation")
                data = json.loads(result.read_text(encoding="utf-8"))
                common.validate_prepared(data, exam_id=value)
                metadata = {"exam_id": value, "status": "completed", "preparation_key": key,
                            "sources": sources, "renders": renders, "model": model,
                            "settings": settings.record(model), "run_path": str(attempt.resolve())}
                if destination.exists():
                    archive = destination.parent / "published_history" / common.run_id()
                    common.atomic_write(archive / "answers.json", destination.read_text(encoding="utf-8"))
                    old_meta = destination.with_name("provenance.json")
                    if old_meta.exists():
                        common.atomic_write(archive / "provenance.json", old_meta.read_text(encoding="utf-8"))
                common.save_json(destination, data)
                metadata["answers_sha256"] = common.digest(destination)
                common.save_json(destination.with_name("provenance.json"), metadata)
                entry["status"] = "prepared"
            common.append_manifest(manifest, value)
            entry["answers_path"] = str(common.prepared_path(root, value).resolve())
        except KeyboardInterrupt:
            entry["status"] = "interrupted"
            summary["status"] = "interrupted"
            common.save_json(summary_path, summary)
            raise
        except Exception as exc:
            entry.update(status="failed", error_type=type(exc).__name__)
            if isinstance(exc, (ValueError, OSError)):
                entry["error"] = str(exc)
            # SDK exceptions can contain request data; keep failure records sanitized.
            print(f"  Failed: {type(exc).__name__}; continuing", flush=True)
        finally:
            if not dry_run:
                common.save_json(summary_path, summary)
    summary["status"] = "failed" if any(e["status"] == "failed" for e in summary["exams"]) else "completed"
    if not dry_run:
        common.save_json(summary_path, summary)
        print(f"Batch summary: {summary_path}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exams", nargs="+", required=True, metavar="COURSE/EXAM")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dpi", type=int, default=130)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Inspect local PDFs only; no writes or API calls")
    add_generation_args(parser)
    args = parser.parse_args()
    result = prepare_batch(args.exams, model=args.model, settings=settings_from_args(args),
                           dpi=args.dpi, force=args.force, dry_run=args.dry_run)
    return int(result["status"] != "completed")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        raise SystemExit("Preparation stopped; completed exams and partial outputs are preserved.")
    except Exception as exc:
        raise SystemExit(f"Preparation failed: {type(exc).__name__}" + (f": {exc}" if isinstance(exc, (ValueError, OSError)) else ""))
