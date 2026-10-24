"""Run the transcription pipeline on a selection of exams, unattended and resumable.

Selection (default): written exams ("Exams" type) with an official solution from the given
courses, most recent first, up to --limit. Exams whose items.json already validates are skipped.
Each exam runs in a subprocess so one failure never stops the batch. Progress goes to
data/items/batch_log.jsonl and a summary table is printed (and written) at the end.

Usage:
  python -X utf8 src/batch_transcribe.py --courses PhysikI PhysikII PhysikIII --limit 30
  python -X utf8 src/batch_transcribe.py --courses PhysikI --limit 5 --dry-run
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "vmp"
ITEMS = ROOT / "data" / "items"
LOG = ITEMS / "batch_log.jsonl"
PY = [sys.executable, "-X", "utf8"]


def semester_key(name: str) -> tuple[int, int]:
    """'HS25' -> (2025, 2); 'FS 1' -> (2001, 1); unknown -> (0, 0). Higher = more recent."""
    m = re.search(r"\b(FS|HS)\s*(\d{1,2})\b", name or "")
    if not m:
        m2 = re.search(r"(19|20)(\d{2})", name or "")
        return (int(m2.group(0)), 0) if m2 else (0, 0)
    return (2000 + int(m.group(2)), 1 if m.group(1) == "FS" else 2)


def select(courses: list[str], limit: int, require_solution: bool) -> list[dict]:
    cat = json.loads((RAW / "catalogue.json").read_text(encoding="utf-8"))["exams"]
    rows = [r for r in cat if r["category_slug"] in courses and r.get("examtype") == "Exams"
            and r.get("canView", True) and (r.get("has_solution") or not require_solution)]
    rows = [r for r in rows if (RAW / r["category_slug"] / r["filename"]).exists()]
    rows.sort(key=lambda r: semester_key(r["displayname"]), reverse=True)
    return rows[:limit]


def already_ok(course: str, stem: str) -> bool:
    v = ITEMS / course / stem / "validation.json"
    return v.exists() and json.loads(v.read_text(encoding="utf-8")).get("ok", False)


def run_one(course: str, stem: str, workers: int) -> dict:
    t0 = time.time()
    rec = {"course": course, "exam": stem, "started_utc": datetime.now(timezone.utc).isoformat()}
    p = subprocess.run(PY + [str(ROOT / "src" / "transcribe_exam.py"), "--course", course, "--exam", stem,
                             "--workers", str(workers)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    rec["transcribe_rc"] = p.returncode
    if p.returncode != 0:
        rec["error"] = (p.stderr or p.stdout)[-1500:]
    else:
        v = subprocess.run(PY + [str(ROOT / "src" / "validate_items.py"), str(ITEMS / course / stem / "items.json")],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        rec["validate_rc"] = v.returncode
        vj = ITEMS / course / stem / "validation.json"
        if vj.exists():
            rep = json.loads(vj.read_text(encoding="utf-8"))
            rec.update(ok=rep["ok"], counts=rep["counts"], n_errors=len(rep["errors"]), n_warnings=len(rep["warnings"]),
                       errors=rep["errors"][:5])
    rec["seconds"] = round(time.time() - t0)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--courses", nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--no-solution-ok", action="store_true", help="also include exams without official solution")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    ITEMS.mkdir(parents=True, exist_ok=True)
    rows = select(a.courses, a.limit, not a.no_solution_ok)
    print(f"selected {len(rows)} exams:")
    for r in rows:
        done = already_ok(r["category_slug"], Path(r["filename"]).stem)
        print(f"  {r['category_slug']:10s} {Path(r['filename']).stem}  {r['displayname']:8s} {r['remark'][:22]:22s} {'DONE' if done else ''}")
    if a.dry_run:
        return 0
    results = []
    for i, r in enumerate(rows, 1):
        course, stem = r["category_slug"], Path(r["filename"]).stem
        if already_ok(course, stem):
            print(f"[{i}/{len(rows)}] {course}/{stem}: already validated, skip", flush=True)
            continue
        print(f"[{i}/{len(rows)}] {course}/{stem} ({r['displayname']}, {r['remark']}) ...", flush=True)
        rec = run_one(course, stem, a.workers)
        status = "OK" if rec.get("ok") else ("INVALID" if rec.get("transcribe_rc") == 0 else "FAILED")
        c = rec.get("counts", {})
        print(f"      {status} in {rec['seconds']} s  parts={c.get('parts')} errors={rec.get('n_errors')} "
              f"{(rec.get('errors') or rec.get('error', ''))[:1] if isinstance(rec.get('errors'), list) else rec.get('error', '')[:200]}", flush=True)
        results.append(rec)
    ok = sum(1 for r in results if r.get("ok"))
    print(f"\nbatch done: {ok}/{len(results)} validated OK, {len(rows) - len(results)} skipped as done")
    summary = ITEMS / "batch_summary.json"
    summary.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
