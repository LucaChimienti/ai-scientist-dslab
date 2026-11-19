"""Build the D-PHYS benchmark dataset: exam + official solution PDFs -> validated items -> frozen release.

All settings come from a config file (configs/dataset_v1.json, configs/dataset_v2.json). Stages, each resumable:
  select      list the exams the config selects (written exams with an official solution PDF, or the
              config's explicit "exams" list)
  transcribe  run src/transcribe_exam.py on every selected exam that is not yet valid, validate it
              (src/validate_items.py --require-source), retry failures; model outputs are cached
              per page / per problem in the work dir, so reruns only redo what is missing
  release     assemble <release_dir>: exams/<course>/<stem>.json (items + labels), parts.jsonl
              (one row per sub-question, all labels, for filtering), manifest.json (counts, models,
              prompt version, source PDF hashes, code commit), DATASHEET.md; applies the human
              corrections file first. --zip also writes <release_dir>.zip for sharing.

  python -X utf8 src/build_dataset.py --config configs/dataset_v1.json select
  python -X utf8 src/build_dataset.py --config configs/dataset_v1.json transcribe [--only PhysikI/wq2npp8i]
  python -X utf8 src/build_dataset.py --config configs/dataset_v1.json release [--zip]

Corrections file (JSON lines, applied in order on every release build, never to the cache):
  {"exam_id": "PhysikI/wq2npp8i", "part_id": "1.2c", "path": "gold_answer.value", "value": "B",
   "reason": "solution PDF marks B", "by": "Luca", "date": "2026-10-25"}
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from item_schema import ExamItems  # noqa: E402
from validate_items import check, validate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "vmp"
PY = [sys.executable, "-X", "utf8"]


def load_config(path: Path) -> dict:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    for k in ("work_dir", "release_dir", "corrections"):
        cfg[k] = ROOT / cfg[k]
    return cfg


def year_term(semester: str | None) -> tuple[int | None, str | None]:
    """'HS25' -> (2025, 'HS'), 'FS 19' -> (2019, 'FS'), 'FS97' -> (1997, 'FS')."""
    m = re.search(r"\b(FS|HS)\s*(\d{2})\b", semester or "")
    if not m:
        return None, None
    yy = int(m.group(2))
    return (2000 + yy if yy <= 50 else 1900 + yy), m.group(1)


def select(cfg: dict) -> list[dict]:
    """Exams chosen by course + exam type, or, if the config lists "exams" (course/stem), exactly those."""
    cat = json.loads((RAW / "catalogue.json").read_text(encoding="utf-8"))["exams"]
    listed = cfg.get("exams")
    rows = []
    for r in cat:
        stem = Path(r["filename"]).stem
        d = RAW / r["category_slug"]
        if listed is not None:
            if f"{r['category_slug']}/{stem}" not in listed:
                continue
        elif r["category_slug"] not in cfg["courses"] or r.get("examtype") not in cfg["exam_types"]:
            continue
        if not (d / r["filename"]).exists():
            continue
        if cfg["require_official_solution"] and not (d / f"{stem}.solution.pdf").exists():
            continue
        rows.append({"exam_id": f"{r['category_slug']}/{stem}", "course": r["category_slug"], "stem": stem,
                     "semester": r["displayname"], "professor": r.get("remark"), "examtype": r["examtype"]})
    if listed is not None:
        missing = sorted(set(listed) - {r["exam_id"] for r in rows})
        if missing:
            raise SystemExit(f"listed exams not in the catalogue or missing PDFs: {missing}")
        rows.sort(key=lambda r: listed.index(r["exam_id"]))
        return rows
    rows.sort(key=lambda r: (cfg["courses"].index(r["course"]), -(year_term(r["semester"])[0] or 0), r["stem"]))
    return rows


# ---------------------------------------------------------------- transcribe

def exam_dir(cfg: dict, r: dict) -> Path:
    return cfg["work_dir"] / r["course"] / r["stem"]


def is_done(cfg: dict, r: dict) -> bool:
    d = exam_dir(cfg, r)
    try:
        prov = json.loads((d / "provenance.json").read_text(encoding="utf-8"))
        val = json.loads((d / "validation.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return bool(prov.get("prompt_version") == cfg["prompt_version"] and val.get("ok") and val.get("require_source")
                and (d / "items.json").exists())


def log(cfg: dict, rec: dict) -> None:
    with (cfg["work_dir"] / "build_log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def faithfulness_errors(d: Path) -> list[str]:
    """What the answering model sees must come from the exam: a part whose question/options are not found in
    the exam transcript (built from the solution, or paraphrased) makes the exam invalid. The result is
    written into validation.json so the exam is never counted as done."""
    from transcribe_exam import unfaithful_parts
    ex = ExamItems.model_validate_json((d / "items.json").read_text(encoding="utf-8"))
    exam_text = (d / "exam.md").read_text(encoding="utf-8")
    bad = [b for pr in ex.problems for b in unfaithful_parts(pr, exam_text)]
    if not bad:
        return []
    err = f"question text not found in the exam transcript (copied from the solution or paraphrased): {bad[:10]}"
    vpath = d / "validation.json"
    val = json.loads(vpath.read_text(encoding="utf-8"))
    val.update(ok=False, errors=[err] + val.get("errors", []))
    vpath.write_text(json.dumps(val, indent=1, ensure_ascii=False), encoding="utf-8")
    return [err]


def transcribe_one(cfg: dict, r: dict) -> dict:
    """Up to max_attempts: run the transcription (resumes from cache); if it ran but does not validate,
    clear the structuring caches (table of contents, problems) so the next attempt restructures."""
    d = exam_dir(cfg, r)
    d.mkdir(parents=True, exist_ok=True)
    rec = {"exam_id": r["exam_id"], "started_utc": datetime.now(timezone.utc).isoformat(), "attempts": []}
    t0 = time.time()
    for attempt in range(1, cfg["max_attempts"] + 1):
        cmd = PY + [str(ROOT / "src" / "transcribe_exam.py"), "--course", r["course"], "--exam", r["stem"],
                    "--out-root", str(cfg["work_dir"]), "--dpi", str(cfg["dpi"]), "--workers", str(cfg["workers"])]
        a = {"attempt": attempt}
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                               timeout=cfg["exam_timeout_minutes"] * 60)
            a["rc"] = p.returncode
            (d / f"transcribe_attempt{attempt}.log").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr, encoding="utf-8")
            if p.returncode != 0:
                a["error"] = (p.stderr.strip() or p.stdout.strip())[-600:]
        except subprocess.TimeoutExpired:
            a["rc"], a["error"] = "timeout", f"exceeded {cfg['exam_timeout_minutes']} min"
        if a["rc"] == 0:
            try:
                rep = validate(d / "items.json", require_source=True)
                a.update(ok=rep["ok"], counts=rep["counts"], errors=rep["errors"][:8], n_warnings=len(rep["warnings"]))
                if rep["ok"]:
                    leak = faithfulness_errors(d)
                    if leak:
                        a.update(ok=False, errors=leak)
            except Exception as exc:  # schema error in the merged file
                a.update(ok=False, errors=[f"{type(exc).__name__}: {str(exc)[:400]}"])
            if a["ok"]:
                rec["attempts"].append(a)
                break
            if (a.get("counts") or {}).get("total_points") == 0:  # exam prints no points (sample/old exam)
                a["errors"] = ["no points printed in the exam (total 0): cannot be scored in points, not retried"] + a["errors"]
                rec["attempts"].append(a)
                break
            for f in list(d.glob("toc_*.json")) + list(d.glob("problem_*.json")) + [d / "items.json"]:
                f.unlink(missing_ok=True)  # restructure from the cached page transcripts next time
        rec["attempts"].append(a)
    last = rec["attempts"][-1]
    rec.update(ok=bool(last.get("ok")), seconds=round(time.time() - t0), counts=last.get("counts"))
    log(cfg, rec)
    return rec


def cmd_transcribe(cfg: dict, only: list[str] | None) -> int:
    rows = [r for r in select(cfg) if not only or r["exam_id"] in only]
    cfg["work_dir"].mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows if not is_done(cfg, r)]
    print(f"{len(rows)} exams selected, {len(rows) - len(todo)} already done, {len(todo)} to transcribe", flush=True)
    n_ok = 0
    for i, r in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {r['exam_id']} ({r['semester']}, {r['professor']}) ...", flush=True)
        rec = transcribe_one(cfg, r)
        n_ok += rec["ok"]
        last = rec["attempts"][-1]
        c = rec.get("counts") or {}
        print(f"      {'OK' if rec['ok'] else 'FAILED'} after {len(rec['attempts'])} attempt(s), {rec['seconds']} s, "
              f"parts={c.get('parts')} " + ("" if rec["ok"] else str(last.get("errors") or last.get("error"))[:300]), flush=True)
    done = sum(is_done(cfg, r) for r in rows)
    print(f"\ntranscribe finished: {n_ok}/{len(todo)} new exams OK; {done}/{len(rows)} selected exams valid", flush=True)
    return 0


# ---------------------------------------------------------------- release

def set_path(obj, path: str, value) -> None:
    keys = path.split(".")
    for k in keys[:-1]:
        obj = obj[int(k)] if isinstance(obj, list) else obj[k]
    last = keys[-1]
    if isinstance(obj, list):
        obj[int(last)] = value
    else:
        if last not in obj:
            raise KeyError(f"no field {path!r}")
        obj[last] = value


def apply_corrections(data: dict, corrections: list[dict]) -> int:
    n = 0
    for c in corrections:
        if c["exam_id"] != data["exam_id"]:
            continue
        if c.get("part_id"):
            parts = [pt for pr in data["problems"] for pt in pr["parts"] if pt["part_id"] == c["part_id"]]
            if len(parts) != 1:
                raise SystemExit(f"correction {c}: part not found")
            set_path(parts[0], c["path"], c["value"])
        else:
            set_path(data, c["path"], c["value"])
        n += 1
    return n


def rubric_source(steps: list[dict]) -> str:
    src = {st["source"] for st in steps}
    return src.pop() if len(src) == 1 else "mixed"


# German / English function words; the transcribing model labelled nearly every exam "de" (v2 release, 2026-11-15)
LANG_WORDS = {"de": set("und der die das ist mit für eine einer nicht sich auf wird sie den dem des ein wie zu bei".split()),
              "en": set("the and of is with for a an that to are be this which what in on by".split())}


def exam_language(data: dict) -> str | None:
    """"de", "en" or "mixed" from the question text: a problem is English when at least 70 % of its function
    words are English (German problems reach about 0.6, English ones 0.94+); problems with fewer than 10 such
    words are not counted. None when no problem can be counted."""
    labels = set()
    for pr in data["problems"]:
        text = " ".join([pr.get("context") or ""] + [pt["question"] + " " + " ".join(map(str, (pt.get("options") or {}).values()))
                                                     for pt in pr["parts"]])
        words = re.findall(r"[a-zäöüß]+", text.lower())
        de, en = (sum(w in LANG_WORDS[k] for w in words) for k in ("de", "en"))
        if de + en >= 10:
            labels.add("en" if en / (de + en) >= 0.7 else "de")
    return labels.pop() if len(labels) == 1 else "mixed" if labels else None


def has_figure(pr: dict, pt: dict) -> bool:
    text = " ".join([pr.get("context") or "", pt.get("question") or "", json.dumps(pt.get("options") or {})])
    return bool(pt.get("figure_pages") or pr.get("figure_pages") or "[FIGURE" in text)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git_commit() -> dict:
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "configs"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return {"commit": head, "uncommitted_code_changes": bool(dirty)}
    except OSError:
        return {"commit": None}


def cmd_release(cfg: dict, make_zip: bool) -> int:
    rows = select(cfg)
    out = cfg["release_dir"]
    if out.exists():
        shutil.rmtree(out)
    (out / "exams").mkdir(parents=True)
    corrections = []
    if cfg["corrections"].exists():
        corrections = [json.loads(l) for l in cfg["corrections"].read_text(encoding="utf-8").splitlines() if l.strip()]
    exams, excluded, part_rows = [], [], []
    n_corr = 0
    for r in rows:
        d = exam_dir(cfg, r)
        if not is_done(cfg, r):
            excluded.append({"exam_id": r["exam_id"], "reason": "not transcribed or not valid"})
            continue
        data = json.loads((d / "items.json").read_text(encoding="utf-8"))
        n_corr += apply_corrections(data, corrections)
        ex = ExamItems.model_validate(data)
        rep = check(ex, require_source=True)
        if not rep["ok"]:
            excluded.append({"exam_id": r["exam_id"], "reason": "invalid after corrections", "errors": rep["errors"][:5]})
            continue
        data = json.loads(ex.model_dump_json())
        data["exam_id"] = r["exam_id"]  # the header model sometimes rewrote it ("Einführung in Kern- und ...")
        data["language"] = exam_language(data) or data["language"]
        prov = json.loads((d / "provenance.json").read_text(encoding="utf-8"))
        year, term = year_term(r["semester"])
        structure_models = sorted({v.get("model") for v in (prov.get("stage2", {}).get("problems") or {}).values()
                                   if isinstance(v, dict) and v.get("model")})
        exam_src = []
        for pr in data["problems"]:
            for pt in pr["parts"]:
                rs = rubric_source(pt["rubric"])
                exam_src.append(rs)
                fig = has_figure(pr, pt)
                pt["labels"] = {"rubric_source": rs, "has_figure": fig, "answer_kind": pt["gold_answer"]["kind"]}
                part_rows.append({
                    "dataset_version": cfg["version"], "exam_id": r["exam_id"], "course": r["course"],
                    "course_name": data["course"], "semester": r["semester"], "year": year, "term": term,
                    "professor": r["professor"], "language": data["language"], "examtype": r["examtype"],
                    "problem_id": pr["problem_id"], "part_id": pt["part_id"], "type": pt["type"],
                    "answer_kind": pt["gold_answer"]["kind"], "points": pt["points"],
                    "n_rubric_steps": len(pt["rubric"]), "rubric_source": rs,
                    "given_points": sum(st["points"] for st in pt["rubric"] if st["source"] == "given"),
                    "has_figure": fig, "depends_on": pt["depends_on"], "heldout": None,
                    "exam_file": f"exams/{r['exam_id']}.json"})
        ex_src = "given" if set(exam_src) == {"given"} else "generated" if set(exam_src) == {"generated"} else "mixed"
        ex_rows = [p for p in part_rows if p["exam_id"] == r["exam_id"]]
        given_share = round(sum(p["given_points"] for p in ex_rows) / sum(p["points"] for p in ex_rows), 4)
        data["release"] = {"dataset_version": cfg["version"], "course_slug": r["course"], "vmp_semester": r["semester"],
                           "year": year, "term": term, "examtype": r["examtype"], "rubric_source": ex_src,
                           "given_points_share": given_share,
                           "prompt_version": prov.get("prompt_version"), "vision_model": prov.get("models", {}).get("vision"),
                           "structure_models": structure_models, "dpi": prov.get("dpi"),
                           "source_pdf_sha256": prov.get("sources")}
        f = out / "exams" / f"{r['exam_id']}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        exams.append({"exam_id": r["exam_id"], "file": f"exams/{r['exam_id']}.json", "sha256": sha256_file(f),
                      "semester": r["semester"], "professor": r["professor"], "language": data["language"],
                      "parts": rep["counts"]["parts"], "total_points": data["total_points"], "rubric_source": ex_src,
                      "given_points_share": given_share,
                      "n_warnings": len(rep["warnings"]), **{k: data["release"][k] for k in
                      ("prompt_version", "vision_model", "structure_models", "source_pdf_sha256")}})
    with (out / "parts.jsonl").open("w", encoding="utf-8") as fh:
        for row in part_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = summarise(part_rows, exams)
    cfg_out = {k: (str(v.relative_to(ROOT)).replace("\\", "/") if isinstance(v, Path) else v) for k, v in cfg.items()}
    manifest = {"dataset_version": cfg["version"], "built_utc": datetime.now(timezone.utc).isoformat(),
                "code": git_commit(), "config": cfg_out, "counts": counts, "corrections_applied": n_corr,
                "exams": exams, "excluded": excluded}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "DATASHEET.md").write_text(datasheet(manifest, part_rows), encoding="utf-8")
    print(f"release {cfg['version']}: {len(exams)} exams, {len(part_rows)} parts, {len(excluded)} excluded, "
          f"{n_corr} corrections -> {out}")
    if make_zip:
        z = shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name)
        print(f"zip: {z}")
    return 0


def summarise(parts: list[dict], exams: list[dict]) -> dict:
    def tally(key):
        return dict(sorted(collections.Counter(p[key] for p in parts).items(), key=lambda kv: str(kv[0])))
    by_course = {}
    for c in sorted({p["course"] for p in parts}):
        ps = [p for p in parts if p["course"] == c]
        by_course[c] = {"exams": len({p["exam_id"] for p in ps}), "parts": len(ps),
                        "points": sum(p["points"] for p in ps),
                        "exams_with_marks": sum(1 for e in exams if e["exam_id"].startswith(c + "/") and e["given_points_share"] > 0),
                        "given_points_share": round(sum(p["given_points"] for p in ps) / max(1e-9, sum(p["points"] for p in ps)), 4)}
    pts = sum(p["points"] for p in parts)
    return {"exams": len(exams), "parts": len(parts), "points": pts, "by_course": by_course,
            "by_answer_kind": tally("answer_kind"), "by_rubric_source_parts": tally("rubric_source"),
            "by_rubric_source_exams": dict(collections.Counter(e["rubric_source"] for e in exams)),
            "given_points_share": round(sum(p["given_points"] for p in parts) / pts, 4) if pts else None,
            "by_language": tally("language"), "with_figure": sum(p["has_figure"] for p in parts)}


def datasheet(m: dict, parts: list[dict]) -> str:
    c = m["counts"]
    years = sorted(p["year"] for p in parts if p["year"])
    share = f"{c['given_points_share']:.0%}" if c["given_points_share"] is not None else "–"
    lines = [f"# D-PHYS exam benchmark, dataset {m['dataset_version']}", "",
             f"Built {m['built_utc'][:19]} UTC from code commit `{(m['code'].get('commit') or '?')[:10]}`"
             + (" (with uncommitted changes)" if m["code"].get("uncommitted_code_changes") else "") + ".",
             "Private: ETH exam material from the VMP collection. Do not share outside the project, never upload",
             "solutions or rubrics to closed-model APIs.", "",
             "## Contents", "",
             f"- **{c['exams']} exams**, **{c['parts']} sub-questions (parts)**, {c['points']:g} points; "
             f"years {years[0] if years else '?'}–{years[-1] if years else '?'}.",
             f"- Rubric source (exams): {c['by_rubric_source_exams']}. Share of points from given rubric steps: {share}.",
             f"- Answer kinds (parts): {c['by_answer_kind']}.",
             f"- Languages (parts; from the question text, not the model's label): {c['by_language']}. Parts referring to a figure: {c['with_figure']}.",
             f"- Excluded (not transcribed or invalid): {len(m['excluded'])}. Corrections applied: {m['corrections_applied']}.",
             "", "| course | exams | parts | points | exams with grading marks | points from given steps |",
             "|---|---|---|---|---|---|"]
    for k, v in c["by_course"].items():
        lines.append(f"| {k} | {v['exams']} | {v['parts']} | {v['points']:g} | {v['exams_with_marks']} | "
                     f"{v['given_points_share']:.0%} |")
    lines += ["", "## Files", "",
              "- `exams/<course>/<stem>.json`: one exam, schema `src/item_schema.py` (`ExamItems` → `Problem` → `Part` →",
              "  `RubricStep`), plus `release` (exam metadata, models, source PDF hashes) and per part `labels`.",
              "- `parts.jsonl`: one row per part with all labels (no exam text), for filtering and joining.",
              "- `manifest.json`: config, code commit, counts, per-exam hashes and models, excluded exams.", "",
              "## Labels", "",
              "| label | meaning |", "|---|---|",
              "| `rubric_source` | `given`: every rubric step's points are printed in the official solution; `generated`: "
              "the solution has no step marks, the transcribing model split the part's points; `mixed`: both. MC parts are `given`. |",
              "| `given_points` | points of the part covered by given steps (exam level: `given_points_share` in the manifest) |",
              "| `answer_kind` | `choice`, `expression`, `number` (exact-match targets), `equation`, `system`, `none` (grader only) |",
              "| `has_figure` | the part or its problem refers to a figure (`figure_pages` or a `[FIGURE: ...]` description) |",
              "| `year`, `term` | from the VMP semester label (`HS25` → 2025, HS) |",
              "| `heldout` | reserved for contamination control (not set in this version) |", "",
              "## How it was built", "",
              "`python -X utf8 src/build_dataset.py --config configs/dataset_v1.json transcribe`, then `release`.",
              "Stage 1: every PDF page is rendered at the configured dpi and transcribed to Markdown+LaTeX by the vision",
              "model; grading marks are written as `⟦P x⟧`. Stage 2: a structuring model turns each problem into JSON",
              "(fallback chain on invalid output); MC gold answers are overridden by the bold option in the solution",
              "PDF where detectable. A deterministic guard labels all steps of a problem `generated` when its",
              "solution text has no grading marks. Every exam passes `src/validate_items.py --require-source`.",
              "Model outputs are not bit-reproducible: rebuilding from the cached work dir gives this release exactly;",
              "retranscribing gives a comparable one. Human fixes live in the corrections file and are re-applied.", ""]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "dataset_v1.json")
    ap.add_argument("stage", choices=["select", "transcribe", "release"])
    ap.add_argument("--only", nargs="+", help="exam ids (course/stem) to restrict to")
    ap.add_argument("--zip", action="store_true", help="release: also write <release_dir>.zip")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.stage == "select":
        rows = select(cfg)
        for r in rows:
            print(f"{r['exam_id']:45s} {r['semester']:10s} {r['examtype']:9s} {(r['professor'] or '')[:30]:30s} "
                  f"{'DONE' if is_done(cfg, r) else ''}")
        print(f"{len(rows)} exams; by course: {dict(collections.Counter(r['course'] for r in rows))}")
        return 0
    if a.stage == "transcribe":
        return cmd_transcribe(cfg, a.only)
    return cmd_release(cfg, a.zip)


if __name__ == "__main__":
    sys.exit(main())
