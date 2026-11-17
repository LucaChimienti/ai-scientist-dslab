"""Download exams (and official solutions, where present) from the VMP exam collection.

Site: https://exams.vmp.ethz.ch (VSETH "Community Solutions" platform).
Auth: a logged-in browser session cookie, read from `.env` as VMP_COOKIE.
      The cookie is never printed or logged. See docs/vmp-download.md.

Usage (from the repo root):
  python src/vmp_download.py --list                      # public: tally categories
  python src/vmp_download.py --catalogue                 # build data/raw/vmp/catalogue.json
  python src/vmp_download.py --download --slugs PhysikI PhysikII
  python src/vmp_download.py --download --all-physics    # every category matched by --physics-regex
  python src/vmp_download.py --download --slugs PhysikI --dry-run

Output layout (all git-ignored):
  data/raw/vmp/catalogue.json                 all exams of the selected categories, with metadata
  data/raw/vmp/<slug>/<filename>.pdf          exam PDF
  data/raw/vmp/<slug>/<filename>.solution.pdf official solution PDF (if the site has one)
  data/raw/vmp/<slug>/<filename>.json         per-exam metadata as returned by the API
  data/raw/vmp/manifest.jsonl                 one line per downloaded file (sha256, size, time)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

BASE = "https://exams.vmp.ethz.ch"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "vmp"
DEFAULT_PHYSICS_REGEX = (
    r"phys|quanten|quantum|mechanik|mechanics|elektro|electro|thermo|optic|relativ|field ?theory|"
    r"particle|teilchen|kern|nuclear|solid|festk|statistical|astro|plasma|laser|"
    r"mathematische methoden|cosmolog|condensed|superconduct|photon|atom"
)
SLEEP_SECONDS = 0.5  # be polite to a student-run server


class Client:
    def __init__(self, cookie: str | None):
        self.s = requests.Session()
        self.s.headers["User-Agent"] = "dslab-dphys-exam-collector/0.1 (ETH DSL project 23)"
        if cookie:
            self.s.headers["Cookie"] = cookie

    def api(self, path: str):
        r = self.s.get(BASE + path, timeout=60)
        if r.status_code == 401:
            raise SystemExit(
                f"401 Unauthorized on {path}. The VMP_COOKIE in .env is missing or expired. "
                "Log in again in Chrome and refresh the cookie (see docs/vmp-download.md)."
            )
        r.raise_for_status()
        data = r.json()
        return data.get("value", data)

    def fetch_pdf(self, path: str) -> bytes:
        """Endpoints under /api/exam/pdf/ return {"value": <signed url>}; fetch that url."""
        url = self.api(path)
        if not isinstance(url, str):
            raise RuntimeError(f"Unexpected response for {path}: {type(url).__name__}")
        if url.startswith("/"):
            url = BASE + url
        r = self.s.get(url, timeout=120)
        r.raise_for_status()
        if not r.content.startswith(b"%PDF"):
            raise RuntimeError(f"Response for {path} is not a PDF ({r.headers.get('content-type')})")
        return r.content


def load_cookie() -> str | None:
    load_dotenv(ROOT / ".env")
    c = os.getenv("VMP_COOKIE", "").strip().strip('"').strip("'")
    return c or None


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def select_categories(cats: list[dict], slugs: list[str], regex: str | None) -> list[dict]:
    if slugs:
        by_slug = {c["slug"]: c for c in cats}
        missing = [s for s in slugs if s not in by_slug]
        if missing:
            raise SystemExit(f"Unknown category slug(s): {missing}. Use --list to see slugs.")
        return [by_slug[s] for s in slugs]
    pat = re.compile(regex, re.I)
    return [c for c in cats if pat.search(c["displayname"]) or pat.search(c["slug"])]


def cmd_list(cli: Client, regex: str) -> None:
    cats = cli.api("/api/category/listwithmeta/")
    sel = select_categories(cats, [], regex)
    print(f"{len(cats)} categories, {sum(c['examcountpublic'] for c in cats)} public exams on the site")
    print(f"{len(sel)} categories match the physics regex, {sum(c['examcountpublic'] for c in sel)} exams:\n")
    for c in sorted(sel, key=lambda c: -c["examcountpublic"]):
        print(f"  {c['examcountpublic']:3d} exams  {c['examcountanswered']:3d} answered  {c['slug']:40s} {c['displayname']}")


def build_catalogue(cli: Client, cats: list[dict]) -> list[dict]:
    rows = []
    for c in cats:
        exams = cli.api(f"/api/category/listexams/{c['slug']}/")
        time.sleep(SLEEP_SECONDS)
        for e in exams:
            e = dict(e)
            e["category_slug"] = c["slug"]
            e["category_displayname"] = c["displayname"]
            rows.append(e)
        print(f"  {c['slug']:40s} {len(exams):3d} exams", file=sys.stderr)
    return rows


def cmd_catalogue(cli: Client, cats: list[dict]) -> list[dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = build_catalogue(cli, cats)
    path = OUT / "catalogue.json"
    # Merge with what is already catalogued: rows of the selected categories are refreshed,
    # rows of other categories are kept.
    merged: dict[str, dict] = {}
    if path.exists():
        selected = {c["slug"] for c in cats}
        for r in json.load(path.open(encoding="utf-8"))["exams"]:
            if r["category_slug"] not in selected:
                merged[r["filename"]] = r
    for r in rows:
        merged[r["filename"]] = r
    all_rows = sorted(merged.values(), key=lambda r: (r["category_slug"], r["displayname"]))
    path.write_text(json.dumps({"fetched_at_utc": datetime.now(timezone.utc).isoformat(), "exams": all_rows},
                               indent=1, ensure_ascii=False), encoding="utf-8")
    keys = sorted({k for r in rows for k in r})
    print(f"\nWrote {path}: {len(rows)} exams fetched now, {len(all_rows)} in total. Fields: {', '.join(keys)}")
    return rows


def cmd_download(cli: Client, rows: list[dict], dry_run: bool) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = OUT / "manifest.jsonl"
    n_new = n_skip = n_fail = 0
    for e in rows:
        slug, fn = e["category_slug"], e["filename"]
        stem = Path(fn).stem
        d = OUT / slug
        targets = [(f"/api/exam/pdf/exam/{fn}/", d / f"{stem}.pdf", "exam")]
        if e.get("has_solution"):
            targets.append((f"/api/exam/pdf/solution/{fn}/", d / f"{stem}.solution.pdf", "solution"))
        meta_path = d / f"{stem}.json"
        for api_path, dest, kind in targets:
            if dest.exists():
                n_skip += 1
                continue
            if dry_run:
                print(f"would download {kind:8s} -> {dest.relative_to(ROOT)}")
                n_new += 1
                continue
            try:
                blob = cli.fetch_pdf(api_path)
            except SystemExit:
                raise
            except Exception as exc:  # keep going; record the failure
                n_fail += 1
                print(f"FAILED {kind} {slug}/{fn}: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            d.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(blob)
            with manifest.open("a", encoding="utf-8") as m:
                m.write(json.dumps({"category": slug, "filename": fn, "kind": kind,
                                    "path": str(dest.relative_to(ROOT)), "bytes": len(blob),
                                    "sha256": sha256(blob),
                                    "downloaded_at_utc": datetime.now(timezone.utc).isoformat()}) + "\n")
            n_new += 1
            print(f"ok {kind:8s} {slug}/{fn} ({len(blob)//1024} KB)")
            time.sleep(SLEEP_SECONDS)
        if not dry_run and not meta_path.exists():
            d.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(json.dumps(e, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\ndone: {n_new} {'planned' if dry_run else 'downloaded'}, {n_skip} already present, {n_fail} failed")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="tally categories (no login needed)")
    p.add_argument("--catalogue", action="store_true", help="fetch exam lists of selected categories")
    p.add_argument("--download", action="store_true", help="download PDFs of selected categories")
    p.add_argument("--slugs", nargs="*", default=[], help="category slugs to select")
    p.add_argument("--all-physics", action="store_true", help="select every category matching --physics-regex")
    p.add_argument("--physics-regex", default=DEFAULT_PHYSICS_REGEX)
    p.add_argument("--dry-run", action="store_true", help="with --download: only print what would be fetched")
    p.add_argument("--skip-transcripts", action="store_true",
                   help="with --download: skip oral-exam protocols (examtype Transcripts)")
    a = p.parse_args(argv)
    if not (a.list or a.catalogue or a.download):
        p.error("choose --list, --catalogue and/or --download")

    cookie = load_cookie()
    cli = Client(cookie)
    if a.list:
        cmd_list(cli, a.physics_regex)
        if not (a.catalogue or a.download):
            return 0
    if not cookie:
        raise SystemExit("VMP_COOKIE not set in .env; needed for --catalogue/--download (see docs/vmp-download.md)")
    if not a.slugs and not a.all_physics:
        p.error("--catalogue/--download need --slugs ... or --all-physics")

    cats = select_categories(cli.api("/api/category/listwithmeta/"), a.slugs,
                             a.physics_regex if a.all_physics else None)
    print(f"selected {len(cats)} categories: {', '.join(c['slug'] for c in cats)}", file=sys.stderr)
    rows = cmd_catalogue(cli, cats) if (a.catalogue or a.download) else []
    if a.download:
        if a.skip_transcripts:
            rows = [r for r in rows if r.get("examtype") != "Transcripts"]
        cmd_download(cli, rows, a.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
