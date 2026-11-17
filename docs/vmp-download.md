# Downloading D-PHYS exams from the VMP collection

Site: https://exams.vmp.ethz.ch — VSETH "Community Solutions" platform (JSON API, React SPA).
Script: `src/vmp_download.py`. Everything lands in `data/raw/vmp/` (git-ignored).

## Access model (checked 2026-10-17)
- Public without login: `/api/category/listwithmeta/` (209 categories, 1276 public exams).
- Everything else returns 401 without a session: exam lists per category, exam metadata, PDFs.
- Login is a VSETH account (ETH credentials) in the browser; the API then accepts the
  browser's session cookie.
- PDF endpoints (`/api/exam/pdf/exam/<file>/`, `/api/exam/pdf/solution/<file>/`) return
  `{"value": "<signed url>"}`; the PDF bytes come from that URL (second request).

## Getting the cookie into `.env`
1. Log in in Chrome at https://exams.vmp.ethz.ch/ and open any course.
2. F12 → **Network** tab → reload → click a request starting with `api/`.
3. **Headers** → **Request Headers** → copy the whole value of the `Cookie:` line.
4. In the repo root, create `.env` (copy `.env.example`) and set
   `VMP_COOKIE="<pasted value>"` (keep the quotes).
5. Never paste the cookie into chats, issues or commits. It expires; on `401` repeat 1–4.

## Commands (from the repo root, conda env `basic-ML`)
```bash
python src/vmp_download.py --list                                  # public tally, physics regex
python src/vmp_download.py --catalogue --slugs PhysikI PhysikII     # exam lists → catalogue.json
python src/vmp_download.py --download --slugs PhysikI --dry-run     # show what would be fetched
python src/vmp_download.py --download --slugs PhysikI               # fetch exam + solution PDFs
python src/vmp_download.py --download --all-physics                 # every physics-like category
python src/vmp_download.py --download --skip-transcripts --slugs GeneralRelativity   # written exams only, no oral protocols
```
Downloads are resumable (existing files skipped), rate-limited (0.5 s), and recorded in
`data/raw/vmp/manifest.jsonl` with sha256. Per-exam API metadata is saved next to each PDF.

## Candidate first courses (public exam counts)
Physik I (36), Allgemeine Mechanik (36), Physik III (29), Physik II (27),
Mathematische Methoden der Physik I (21), Quantenmechanik I (17), Statistical Physics (16),
Quantum Field Theory I (15), Einführung in Kern- und Teilchenphysik (13), General Relativity (9).

## What we have (2026-10-17, first seven courses)
Catalogue of 191 exams, 120 with an official solution PDF, all viewable, none paywalled.
`examtype` values: Exams 152, Old Exams 19, Transcripts 20 (transcripts = oral-exam
protocols, not written exams — filter them out for the benchmark). `remark` usually holds
the professor; `displayname` the semester (FS/HS + year).

| Course | Exams | Official solution | Years |
|---|---|---|---|
| Physik I | 36 | 32 | FS04–HS25 |
| Physik II | 27 | 24 | FS11–HS24 |
| Physik III | 30 | 17 | ~1998–2025 |
| Allgemeine Mechanik | 36 | 11 | ~1998–2020 |
| Elektrodynamik | 24 | 11 | FS05–HS20 |
| Quantenmechanik I | 17 | 7 | ~2001–HS25 |
| Mathematische Methoden der Physik I | 21 | 18 | ~1998–2020 |

PDF quality (Physik I sample, 68 files): all but one have extractable text (LaTeX-typeset);
one old exam is a scan. Expect German for most, some English. Solutions are 2–25 pages.
**To verify by reading a sample**: whether they are full worked solutions with points per
step, or reference answers only (then the rubric has to be derived; see decisions.md).
All 7 courses downloaded: 310 files, 1 exam not retrievable (403, matches `canView=false`).

## Open points
- Which exams have an *official* solution (`has_solution`) vs only community answers — only
  visible after login; the catalogue step answers this.
- Community answers (per-task, written by students) are not downloaded by the script; they
  live in `/api/exam/cuts/...` and `/api/exam/answersection/...`. Decide later whether to use
  them as fallback rubrics (provenance must be recorded).
- Terms of use: the collection is for students' exam preparation; Devos told us to use these
  collections, data stays private. Mention at Check-in #1 anyway.
