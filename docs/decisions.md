# Decisions & open questions log

Format: date — decision / question — status.

## Decisions
- 2026-10-17 — Repo layout with git-ignored `data/`, `external/`, `.env`; CLAUDE.md as
  single source of context for Claude Code sessions. — done

- 2026-10-17 — Toolkit run on native Windows via `core.autocrlf=false` + `fcntl` shim in
  the venv (no WSL distro available). Upstream code untouched. — done
- 2026-10-17 — Intended use of the toolkit: as the *judge* step (open model on Swiss AI
  endpoint scores a model-generated answer PDF against the rubric); the answering step
  is ours to build. — proposed, confirm with Devos

- 2026-10-17 — Exam source: VMP collection via session-cookie script (option 3 of the
  three discussed: browser clicking / in-page JS / cookie script). Data in
  `data/raw/vmp/`, git-ignored. — done

- 2026-10-17 — Community (student-written) answers from VMP are **left out for now**;
  only exam PDFs + official solution PDFs are collected. Revisit if official solutions
  are too few (105 of 191 exams have community answers; endpoints `/api/exam/cuts/` and
  `/api/exam/answersection/`). — decided by Luca

## Open questions (for Check-in #1, Oct 20)
- ~~Rubric source~~ RESOLVED 2026-10-17: official Physik I solutions carry step-level point
  marks ("[0.5 Punkte]", "(1)"), so rubrics can be extracted from them. Verify on other
  courses/professors.
- PDF → text: plain extraction scrambles equations; proposal is vision-model
  transcription to Markdown+LaTeX with human spot-check (see `docs/exam-structure.md` §3).
  Ask Devos whether other teams have a shared transcription tool.
- Exclude "Transcripts" (oral exam protocols) and "Old Exams"? Scope = written exams.
- Does the Swiss AI endpoint support the OpenAI Responses API with `input_file` PDFs
  (what `score_exams.py` needs), or only chat completions? If the latter, is a
  chat-completions adapter in the toolkit welcome (joint repo)?
- Is the plan "model answers → PDF → toolkit scores with open judge" what Devos intends,
  or should scoring be text-based (no PDF round-trip)?
- Which D-PHYS courses/exams to start with? (Suggest: Physics I/II, Mechanics, E&M,
  QM — large courses, many past exams on VMP, mostly derivation-based.)
- Are VMP community solutions acceptable as rubrics, or do we need official ones from
  professors? How to record provenance?
- Language: many D-PHYS exams are in German. Keep original + translation? Score both?
- Handling of figures/sketches in questions (multimodal models vs. text-only).
- Which held-out exams to reserve for contamination control?
- Joint cross-department repo: timeline and interface expectations?
