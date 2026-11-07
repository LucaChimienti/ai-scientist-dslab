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

- 2026-10-24 — **Benchmark design v1** (agreed by Luca, to be discussed with Joan):
  - *Dataset*: all exams with an official solution (120 of 191 downloaded, 7 courses). Where the
    solution has no step-level point marks, a model generates the point split. Every rubric step
    carries `rubric_source: given | generated`; results can be restricted to `given` (≈ 50–60 exams)
    or to any other label (course, year, language, question type, has-figure). Exams without an
    official solution are not used for now (no model-made gold answers).
  - *Scoring*: MC items by exact match. All other items by a text adaptation of Devos' grader
    (rubric steps, partial credit, his JSON output format), run with an open judge model on the
    Swiss AI endpoint. Exact match on expression/number items runs alongside, not counted, to measure
    the grader's accuracy; the grader also scores the MC items once as a test.
  - *Input modes*: `text` (transcribed items, all models), `text+figures` and `pages`
    (multimodal models only). Same items, answer format and grader in all modes.
  - *Models under test (8)*: Gemma 4 31B, Qwen 3.8 27B, gpt-oss-120b (reasoning low),
    GLM 5.3 Flash (reasoning high), Nemotron 3 Super, DeepSeek V4.1 Flash, Kimi K2.7,
    Apertus 1.5 70B. Multimodal: all except gpt-oss and Nemotron.
  - *Judges*: DeepSeek V4.1 Flash, GLM 5.3, gpt-oss-120b. Each answer is graded by up to two judges,
    never of the same family as the graded model; per-step points are averaged.
    **gpt-oss-120b judges only parts with `rubric_source == "given"`** (revised 2026-10-27): it
    structured 587 of 634 v1 problems and split ~93 % of the `generated` rubric points, so on
    generated/mixed parts it would grade against rubrics it wrote.
    | graded model | given parts | generated / mixed parts |
    |---|---|---|
    | GLM 5.3 Flash | DeepSeek + gpt-oss | DeepSeek only |
    | DeepSeek V4.1 Flash | GLM 5.3 + gpt-oss | GLM 5.3 only |
    | all others (incl. gpt-oss) | DeepSeek + GLM 5.3 | DeepSeek + GLM 5.3 |
    Single-judge parts are flagged in the results. Qwen 3.5 397B was considered as third judge and
    rejected: v0 sweep 119/120 calls failed (timeouts), probe 2026-10-27 ~60–80 s for a 258-token
    judge reply with thinking off, timeout (> 600 s) with thinking on.
    Known limitations: GLM 5.3 and DeepSeek structured 25 problems (~154 generated points);
    gpt-oss-120b as a *tested* model is scored on generated rubrics it wrote itself (dataset-side
    bias; compare its score on `given` parts).
  - Decided 2026-10-27: **max_tokens 32000 for every model** (reasoning + answer, per problem) and
    **Kimi K2.7 stays**. Reason: at 16k, v0 runs were truncated on 30 % (Kimi), 25 % (DeepSeek), 16 %
    (GLM 5.2), 12 % (GLM 5.3) of problems, and a truncated answer scores ~0; Kimi's 43.8 % was mostly
    truncation (59.4 % on its non-truncated problems). Truncation rate is reported per model; the 16k
    v0 runs serve as a budget ablation. Kimi is the `-Code` variant (only one served) and the slowest;
    it runs last. Endpoint check 2026-10-27: all 8 models + judges accept ~8.5k input with max_tokens 32000.
  - Decided 2026-10-29: **grader g1.1**, judges think before scoring (Luca: "let the models think before
    scoring"): DeepSeek V4.1 Flash thinking on, GLM 5.3 thinking on at reasoning effort low (at max effort a third
    of the calls ran out of 32k tokens, 435 s median), gpt-oss unchanged. Test numbers in `docs/grader.md`.
    No hand-checked audit set for now (Luca, 2026-10-28).
  - Open: one Apertus-thinking run? closed reference model on questions only? which DeepSeek
    snapshot (`DeepSeek-V4.1-Flash` vs `-1017`)?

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
