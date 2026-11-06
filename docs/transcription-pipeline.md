# Transcription pipeline: exam PDF + solution PDF → machine-readable items

Status 2026-10-17: works end to end on Physik I HS25 (Ensslin, `wq2npp8i`): 5 problems,
44 parts, 60 points, validator passes. Code in `src/`, outputs in `data/items/` (git-ignored).

## Files
| File | Role |
|---|---|
| `src/swissai.py` | OpenAI-compatible client for the Swiss AI endpoint. Throttle (14 req/min; endpoint limit is 15), retry honouring "Retry after N", `thinking=False` switch. Never prints the key. |
| `src/item_schema.py` | Pydantic schema: `ExamItems` → `Problem` → `Part` → `RubricStep`, `GoldAnswer`. Source of truth for the item format. |
| `src/transcribe_exam.py` | Stage 1: render pages (130 dpi) → Gemma 4 31B transcribes each page to Markdown+LaTeX (cached per page). Stage 2: split transcripts at "Aufgabe N" headings → GLM 5.3 (thinking off) structures one Problem per call, in parallel → merged `items.json`. MC gold answers are then overridden by `pdf_mc_answers.py`. Writes `provenance.json`. |
| `src/pdf_mc_answers.py` | Deterministic MC gold answers: the correct option is typeset bold (CMBX fonts) in the official solution; read from PDF font metadata, no model. 20/20 on the test exam, where Gemma had tagged 6 and GLM guessed 3 wrong. |
| `src/validate_items.py` | Hard checks: part points = problem points = total; rubric points = part points; MC gold ∈ options; expression gold parses (math-verify). Soft warnings. Writes `validation.json`. |

Run:
```bash
python -X utf8 src/transcribe_exam.py --course PhysikI --exam wq2npp8i --workers 3
python -X utf8 src/validate_items.py data/items/PhysikI/wq2npp8i/items.json
```
(`-X utf8` needed on Windows for console output of umlauts/Greek.)

## Output layout per exam (`data/items/<course>/<stem>/`)
`pages/*.png`, `pages_md/*.md` (per-page cache), `exam.md`, `solution.md`, `problem_N.json`
(per-problem cache), `items.json`, `provenance.json` (hashes, models, prompt version, token
usage), `validation.json`.

## Findings on the test exam
- Points: 20 MC (1 pt each) + 23 free-response parts with a closed-form gold answer + 1
  qualitative (sketch). ⇒ ~98 % of points have an exact-match target on this exam.
- Cost/time: stage 1 ≈ 36 page calls (≈ 10 s each, rate-limited to 14/min ⇒ ~3 min);
  stage 2 ≈ 6 calls, 25–160 s each. Whole exam ≈ 10 min wall clock.
- Rate limit: 15 requests/min per key on the endpoint. Parallelism beyond ~3 is pointless.
- Thinking models: GLM 5.3 with thinking on spends the full `max_tokens` on hidden
  reasoning and returns empty content. Always pass `thinking=False` for structuring/judging,
  or use non-thinking models.
- **GLM 5.3 elides long verbatim text with "..."** (Aufgabe 3, 5 attempts in a row, despite
  explicit instructions). The schema now rejects placeholders and the structuring step falls
  back along `STRUCTURE_CHAIN` = GLM 5.3 → Qwen 3.5 397B → gpt-oss-120b (2 attempts each).
  Qwen 3.5 produced the valid Aufgabe 3. Pydantic validators (points sums, no "=" in
  expression gold, no placeholders) feed errors back to the model, so most fixes are automatic.

## Known fidelity issues (to address before scaling)
1. **Vision transcription slips** (Gemma 4 31B at 130 dpi): occasional garbled words
   ("StoffSoffennige", "umożliwlich"), a wrong symbol ("ω > S" for "ω > 0"), and one
   **wrong exponent** in a solution formula (r_S³ instead of r_S²). Words are harmless for
   the benchmark; a wrong exponent in a rubric step or gold answer is not.
   Mitigations to try: higher dpi (200), a second transcription with another vision model
   (Qwen 3.8 27B / Kimi K2.7) and a diff-based consistency check, or asking the structuring
   model to flag formulas that are inconsistent with the derivation.
2. **Page-4 repetition loop**: a table-only page made Gemma emit 6000 tokens of "same same".
   Guard: detect repetition and retry with lower `max_tokens`; for identical exam/solution
   pages reuse the exam transcript.
3. **math-verify lowercases symbols**: `m` and `M` (and `R`/`r_S`) collide in equivalence
   checks. Acceptable for now; revisit (case-preserving parser) before using it as a hard
   scorer.
4. **figure_pages** sometimes refer to solution-PDF page numbers. Compute from the exam PDF
   instead (pages with images) in a later version.
5. **Semester metadata**: VMP `displayname` (FS26) disagrees with the exam cover (HS25,
   dated 18.08.2026). Trust the cover; keep both.
6. Reference solutions for some parts came out short (model summarised). Check whether to
   store the solution text per part verbatim from `solution.md` by span instead.

## Second exam: Dissertori 2007 (`60x4y4xe`) — different style, validator OK
- Style: no MC; 6 free-response problems; points per sub-question printed "(4 Punkte)";
  solution has **red** inline marks "(1)", "(1/2)" next to black equation numbers "(3)".
- Prompt t1.0 wrote both as `\eqno(1)` and lost a mark. Prompt **t1.1** asks the vision model to
  write grading marks as `⟦P 1⟧`, `⟦P 1/2⟧` (it sees the red colour): 60 marks recovered,
  52.5 of 60 points traceable to individual marks; the structuring step reconciles the rest.
- Result: 20 parts = 5 expression + 4 number + 7 equation/system + 4 qualitative. Numeric
  answers (Doppler, carousel, Diesel efficiency) appear here, unlike the 2026 exam.
- Schema additions driven by this exam: gold kinds `equation` and `system` (equations of
  motion; x_1(t) and x_2(t) asked together), `equation`-without-`=` coerced to `expression`,
  wrapper-unwrapping of model JSON.
- Model reliability: GLM 5.3 failed the first attempt on problems 4–6 (truncated/wrapped
  JSON, mislabelled kinds); Qwen 3.5 397B fixed each within 1–2 attempts but is slow
  (3–5 min per problem). `STRUCTURE_CHAIN` now starts with Qwen 3.5.
- Both exams: ~10–20 min wall clock each, dominated by the 15 req/min limit and Qwen speed.

## Batch run 1 (night of 2026-10-17/18): 30 exams, Physik I–III, 2018–2026 — 3/30 OK
`src/batch_transcribe.py` selects the most recent written exams with official solution,
runs each exam in a subprocess, skips validated ones, logs to `data/items/batch_log.jsonl`.
Failures and fixes:
- **17 exams: problem splitter.** Only Ensslin/Dissertori write "Aufgabe N:". Grange:
  "# 2 Planetenformation (9 Punkte)"; Wallny/Kirch: "# 1 Multiple-Choice (9 Punkte)"; Chu
  (English Physik III): "**O2 Littrow laser**", "**S1 ...**". Replaced the regex by a
  **model-generated table of contents** (verbatim heading lines, cut by string search,
  cached as `toc_exam.json` / `toc_solution.json`; regex fallback). Verified on Grange HS20.
- **8 exams: endpoint errors** (connection errors, timeouts, one 500) exhausting 6 retries,
  all in one night window. Page cache makes reruns cheap. Vision call timeout now 240 s.
- Keller Physik III HS19 passed unchanged (42 parts, 0 errors).

Structuring model speed (one 11-point problem, ~4.4k input tokens, valid output):
| model | time | notes |
|---|---|---|
| gpt-oss-120b (reasoning_effort low) | 25 s | valid first attempt → **primary** |
| GLM 5.3 (thinking off) | ~10–60 s | fast, but elides long text / wraps JSON |
| Qwen 3.5 397B (thinking off) | 5–10 min | reliable but too slow; last resort |
`STRUCTURE_CHAIN` = gpt-oss-120b → GLM 5.3 → Qwen 3.5.

## Batch run 2 (2026-10-18): 31/31 exams validated — dataset v0
After the splitter and model-chain fixes, plus three schema generalisations found on the
Physik III exams (Chu/Johnson/Keller):
- **choice exams**: "answer exactly two questions per section" → `selection_rule` field;
  the validator then requires problems sum ≥ `total_points` instead of equality.
- **sectioned numbering** (O1/S1/Q1, "Problem 1" twice): TOC ids must be unique (validator
  with retry), `problem_id` is taken from the TOC, duplicate part ids get the problem prefix.
- **MC variants**: roman-numeral option keys (i–iv), multi-select ("i,iv"); option keys and
  gold letters normalised to upper case; numeric gold answers may be LaTeX (`1.5\times10^6`, `1/4`).

| | exams | parts | MC | expression | number | equation/system | qualitative |
|---|---|---|---|---|---|---|---|
| Physik I | 10 | | | | | | |
| Physik II | 12 | | | | | | |
| Physik III | 9 | | | | | | |
| **total** | **31** | **1163** | 311 | 428 | 88 | 211 | 125 |

So 827 of 1163 items (71 %) have an exact-match target (MC, expression, number); 211 are
equations/systems (symbolic check possible with care); 125 are judge-only.
Typical cost per exam once pages are cached: 1.5–6 min (gpt-oss-120b structuring).
Remaining known issue: vision transcription slips in formulas (see above) are not caught
when they keep point sums consistent; a two-model consistency check is still open.

## Prompt t1.2 and dataset v1 (2026-10-24)
Dataset v1 (`src/build_dataset.py`, `docs/dataset.md`) retranscribes all 120 exams with official
solutions. Changes to this pipeline: rubric steps carry `source` (given/generated) with a
deterministic guard (`step_marks`, `enforce_rubric_source`); unmarked parts get a model-generated step
split instead of one result step; exam and solution problems are paired by title + points
(`align_solutions`), which fixed ~55 v0 parts in 3 Physik II exams that had been structured against
another problem's solution; the Gemma "wordS word" stutter is cleaned (`clean_transcript`); the TOC
skips translated duplicates (bilingual Physik III exams), and the validator flags an exam transcribed
twice. `--out-root` puts the work dir elsewhere (v1: `data/dataset/work/`).

## Next steps
- Run on a second exam from another professor/era (e.g. Dissertori 2007, `60x4y4xe`) to
  see how general the heading/point-mark conventions are.
- Add a repetition guard and a two-model consistency check for formulas.
- Then: answering prompt + MC exact-match sweep (see `docs/exam-structure.md` §5).
