# Dataset build: from VMP PDFs to a frozen, labelled release

Status 2026-10-25: **dataset v1 built** (`data/dataset/v1/`, `data/dataset/v1.zip`, git-ignored).
Design agreed in `docs/decisions.md` (2026-10-24).

## v1 result (2026-10-25)
94 of 120 exams valid: 2819 parts, 6694.5 points, 1993–2026, all 7 courses (Physik I 25, Physik II 23,
Physik III 15, Allgemeine Mechanik 9, MMP I 9, Elektrodynamik 8, QM I 5). Parts by rubric source:
given 1333, generated 1369, mixed 117; 42 % of all points come from given (official) rubric steps.
Answer kinds: choice 531, expression 969, number 192, equation 138, system 455, none 534.
30 of the 31 v0 exams are in v1 (missing: Physik III FS19 `cv5arst3`, see below).

Excluded (26, listed with reasons in `manifest.json`):
- 16 exams print **no points at all** (mostly old Physik I / MMP / Elektrodynamik exams, 1998–2021;
  some MMP exams print points only for the true/false block). They cannot be scored in points.
- 10 exams fail validation on every attempt and model: solution PDF that does not match the exam
  (Physik I HS16 `njvubrqn`), point totals inconsistent in the source (MMP HS17 `n4yzyowd`: 18
  true/false statements à 1 point under a 17-point heading), sectioned/grouped point layouts the models
  do not resolve (QM I HS20 `g0yjj43f`, AM HS02/HS14, Physik III FS19), parts whose question is not in
  the exam transcript (Physik II HS16 `iq6ldeu8`, Physik III HS16 `y6t64u97`), structuring failures
  (Physik I HS13, Elektrodynamik FS21). Fixable by hand via the corrections file or a manual transcription.

Checks on the released exams: no failed page, no part whose question is not in the exam transcript,
every exam passes `validate_items.py --require-source`. Stray-letter artifacts remain rare in visible
text (e.g. 3 MC options in the first 64 exams); none found in gold answers.
Note: `has_figure` is true for 69 % of the parts, because `figure_pages` is often set at problem level.

## v2 (frozen 2026-11-14, pending Joan)
40 exams, `configs/dataset_v2.json` (explicit `exams` list; `select` takes exactly those). 26 BSc exams reuse
their v1 transcriptions from `data/dataset/work/` (same prompt t1.2, no new API calls); 14 new 3rd-year and
MSc exams are transcribed with the same pipeline. Selection and rubric rules: `docs/decisions.md` (2026-11-14).

**Released 2026-11-15**: `data/dataset/v2/` + `v2.zip` (no PDFs), 40 exams, 1268 parts, 0 excluded
(`python -X utf8 src/build_dataset.py --config configs/dataset_v2.json release --zip`). Kern/Teilchen FS17
(`lfnwh7pw`) was replaced by Festkörper HS23 `mqk25cuv` (3rd year now QM I 4, Kern/Teilchen 3, Festkörper 3).
Rebuilt the same day with `language` set from the question text (22 German, 18 English exams; the model had
labelled almost all "de") and `exam_id` taken from the config (3 had been rewritten by the model); no content change.
Pipeline fixes made during the v2 run (details in `docs/decisions.md`, 2026-11-14 entry): DeepSeek fallback id
(`-1017`), dotted answer lines removed before rendering + long-run loop check, Clebsch-Gordan reference page
replaced by a fixed description, AMC answer keys read from the filled boxes of the solution PDF
(`pdf_mc_answers.amc_boxes`, `transcribe_exam.apply_amc_answers`) with a deterministic "Question N" split,
points from the solution when the exam prints none (Festkörper HS23 `gdcrhffv`), solution step points rescaled
to the exam's problem total when they disagree (Statistical Physics FS26, Exercise 6, factor 0.758), and three
point values of Kern/Teilchen FS23 corrected from the PDF text layer. Each such exam says so in
`transcription_notes`. Page logs: `data/dataset/v2_*.log`.

## What v1 is
Every written exam (`Exams`, `Old Exams`) with an official solution PDF in the 7 downloaded VMP
courses: 120 exams (Physik I 32, Physik II 24, Mathematische Methoden I 18, Physik III 17,
Allgemeine Mechanik 11, Elektrodynamik 11, Quantenmechanik I 7). All of them are transcribed fresh
with prompt `t1.2`, including the 31 exams of dataset v0 (`data/items/`, kept unchanged because the
evaluation runs so far refer to it).

Every rubric step carries `source`:
- `given`: the step's points are printed next to it in the official solution (grading mark);
- `generated`: the solution has no mark for it; the structuring model split the part's points into
  steps that follow the official solution (method steps + one result step, multiples of 0.5).
MC parts are `given` (official all-or-nothing rule). A deterministic guard in
`transcribe_exam.py` (`enforce_rubric_source`) overrides the model: if a problem's solution text
contains no grading marks at all, every free-response step of that problem is `generated`. The
mark counter (`step_marks`) separated the 31 v0 solutions without error (0 marks on the 8 unmarked
ones, ≥ 18 on the others).

## Fixes in the transcription made for v1 (found in the pilot, 2026-10-24)
1. **Exam ↔ solution pairing by title, not by number.** The solution PDF often numbers its problems
   differently from the exam (the MC block has no solution section, sections are labelled "S 2",
   "Aufgabe 1", English titles in a German exam). v0 paired them by problem id, so in 3 v0 exams
   (Physik II HS24 `g2y1y1y2`, FS24 `gbciilwu`, HS21 `lbg1lon5`) about 55 parts were structured
   against the solution of a *different* problem (wrong reference solutions, possibly wrong golds).
   `align_solutions` now pairs problems by an order-preserving alignment on heading title similarity
   and points; problems left between two matched ones are paired in order when both sides have equally
   many; an exam problem without a match gets the whole solution. On the 31 v0 tables of contents it
   reproduces every correct v0 pairing and fixes all wrong ones. The pairing is printed and stored in
   `provenance.json` (`stage2.solution_alignment`).
2. **Vision artifact cleanup.** Gemma 4 regularly writes a word, a stray capital S or C, then the word
   again ("gegebenS gegeben", `\nuS \nu`), about 0.3–0.5 times per page, and occasionally a stray
   `{S}` inside `\frac{a}{S}{b}`. `clean_transcript` removes exactly these two patterns when the page
   transcripts are combined (count in `provenance.json`, `stage1.*.cleaned_artifacts`); the page cache
   keeps the raw model output. Other stray letters ("ScheibeC mit") are not caught.
3. **`source` required** in the schema shown to the structuring model (it is optional in
   `item_schema.py` only so that v0 items still load).

Found during the full run (2026-10-24/25); all are guards or consistency checks, no design change:

4. **Blank pages are never sent to the vision model** (`is_blank`: < 0.05 % dark pixels → `[BLANK PAGE]`).
   On blank pages Gemma 4 invented content: once the example problem from its own prompt ("Aufgabe 3:
   Der Weltraumlift", with fake point marks), once a fake "Sektion 1: Mechanik", otherwise junk
   (`C:\Users\S\...`) or "The provided image is blank". 43 blank pages in 19 v1 exams were re-marked and
   those exams restructured; no re-marked page has text in the PDF. v0 contains 6 such pages in 5 exams.
5. **Bilingual exams** (English + German copy of every problem): the TOC lists only the first version;
   the validator rejects an exam whose second half of problems repeats the first.
6. **Heading search** tolerates non-verbatim TOC headings (`∑` vs `\sum`): match on the heading's words.
7. **Problems missing from the exam TOC** but listed in the solution TOC and found in the exam text are
   added (`add_missing_exam_problems`; e.g. "C1 Concept Questions").
8. **Grouping section headings** ("# 3 Quantum" before 3.1, 3.2) are folded into the next problem as
   context instead of becoming empty problems (the model invented parts for them).
9. **Printed problem points are enforced**: if a problem heading prints its points ("(Gesamt 7 Pkt.)",
   "~12\text{P.}"), the structured problem must match, otherwise the mismatch is fed back to the model.
10. **Exam total** (`fix_unprinted_total`, noted in `transcription_notes`): if the reported total is not
    printed on the cover, or is 0 / below the printed problem points with no selection rule (e.g. a
    grading scale "4 ~ 35P, 6 ~ 77P" read as the total), it becomes the sum of the problems. A total of 0
    is replaced only if the exam prints point values (all problem headings, or at least one value per
    problem anywhere, e.g. "[2 Punkte]" on every sub-question).
    Problem points from headings use the heading line plus standalone points lines at the start/end of
    the problem only, never a sub-question line ("**1.MC1 [2 Punkte]** ...").
11. **Exams that print no points at all** (old/sample Physik I exams) cannot be scored in points: they
    are reported and excluded after one attempt.
12. **Structuring fallback chain** gpt-oss-120b → GLM 5.3 → **DeepSeek V4.1 Flash** (was Qwen 3.5, which
    timed out on the endpoint and stalled an exam for an hour).
13. **Vision fallback**: a page on which Gemma 4 loops twice (repetition) is read by Qwen 3.8 27B
    (`VISION_FALLBACK`; the page's model is recorded in `provenance.json`). Before, such pages became
    `[TRANSCRIPTION FAILED]` and their content was lost (e.g. all of a 22-point problem in Elektrodynamik
    FS17). 9 cached failed pages were deleted and re-read. v0 has 4 failed pages.
15. **Questions must come from the exam (leakage guard).** What the answering model sees (question,
    options) must be found in the exam transcript: at least 50 % of its word 4-grams (`unfaithful_parts`).
    Enforced while structuring (fed back to the model) and again by `build_dataset.py` after validation
    (`faithfulness_errors`, recorded in `validation.json`). Found: parts whose question had been built
    from the SOLUTION text (e.g. Allgemeine Mechanik `e47nrdfm` 4a contained the full solution; Physik III
    `y6t64u97` 3.3b–e) and paraphrased questions; 16 v1 exams reset and restructured. **v0 is affected
    too**: e.g. Physik I `0dpd8u5c` 1b has 11 % exam coverage and 86 % solution coverage, i.e. the v0
    evaluation showed the models part of a solution for that item.
14. Points printed in LaTeX or bracket forms are recognised (`[50pt]`, `17 \text{ Punkte}`,
    `\mathbf{18\ Punkte}`, a standalone `**[10 Punkte]**` line at the end of a problem).

## Commands
```bash
python -X utf8 src/build_dataset.py select                 # list the 120 selected exams (DONE marks finished ones)
python -X utf8 src/build_dataset.py transcribe             # resumable; --only PhysikI/wq2npp8i ... to restrict
python -X utf8 src/build_dataset.py release [--zip]        # assemble data/dataset/v1/ (+ .zip for sharing)
```
`--config configs/dataset_v1.json` is the default. The config fixes courses, exam types, prompt
version, dpi, workers, retry count, per-exam timeout and all paths.

## Stages
| stage | what happens | cached in |
|---|---|---|
| select | catalogue → exams with exam PDF + official solution PDF, ordered by course and year | – |
| transcribe | `transcribe_exam.py --out-root data/dataset/work` per exam in a subprocess (timeout), then `validate_items.py --require-source`. Up to `max_attempts`: an endpoint failure reruns (page cache makes this cheap), an invalid result clears the structuring caches (TOC, problems) and restructures. Every attempt is logged. | `data/dataset/work/<course>/<stem>/` (pages, page transcripts, TOC, problems, items.json, provenance.json, validation.json, `transcribe_attempt<n>.log`); `data/dataset/work/build_log.jsonl` |
| release | apply `data/dataset/corrections.jsonl`, re-check every exam, add labels, write the release | `data/dataset/v1/` |

An exam counts as done when its `provenance.json` has the config's prompt version and its
`validation.json` is OK with `require_source`. Exams that stay invalid are listed in the
manifest as excluded; nothing invalid enters the release.

## Release layout (`data/dataset/v1/`, git-ignored, shared privately as a zip)
| file | content |
|---|---|
| `exams/<course>/<stem>.json` | the exam in the v0 JSON format (`ExamItems` → `Problem` → `Part` → `RubricStep`), plus `release` (dataset version, year, term, rubric source, prompt version, models, source PDF hashes) and per part `labels` (`rubric_source`, `has_figure`, `answer_kind`) |
| `parts.jsonl` | one row per part, no exam text: exam_id, course, semester, year, term, professor, language, exam type, problem/part id, type, answer kind, points, rubric steps, `rubric_source` (given/generated/mixed), `given_points`, `has_figure`, `depends_on`, `heldout` (reserved) |
| `manifest.json` | config, code commit (+ whether src/configs had uncommitted changes), counts, per-exam sha256 / models / prompt version / source PDF hashes, excluded exams, corrections applied |
| `DATASHEET.md` | human-readable summary, label definitions, how it was built |

Restricting the evaluation is a filter on `parts.jsonl`, e.g. only given rubrics
(`rubric_source == "given"`), one course, figure-free parts, or a year range. Source PDFs are not
part of the release (Joan has them; `source_pdf_sha256` identifies them).

## Corrections
Human fixes (wrong gold answer, wrong points) go into `data/dataset/corrections.jsonl`, one JSON
object per line: `exam_id`, `part_id` (or null for exam-level fields), `path` (dotted, e.g.
`gold_answer.value`, `rubric.0.points`), `value`, `reason`, `by`, `date`. They are applied on
every release build, never to the cache, so retranscribing or rebuilding never loses a fix. An
exam that no longer validates after a correction is excluded and reported.

## Reproducibility
Model outputs are not bit-reproducible. Rebuilding the release from the cached work dir is exact;
retranscribing from the PDFs gives a comparable dataset. The manifest records everything needed to
audit a release: code commit, config, prompt version, models per exam, PDF hashes.
