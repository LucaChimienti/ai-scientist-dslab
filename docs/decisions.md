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

- 2026-11-07 — **Shared scoring pipeline v1** (Luca + Joan; replaces the scoring part of benchmark
  design v1 and grader g1.1). Code: `src/baseline_multimodal_harness/` on main.
  - *References*: dataset v1 is published to Joan's harness by `prepare_from_dataset.py` (adapter
    d1): **86 exams**. The 8 exams with a `selection_rule` are dropped for now (students answer only
    a subset, so a percentage over all items would be wrong). Only rubric steps printed in the
    official solution (`given`) are kept; the dataset's `generated` splits are not used.
  - *Rubrics*: each judge derives the partial credit for parts without (complete) given steps
    (Joan's per-judge derivation), so no judge grades against a split another model wrote.
    gpt-oss-120b is no longer a judge. Derivation run 2026-11-07, 172 rubrics (86 exams × 2 judges):
    per judge 84 derived + 2 with nothing to derive; one time-limit fallback each; invalid output
    (step sums, IDs, order) is sent back with the validation error, at most 2 corrections:
    GLM 5.3 needed 6, DeepSeek 0. Request time median / max: GLM 5.3 93 / 250 s, DeepSeek 166 / 338 s.
  - *Judges*: GLM 5.3 (reasoning low) and DeepSeek V4.1 Flash 1017 (max) grade every item, MC
    included. Exam score = mean of the two percentages; exams where they differ by > 10 points are
    flagged. A judge may share a family with the graded model (GLM 5.3 Flash, DeepSeek): both judges
    are reported separately and the report says so.
  - *Granularity*: one judge request per problem, carrying only that problem's rubric entries (plus
    the earlier ones they depend on) and the matching candidate answers; both judges in parallel,
    up to 4 problems each. Rate-limit / 5xx errors are retried after 30, 60, 120, 240 s; invalid
    grades get up to 2 corrections. Whole-exam requests remain available (`--judge-whole-exam`).
  - *Answer format* (all harnesses, multimodal = Joan, text = Luca): one `answers.json` per exam;
    MC answers are lowercase option labels as printed, comma-separated for several options, scored
    only with the exact official set (any exam). The local exact MC check is a diagnostic only.
    Later: exact-match MC score in parallel to check the judges, and judge validation.
  - *Frozen inputs*: references, both rubrics and page renders are zipped by `export_benchmark.py`
    (`data/benchmark_export.zip`, 86 exams) and shared privately with Joan; transcription and
    derivation are not rerun.
  - *Pilot* (5 exams, GLM 5.3 Flash on page images): 4 of 5 exams scored end to end (mean of judges
    94.4 / 91.1 / 99.2 / 91.4 %; judges differ by 0–6.3 points, none flagged). 33 problem requests
    per judge: median / max GLM 5.3 13 / 57 s, DeepSeek 34 / 496 s. Before the retry fix, 13 requests
    hit HTTP 429 and 5 GLM grades had a stray field; after it, one correction and no failures.
    PhysikI/f93frali (16 pages) was not answered: GLM 5.3 Flash at high reasoning exceeded the
    880 s request limit on all attempts (a harness setting, not the scoring).
  - Findings: Gemma 4 31B (`CSCS-Inference`) returned empty or unrelated answers on page images
    (re-probe before use). Page-image harnesses invent item IDs (`1.1a` for `1a`), so the local MC
    check misses them while the judges match by content; harnesses that should be exact-match
    checkable need the dataset IDs. Windows needs `LongPathsEnabled` (run paths > 260 characters).
  - Decided 2026-11-07 (Luca): **answer one problem per request** in every harness ("we answer problem
    by problem"), as the v0 text runner did. Reason: whole-exam answering (all pages in one request)
    did not fit the endpoint: GLM 5.3 Flash never finished PhysikI/f93frali (16 pages) within ~900 s at
    high or low effort, and Mistral Small 3.2 got HTTP 400 on PhysikIII/807nu3no (38 page images).
    `per_problem.py`: each request shows one problem and lists its part IDs and types; answers must use
    exactly those IDs (so exact matching works). 429/5xx retried after 30–240 s, other failures up to 3
    attempts; a problem that still fails is left unanswered and scores 0, so a batch always gets a score.
    Page map `problem_pages.json` per exam (from the dataset's page-marked transcript and TOC headings;
    563/563 problems located, median 2 pages + cover + figure pages). `--whole-exam-answers` keeps the
    original baseline.
  - Decided 2026-11-07 (Luca): **text-only and text+figures inputs** through the same per-problem
    harness (`run_benchmark.py --input text | text+figures`, default `pages`): same answer format,
    instructions, checks and judges, so the three modes differ only by input. The problem text is the
    dataset v1 transcription (question side only) stored in the page map (version m2). Text-only models
    added to the registry: GLM 5.2, Nemotron 3 Super, gpt-oss-120b. The v0 runner `src/answer_exams.py`
    (short final answers for exact matching) stays for the v0 results only, since the judges need
    worked answers.
  - Decided 2026-11-07 (Luca): **judge-free MC baseline**. Every graded exam and batch also reports the
    MC score by exact match (`mc_exact_match`), each judge's MC points and per-item agreement with it,
    and a second score with MC by exact match and free response by the judges (`percentage_mc_exact`).
    The main score stays judges-only. Covers MC only (~19 % of v1 parts); free-response grading still
    needs its own validation.
  - Per-problem pilot (GLM 5.3 Flash, page images, default high effort; stopped by Luca after 3 exams
    since the remaining 2 had passed the same steps before): PhysikII/2uzq4bhp 95.0 % (8/8 problems),
    PhysikIII/807nu3no 88.1 % (14/14, the 38-page exam), PhysikI/f93frali 81.3 % (4/5 problems; Aufgabe
    4 hit the token cap, then the time limit twice, and scored 0). Judges within 0.9 points on all three.
    Exact match on 2uzq4bhp: 8/10 MC points, both judges agree on 10/10 items. Smoke tests on
    PhysikIII/bzidfxle completed with a final batch score: `--input text` with gpt-oss-120b (low) 97.0 %,
    `--input text+figures` with Mistral Small 3.2 69.5 %.

- 2026-11-09 — **Text-only evaluation v1 done** (`run_benchmark.py --input text`, 86 exams, 563 problems,
  2515 parts; four batches in parallel 2026-11-07 23:11 to 2026-11-09 04:00). Local table:
  `data/results/text_v1/results.md`; batch summaries under `data/mulidmodal_hanress_benchmark/<model>__text/`.

  | Model | Score | DeepSeek / GLM judge | Strict | MC exact match | Unanswered | Fallbacks |
  |---|---|---|---|---|---|---|
  | Qwen 3.8 27B (thinking default) | 90.10 % | 91.42 / 88.79 % | 86.19 % | 74.8 % | 1 | 29 (5.2 %) |
  | GLM 5.3 Flash (high) | 89.56 % | 90.79 / 88.34 % | 88.44 % | 70.1 % | 1 | 10 (1.8 %) |
  | DeepSeek V4.1 Flash (default 50) | 89.22 % | 91.21 / 87.23 % | 81.89 % | 66.7 % | 7 | 51 (9.1 %) |
  | Apertus 1.5 70B (no thinking) | 27.42 % | 28.80 / 26.05 % | 27.42 % | 39.7 % | 6 | none (no effort control) |

  - Judges vs exact match on the 531 MC parts: both judges award exactly the exact-match points on
    99.1–100 % of items for every model (judge validation for MC). The DeepSeek judge scores every model
    2.5–4 points above the GLM judge; for DeepSeek itself the gap is ~1.5 points larger (possible mild
    self-preference, report it). No sign of GLM-judge self-preference for GLM 5.3 Flash.
  - Model failures (scored 0, as designed): Apertus loops (60–120k repeated characters) until the
    CSCS-Inference deployment closes the stream at ~300 s; the reasoning models sometimes reason past
    900 s or 65536 tokens even at low effort, mostly on very large problems (e.g. PhysikI/f93frali
    Aufgabe 1, 20 parts). Harness idea: split very large problems into groups of parts.
  - The CSCS-Inference deployments close streams at ~300 s: relevant for slow thinkers there (Kimi,
    GLM 5.2, Apertus-thinking).
  - Operational fixes made during the runs, none of which changes how answers are scored (commits
    aff3fbb … 3c944a3): judge retries on read timeouts, dropped connections, streams closed without a
    finish reason, generic server stream errors and one retry after a judge time limit; rate limits
    retried for ~25 min with ±25 % jitter; quick connection failures wait instead of using attempts;
    answer entries with extra fields or keyed by ID are normalised instead of rejected; numbered attempt
    folders; `--exam-workers` runs several exams of a batch at once. Exams hit by harness or endpoint
    failures were reset and redone (recorded under `repairs` in the batch summary; superseded files kept);
    no problem lost to infrastructure remained.

- 2026-11-14 — **Dataset v2: 40 exams with MSc** (Luca with Devos; frozen for now, to be confirmed with Joan).
  Config `configs/dataset_v2.json` (explicit exam list), release to `data/dataset/v2/`.
  - *Why*: the 86 v1 exams are all BSc, 56 % first-year (Physik I/II), all German; the three strong text
    models score ~90 %. Aim: ~40 exams over all study years plus MSc, cheaper harness experiments.
  - *Composition*: BSc 1st year 10 (Physik I 5, Physik II 5), 2nd year 12 (Physik III, Allgemeine Mechanik,
    Mathematische Methoden I, Elektrodynamik 3 each), 3rd year 10 (QM I 4, Kern- und Teilchenphysik 3,
    Festkörperphysik 2), MSc 8 (General Relativity 4, Quantum Optics 2, QFT I 1, Statistical
    Physics 1). About 27 German, 13 English exams; 12 from 2023–2026.
  - *BSc selection* (26 of the 86 v1 exams, transcriptions reused unchanged): (1) drop the 25 exams with a
    suspect MC answer key (all three strong text v1 models give the same non-official answer on at least
    one MC item; 56 items; likely transcription or answer-key errors, e.g. option labels 1–4 vs a–d); stated
    as a pre-selection rule, it also removes some hard but correct items (limitation); (2) skip Old Exams and
    practice exams; (3) per course prefer a high share of printed rubric points, then professor coverage,
    then recency. Split 5/5/3/3/3/3/4 chosen by Luca.
  - *MSc / 3rd year*: VMP catalogue of all 76 physics categories (2026-11-14): most MSc courses are examined
    orally (only transcripts). Only 8 MSc written exams have an official solution, all taken. 3rd-year exams
    chosen from Kern- und Teilchenphysik (6 usable; 4 taken), Festkörperphysik (3; 2 taken); the Dissertori FS16
    scan (no text layer) is excluded. Written exams without official solution were downloaded but are not
    used (no model-made gold answers). Spares: Kern/Teilchen `50gtop7x`, Festkörper `mqk25cuv`.
  - *Rubrics* (Luca): **model-derived point splits are accepted** where the exam prints none, including
    sub-problem maxima when only problem totals are printed (GR HS19/FS20, Kern/Teilchen FS21); several
    judges each derive their own and the average dampens one model's bias. Consistent with the v1 adapter:
    part maxima come from the dataset (printed, or split by the transcribing model when only problem totals
    are printed); step splits without printed points are derived by each judge. No adapter change needed.
  - *QM II FS26* (`nuxv1knl`) **swapped for Kern/Teilchen FS22** (`txo1vhcm`, Soter): its only PDF is the
    official solution (same file uploaded as exam and solution), so `pages` / `text+figures` would show the
    worked solution; dropping it keeps all three input modes on the same 40 exams.
  - *Figure descriptions* (found 2026-11-14 in v1): page transcripts carry one-sentence `[FIGURE: …]` lines,
    but structuring often drops them from the item text that text mode sends. Of 470 v1 problems with
    figure pages, 181 keep a description, up to 161 lost one that exists in `exam.md`, 128 have none.
    The text v1 results are therefore "text with partial figure descriptions" (report it). Decision (Luca):
    for v2, re-attach the existing descriptions from `exam.md` to each problem deterministically (no new
    vision pass).
    Implemented 2026-11-14 in the adapter (d4, page map m3): `figure_descriptions` = the `[FIGURE: ...]` lines
    of `exam.md` between the problem's heading and the next one that the item text does not already hold;
    text mode prints them after the context and refuses older maps. On the 94 v1 exams: of 412 problems with
    figure pages, 167 already had a description, 145 gain one, 100 still have none; all headings found.
  - Decided (Luca): **`text+figures` input mode dropped** (code, CLI and README); modes are `pages` and `text`.
  - *Transcription fixes during the v2 run* (2026-11-14): (1) the structuring last resort
    `DeepSeek-V4.1-Flash` now returns 503 "No provider found" on the endpoint; switched to
    `DeepSeek-V4.1-Flash-1017` (one exam had failed on it). (2) The Kern/Teilchen MC exams (and Quantum
    Optics) print dotted answer lines; Gemma and Qwen copy the dots until `max_tokens` and drop the next
    question (Kern/Teilchen FS21 lost 6 of 18 MC questions: problems summed to 75.5 of 90.5 points), and the
    loop detector missed it (one dot run is one "word"). `render_pages` now removes dot-only text spans
    before rendering (`drop_dot_leaders`; text only, nothing painted, no other word lost on any of the 105
    affected pages, all in new exams) and `looks_degenerate` flags any run of 200 identical characters.
    (3) Page 3 of all 4 Kern/Teilchen exams is the PDG Clebsch-Gordan table (1246 words of coefficients);
    Gemma loops on it and a model-read table would carry unverifiable numbers, so it is replaced by one
    fixed `[FIGURE: ...]` line that names the table and says it was not transcribed.
    (4) *Kern/Teilchen answer keys*: the four exams are auto-multiple-choice (AMC) sheets whose solution fills
    the correct boxes black; Gemma misreads them (no tick or, silently, a wrong one). `pdf_mc_answers.amc_boxes`
    reads the filled boxes from the PDF vector graphics (no model); checked on FS21/FS22/FS23: every MC
    question has the same number of boxes in exam and solution, at least one filled, and the option texts
    match pairwise (overlap 1.0). The structuring prompt gets the key as option positions (open models only)
    and `apply_amc_answers` sets it after structuring, matching options by text (else printed order); the
    "ambiguous" complaint box is removed from the options. FS17 (`lfnwh7pw`) does not line up (its solution
    is laid out differently) and is **replaced by Festkörper HS23 `mqk25cuv`** (Luca, 2026-11-14).
    (5) *Points only in the solution* (Luca: yes): when the exam prints no points but the official solution
    does (Festkörper HS23 `gdcrhffv`), part points and the total come from the solution, with a note.
    (6) *Solution and exam point scales differ* (Statistical Physics FS26: solution steps sum to 20 / 33 where
    the exam prints 18 / 25): when every structuring model fails, `rescale_points` keeps the solution's
    relative step points and scales them to the exam's problem total (factor 0.5–2 only), with a note in
    `transcription_notes`. Decided by Claude overnight under Luca's go-ahead; review.
    (7) *AMC split*: the table-of-contents model skipped and renumbered the many short "Question N" items
    (FS21: 18 of 27 found); for AMC sheets the split is now deterministic (`amc_toc`: first "Question N" line
    per N), and the structuring hint says each boxed question is one MC part. (8) *Kern/Teilchen FS23*: Gemma
    read the italic point values of Questions 1–3 as "β"; corrected in the page transcripts from the PDF text
    layer (3, 2, 2 points; cover total 98).
    Luca's rule for tonight: if 2–3 exams cannot be made to work, drop them (37–38 exams is fine).
  - 2026-11-15 (Luca: fix): *language and exam_id labels set at release*. The header model labelled 120 of 124
    exams "de" (in v2 18 English exams, all of GR, QFT, Quantum Optics, Kern/Teilchen, Physik III), and wrote
    3 v2 `exam_id`s with umlauts/spaces that did not match their file paths. `build_dataset.py release` now
    takes `exam_id` from the config and sets `language` from the question text (`exam_language`: per problem,
    English if ≥70 % of German/English function words are English; German problems reach ~0.6, English ones
    0.94+; "mixed" only when problems differ). v2 rebuilt: 22 de / 18 en exams (672 / 596 parts), content
    unchanged. v1 left as released (its evaluation results refer to it); a v1 rebuild would apply the same rule.
  - 2026-11-15 (Luca): *v2 published for the benchmark with figure descriptions*. `prepare_from_dataset.py`
    takes `--benchmark-file`; v2 has its own list `data/prepared_solutions/benchmark_v2.txt` (40 exams; the v1
    list `benchmark_exams.txt` keeps its 86). Page map m4 (adapter d5) also takes the `[FIGURE: ...]` lines on
    a problem's recorded figure pages, not only between its heading and the next: 256 descriptions in 132 of
    303 problems (m3: 118 in 63); 663 of the 840 figure-flagged parts get a description. The other 177 have no
    description in the transcript at all (the vision model did not write one, or the flag comes from figure
    pages without a figure). Decision: leave them undescribed. It is a known transcription limit, and one of
    the reasons the page-image mode is the better input. The 26 reused exams' answers.json are unchanged; their
    page maps moved from m2 to m4 (v1 text-mode results were run with m2/m3 maps).
  - 2026-11-15 (Luca): *models for v2*: Qwen 3.8 27B, GLM 5.3 Flash, DeepSeek V4.1 Flash, Apertus 1.5 70B,
    Gemma 4 31B, Nemotron 3 Super 120B, Mistral Small 3.2 24B (7). gpt-oss-120b and Kimi K2.7 are no longer
    tested. *Third judge*: gpt-oss-120b, beside GLM 5.3 and DeepSeek V4.1 Flash.
  - 2026-11-17 (Luca): *gpt-oss-120b wired as third judge* (`RUBRIC_MODELS` = `JUDGES` = DeepSeek, GLM 5.3,
    gpt-oss; reasoning high, temperature 0, fallback low for rubric derivation; CLI `--gpt-oss-reasoning-effort`
    / `--judge-gpt-oss-reasoning-effort`). It derives its own partial credit like the other two, so the
    2026-10-27 "given parts only" restriction is not needed (since pipeline v1 the dataset's generated splits
    are not used by any judge). **No same-family exclusion**: every judge grades every model, own family
    included ("we value same judge/solver family as well"); self-preference is reported, not avoided. The
    exam score is the mean of three judges; batch fingerprint `scored_multimodal_batch_v6_three_judges`
    (old two-judge batches cannot be resumed with the new code). Probe: AllgemeineMechanik/5j8wyyn8, rubric
    valid without corrections.
  - 2026-11-17: *v2 rubrics derived* (`derive_rubrics.py --benchmark-file data/prepared_solutions/benchmark_v2.txt`,
    log `data/prepared_solutions/derive_v2*.log`): 120/120 valid. DeepSeek and GLM 5.3: 26 reused from v1 (same
    reference, settings and prompt), 12 derived, 2 with nothing to derive. gpt-oss-120b: 36 derived (6 after the
    time-limit fallback to low), 3 with nothing to derive, 1 from the probe. gpt-oss failed twice on large exams
    and needed two code changes: (1) `rubrics.merge` now drops extra items for real non-target parts instead of
    rejecting the rubric (gpt-oss kept adding a one-point all-or-nothing part, Kern/Teilchen `txo1vhcm` 27d; those
    parts keep their official grading); (2) `--corrections N` (default 2): `txo1vhcm` (22 targets) passed only with
    5 correction rounds after 12 failed attempts, each with one different part wrong (point grid, step sum).
    Physik II `zp1sx9lq` passed on a plain retry. `run_benchmark.py --dry-run` on the v2 list passes preflight.
  - 2026-11-18 (Luca): *first v2 evaluation is text-only*. Nemotron 3 Super is gone from the endpoint (not in the
    catalogue; both old IDs answer 503 "No provider found"; no rename found), so the text run has 7 models: GLM 5.3
    Flash, DeepSeek V4.1 Flash, Qwen 3.8 27B, Apertus 1.5 70B, **Apertus 1.5 70B thinking**
    (`CSCS-Inference/swiss-ai/Apertus-v1.5-70B-thinking`, added), Gemma 4 31B, Mistral Small 3.2 24B.
    Apertus thinking runs like the others (same prompt; JSON response format off, as for every Apertus thinking
    run). Probe: on toy questions it writes a reasoning block, but on real exam problems it answered directly in
    JSON with no reasoning block (also with an explicit think-first line, a system message, or `enable_thinking`;
    a forced reasoning prefix ran to 16k tokens without an answer). Decision: run it as is; if it scores like
    plain Apertus, report that thinking did not engage.
  - 2026-11-18 (Luca: fix): *page map m5 (adapter d6): figure descriptions only from the problem's own section*.
    m4 took every `[FIGURE: ...]` line on a problem's recorded figure pages; in v2 all 138 lines it added lay in
    another problem's section and described that problem's figure (e.g. Physik III O1 got O2's Littrow-grating
    diagram; 8 of 8 sampled were wrong; 65 descriptions sat on several problems). m5 keeps the section rule (m3)
    and adds figure-page lines only when they lie in no problem's section. v2 republished: 118 descriptions in 63
    problems, none shared; answers.json and rubrics unchanged (log `data/prepared_solutions/prepare_v2_m5.log`).
    The m4 counts above (256 descriptions, 663/840 parts) are withdrawn; text mode gets fewer, but correct,
    figure descriptions, and figures without one stay a known transcription gap.
  - Hygiene note: during the MC check the official labels of the 56 suspect items were printed into a
    Claude Code session (closed model); reported to Luca. Comparisons now print counts/IDs only.
  - 2026-11-22 (Joan): *third judge Kimi K3.1 Pro instead of gpt-oss-120b* (`RUBRIC_MODELS` = `JUDGES` =
    DeepSeek V4.1 Flash, GLM 5.3, Kimi K3.1 Pro). Judge study on validation set v1 (12 exams removed from v2,
    4 answer models, 9 judges, all grading with Kimi's rubric; `data/benchmark_sets/validation_set_v1/
    judge_study_v1_kimi_rubric/analysis.md`): gpt-oss was the strictest outlier (-7.9 points against the
    judges' median, r 0.91; free response 83 % vs 94-97 % for the others), Kimi at the median (-0.1, r 0.98).
    Kimi derived valid rubrics for all 12 validation exams (Apertus 70B/8B, Mistral and Gemma could not for
    many). Settings: temperature 0, deployment default thinking, same for derivation and grading. Kimi
    rubrics for the 40 v2 exams derived 2026-11-22; v2 batches graded with gpt-oss are not resumable (judge
    fingerprint changed) and are not comparable with Kimi-judged scores.
  - 2026-11-28 (Luca): *v2 text results with the Kimi judge; Kimi K3.1 Pro added as answer model*. The 7 text
    batches of 2026-11-18..21 were graded again without answering anew (`regrade_batch.py`: a new batch reuses the
    old batch's answers; it refuses unless only the judges, the rubric snapshots and the page-image part of the
    answering policy differ). DeepSeek and GLM 5.3 reused their saved per-problem grades (identical requests;
    their columns equal the old ones exactly), only Kimi graded. Kimi answered all 40 exams in text mode at
    reasoning effort high (one retry at low on a time limit): 303/303 problems answered, 2 at fallback, median
    94 s per problem. Mean of 3 judges, 40/40 exams each (batches `20261127T1757*`, Kimi `20261127T175919`):

    | Model | Mean | DeepSeek | GLM 5.3 | Kimi | Strict | Unans. | Fallback | Disagree | Old mean (gpt-oss) |
    |---|---|---|---|---|---|---|---|---|---|
    | Kimi K3.1 Pro | 92.19 | 92.81 | 91.63 | 92.12 | 91.76 | 0 | 2 | 1 | – |
    | Qwen 3.8 27B | 89.07 | 90.08 | 88.41 | 88.72 | 80.83 | 1 | 26 | 1 | 86.10 |
    | GLM 5.3 Flash | 88.86 | 89.87 | 88.86 | 87.84 | 87.83 | 0 | 5 | 1 | 85.58 |
    | DeepSeek V4.1 Flash | 86.89 | 88.56 | 84.99 | 87.11 | 76.44 | 6 | 33 | 2 | 82.84 |
    | Gemma 4 31B | 79.40 | 81.39 | 78.13 | 78.67 | 79.40 | 8 | 0 | 4 | 76.42 |
    | Mistral Small 3.2 24B | 49.13 | 52.18 | 48.20 | 47.00 | 49.13 | 0 | 0 | 6 | 48.41 |
    | Apertus 1.5 70B thinking | 27.62 | 29.16 | 27.79 | 25.90 | 27.62 | 7 | 0 | 2 | 27.60 |
    | Apertus 1.5 70B | 26.59 | 28.51 | 26.20 | 25.06 | 26.59 | 7 | 0 | 2 | 26.59 |

    Unans./Fallback count problems (of 303); Disagree = exams whose judges differ by > 10 points (was 6-25 per
    model with gpt-oss). MC exact equals the mean for every model (judges agree with exact match on all MC items).
    Without the own-family judge: Kimi 92.22 (DeepSeek+GLM), DeepSeek Flash 86.05 (GLM+Kimi), GLM Flash 88.86
    (DeepSeek+Kimi); no self-preference visible. Kimi as third judge sits between DeepSeek and GLM, so the means
    rise by 3-4 points for the strong models against gpt-oss and barely move for the weak ones.
    **Apertus thinking: thinking not active** (as feared on 2026-11-18): reasoning was empty for 302 of 303 problems
    and token counts match plain Apertus, so it is a second sample of plain Apertus (+1.0 points, within noise);
    a real comparison needs thinking enabled in the request.
    Run notes: Kimi rate limits (HTTP 429, shared across models on our key) slowed everything (~14 h); one GLM
    HTTP error failed one Kimi exam, re-graded from saved answers. The sweep script's batch cut-off missed the
    Kimi batch (started 17:59:19 before its 18:00 cut-off) and began a duplicate Kimi batch on the retry round;
    stopped after ~20 s, its output moved to `data/results/text_v2_kimi/stray_20261128T0804/`. Logs:
    `data/results/text_v2_kimi/`.
  - 2026-11-28 (Luca): *meta-harness experiment (harness lift for weak models)*. An outer loop in which a
    proposer model writes harness code, reads every earlier candidate's code, scores and traces, and proposes
    the next (Meta-Harness, Lee et al. 2026). Targets Apertus 1.5 70B and Mistral Small 3.2 24B; Gemma 4 31B
    left out to test transfer. The text-only v2 batches above are the baselines.
    - *Exams (frozen)*: the 60 prepared v1 exams not in v2, minus the 25 with a suspect MC answer key
      (recomputed 2026-11-28 with the rule of 2026-11-14: the three strong v1 text models give the same
      non-official option set on at least one MC item; same 25 as then, all among these 60) = 35 clean exams,
      split by course with `random.Random(20261128)` (shuffle each course's sorted list; quotas Allgemeine
      Mechanik 2, Elektrodynamik 2, Mathematische Methoden I 1, Physik I 3, Physik II 2 per set). No overlap
      with Joan's validation set v1 (judge study).
      - **Search** (`data/prepared_solutions/meta_search_v1.txt`, 10 exams, 64 problems; the proposer sees
        everything about these): AllgemeineMechanik/atftgu2h, AllgemeineMechanik/tkf75xll,
        Elektrodynamik/o8mvumj6, Elektrodynamik/z3y3vanm, MathematischeMethodenderPhysikI/28dvbgqg,
        PhysikI/f93frali, PhysikI/hr380flv, PhysikI/o7svmswq, PhysikII/ke2o3i29, PhysikII/uzmja5q9.
      - **Selection** (`meta_select_v1.txt`, 10 exams, 80 problems; never shown to the proposer, only picks
        the final harness among the best candidates): AllgemeineMechanik/5czqjrjh, AllgemeineMechanik/e47nrdfm,
        Elektrodynamik/a1v2klok, Elektrodynamik/uku7baes, MathematischeMethodenderPhysikI/r2v80j3m,
        PhysikI/9sjxi1ia, PhysikI/aqqakj2h, PhysikI/ijj7tcin, PhysikII/hknuzuxx, PhysikII/j25g7ff3.
      - **Reserve** (unused): AllgemeineMechanik/hc9cicsm, PhysikI/270oqe62, 5d1w2u01, ahu2svpz, dvioqz7s,
        fn7t6fgf, h4lpa6m5, lyoy9ca8, v4l9x8nd, wh315ihp, wluzqrv5, PhysikII/2uzq4bhp, r00wzgab,
        PhysikIII/bzidfxle, x7zpn2rc.
      - **Test**: v2 (40 exams, text mode), run once at the end. Apertus v1 averages ~25 % on each of the three
        sets. Limitation: search and selection are German BSc exams, v2 also has MSc and English exams.
        PhysikI/f93frali has a low strong-model score (60 %); kept, since the draw is not edited afterwards.
      - The 20 exams are re-prepared with the current adapter (page map m5, which text mode needs); their
        `answers.json` must stay identical so the DeepSeek/GLM rubrics stay valid.
    - *Harness interface*: one Python file with `solve(problem, model, tools) -> answers`. `problem` = what
      text mode shows today (context, part ids/types/points, figure descriptions; never solution or rubric).
      Output = the per-problem answer schema, checked by the existing validator; a crash, invalid output or a
      used-up budget scores 0. `model` calls only the target model (prompt and temperature 0-1 are the
      harness's choice) with a budget per problem of 8 calls, 200k tokens and 15 min; rate-limit retries as
      in `per_problem.py`; every call is logged. `tools.python(code)` runs model-written code in a separate
      process (no keys in its environment, temp folder, 30 s; numpy/sympy/scipy): a guard rail, not a
      security boundary. A static check (AST) runs before any candidate: imports only from an allowlist,
      no file/OS/network access, no exec/eval/__import__ or `_private` attributes, and no 8-word n-gram
      from any of our exams' questions or solutions.
    - *Scoring in the loop*: DeepSeek V4.1 Flash + GLM 5.3 only (their rubrics exist for these exams), so
      the proposer is never graded by itself; Kimi joins as third judge on the v2 test as an independent
      check. Objective = mean over Apertus and Mistral of the search score (mean of both judges); ties go to
      the cheaper harness. Also recorded: MC exact match, unanswered parts, calls and tokens per problem.
    - *Seeds*: baseline (today's prompt, one call), majority vote (5 samples), solve -> critique -> revise,
      plan-then-solve, sympy tool. Their search results are reported on their own (hand-built harness lift).
    - *Proposer*: Kimi K3.1 Pro, effort high (one retry at low on a time limit), as an agent with workspace
      tools (list, read, grep, write a candidate, 2-problem smoke test reporting validity only), ~40 steps and
      1-2 candidates per iteration. It sees code, scores, traces and the judges' item-level feedback of the
      search set; nothing of selection, reserve or v2. Workspace `data/meta_harness/<run_id>/` (git-ignored).
      Only open models on the Swiss AI endpoint see traces or feedback; Claude Code sees scores and IDs only.
    - *Stop and test*: 20 iterations or Dec 8 18:00. The top 3 candidates plus the best seed run on the
      selection set; the best is frozen (hash recorded here). Then once on v2 for Apertus, Mistral and Gemma
      (meta harness and best seed), graded by DeepSeek, GLM 5.3 and Kimi; report lift per model and judge,
      MC exact lift, unanswered parts, cost multiplier, Gemma transfer.
  - 2026-12-02 (Luca): *meta-harness search stopped after 13 iterations; selection; winner frozen*.
    - *Search* (`data/meta_harness/search_v1/`): 30 candidates (5 seeds + 25 from Kimi in 13 iterations).
      Luca stopped the loop after iteration 13 (2026-12-01): no gain over the best candidate since iteration 8,
      places 2-8 within ~1 point. Best on search: 019_literal_plan_audit 48.26 (baseline 37.52). Cheap
      harnesses (~2 calls/problem) won; voting, self-check and sympy seeds scored below the baseline.
      Loop fix during the run: waiting for judges (GLM 5.3 outage) is capped at 8 h per candidate over the run.
    - *Selection* (10 exams, `meta_select_v1.txt`; DeepSeek + GLM 5.3; one run per model at a time, as
      four parallel runs hit judge rate limits). Objective = mean of Apertus and Mistral:

      | harness | objective | lift | Apertus | Mistral | calls/problem | failed problems |
      |---|---|---|---|---|---|---|
      | 007_007_plan_tagged | **48.80** | +10.61 | 39.29 | 58.30 | 2.0 / 2.2 | 0 |
      | 027_final_mc_label | 46.19 | +8.00 | 36.00 | 56.37 | 2.2 / 2.0 | 0 |
      | 019_literal_plan_audit | 45.82 | +7.63 | 33.64 | 58.00 | 2.2 / 2.0 | 0 |
      | 003_plan_solve (best seed) | 41.55 | +3.36 | 34.15 | 48.94 | 2.1 / 2.0 | 0 / 3 |
      | 000_baseline | 38.19 | 0 | 27.85 | 48.53 | 1.1 / 1.0 | 0 / 2 |

      Failed problems are ValueErrors inside the seed harnesses (same problems fail on the search set); they
      score 0. Search rank 1 (019) fell to 3rd; the top three are within 3 points.
    - *Frozen* in `data/meta_harness/frozen/` (`SHA256SUMS`, checked by the test launcher before each run):
      007_007_plan_tagged `44df21c0a05c66acf50573963c2413251f0394087ac27f11fb11c76553c62c69`,
      003_plan_solve `bd176c501fdf97df805755c772fd1bf558fcaf77568cba28118d7077daf48e94`,
      000_baseline `6b6e78a705dd8a58d1132f348d742210f18a3cd92394b44c8bf91760488781ff`.
    - *Test* started 2026-12-02 on v2 (40 exams, text): 007, 003 and, as a same-pipeline reference beside the
      existing v2 text batches, 000_baseline; Apertus, Mistral, Gemma 4 31B; judges DeepSeek, GLM 5.3, Kimi.
      Output `data/meta_harness/test_v2/`, log `test_v2.log`.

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
