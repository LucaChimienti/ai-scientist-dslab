# Multimodal baseline harness

This package replaces `src/baseline_harness/`. Run commands from the repository
root with the project Python environment. Data stays git-ignored under `data/`.

## Pipeline

**Benchmark references come from the dataset release (since 2026-11-07).** Step 1 is
`prepare_from_dataset.py`, which publishes the exams of `data/dataset/v1/` (built by
`src/build_dataset.py`, see `docs/dataset.md`) as prepared solutions; transcription with
`prepare_solutions.py` is kept for exams outside the release. Then derive the rubrics and
run any harness:

```bash
python -u src/baseline_multimodal_harness/prepare_from_dataset.py                  # 86 exams, no API calls
# dataset v2 (40 exams) gets its own list; run the benchmark with --benchmark-file data/prepared_solutions/benchmark_v2.txt
python -u src/baseline_multimodal_harness/prepare_from_dataset.py --dataset data/dataset/v2 --benchmark-file data/prepared_solutions/benchmark_v2.txt
python -u src/baseline_multimodal_harness/derive_rubrics.py --workers 8           # each judge's partial credit
python -u src/baseline_multimodal_harness/run_benchmark.py --model RCP-AIaaS/zai-org/GLM-5.3-Flash
```

The Gemma 4 31B deployment (`CSCS-Inference/google/gemma-4-31B-it`) returned empty or
unrelated answers for page images on 2026-11-07; probe it before a run. On Windows,
enable long paths (`LongPathsEnabled` = 1 under
`HKLM\SYSTEM\CurrentControlSet\Control\FileSystem`, then restart the shell): run
folders exceed 260 characters.

`prepare_from_dataset.py` skips the 8 exams with a `selection_rule` (students answer only
a subset of the problems; the exam percentage divides by every item). It keeps only rubric
steps whose points are printed in the official solution (`given`). Parts whose points the
transcribing model split (`generated`, or the generated rest of a `mixed` part) get a
grading note and become derivation targets, so each judge grades with partial credit it
derived itself; parts worth at most one point without given steps are scored 0 or full
marks. Each item carries `problem_id` from the dataset, which groups the per-problem judge
requests. The script renders the exam pages into `data/items/<course>/<stem>/pages/` for
image harnesses with a question-only page map per problem (`problem_pages.json`, used by
per-problem answering), checks that the PDF is the one the dataset was built from, and never
overwrites a published reference with different content without archiving it.
`prepare_solutions.py` does not re-transcribe an exam published from the dataset unless
`--force` is given.

**Answer format (all harnesses).** A harness writes one `answers.json` per exam,
`{"answers": [{"question_id", "type", "answer"}]}`, with the dataset's part IDs where the
harness knows them. Multiple-choice answers are the selected option labels in lowercase as
printed (`b`, `iii`), comma-separated when several are selected (`a,c`); a multi-select
item scores only with the complete official set. `eval.grade_exam(answers, reference, out)`
then grades it with all three judges, whatever the harness. A harness that is not told the IDs
invents its own (`1.1a` for `1a`); the judges match those by content, but the local exact MC
check cannot. The per-problem harness therefore lists the dataset IDs in every request.

**Frozen inputs.** References, rubrics and page renders are built once and shared, not
rebuilt per person. `export_benchmark.py` zips them (`data/benchmark_export.zip`: the
benchmark list plus, per exam, the reference, each judge's rubric, their provenance and
the rendered pages; no attempt folders) after checking every rubric is current and not
flagged. Unzip at the repository root. The archive holds official solutions: share it
privately only.

**Transcription route: steps 1 + 2 in one go: `prepare_benchmark.py`.** Edit the `EXAMS` variable at the top of
the script (or pass `--exams`) and run:

```bash
.venv/bin/python src/baseline_multimodal_harness/prepare_benchmark.py --dry-run   # local checks only
.venv/bin/python -u src/baseline_multimodal_harness/prepare_benchmark.py          # EXAMS from the script
.venv/bin/python -u src/baseline_multimodal_harness/prepare_benchmark.py --exams PhysikI/f93frali
```

It transcribes all listed exams (step 1, `prepare_solutions`), then derives both rubrics
(step 2, `derive_rubrics`) only for exams whose transcription succeeded or was reused, and
finally prints a summary table (transcription status, items, points, derivation targets,
rubric status and effort per model, ready / needs human review). The summary is saved to
`data/prepared_solutions/benchmark_runs/<run_id>/summary.json`. Matching transcriptions and
rubrics are reused without API calls; `--force` redoes them. The exit code is nonzero if any
exam is not ready. Changing the transcription prompt invalidates cached transcriptions, so
exams transcribed with an older prompt are transcribed again.

| Step | Command | Models | Output |
|---|---|---|---|
| 1 Transcribe | `prepare_solutions.py --exams …` | GLM 5.3 Flash, effort high, temperature 0 (as in harness v2), one vision request per exam | `prepared_solutions/<exam>/answers.json` |
| 2 Derive per-step partial credit | `derive_rubrics.py` | DeepSeek V4.1 Flash 1017 (effort 50, retried once at 5 on a time-limit failure) and GLM 5.3 (high, retried once at low on a time-limit failure), separately (text) | `prepared_solutions/<exam>/rubrics/<model>/answers.json` |
| 3 Answer | `run_benchmark.py --model …` | model under test (vision) | `mulidmodal_hanress_benchmark/<model>/<exam>/<run>/answers.json` |
| 4 Grade | inside `run_benchmark.py`, or `eval.py` | GLM 5.3 (low) and DeepSeek (max), each with its own rubric, one request per problem | `<run>/grades/<judge>/evaluation.json` + combined `grades/evaluation.json` |

**Endpoint time limit.** Requests to the Swiss AI endpoint end at about 900 s
(observed, not documented: several runs on two deployments stopped at 903–907 s with
`finish_reason=stop` and an empty or truncated answer); connections also dropped
earlier (471–578 s) a few times. Our scripts stop at 880 s and flag the run instead.
Whole-exam vision transcription with DeepSeek (any thinking effort) and GLM 5.3 Flash at
max did not fit; GLM 5.3 Flash at high did (397 s and 741 s on the pilot exams). GLM 5.3
as a whole-exam judge fits only at low.

A transcription or derivation that fails or is invalid is never published; it is
flagged in `human_review.json` (beside the transcription, or beside that model's
rubric) and listed in the batch summary. Delete the file once the cause is fixed
and the step has been rerun.

## Prepare several exams

```bash
.venv/bin/python src/baseline_multimodal_harness/prepare_solutions.py \
  --exams PhysikI/wq2npp8i PhysikI/60x4y4xe --dry-run

.venv/bin/python -u src/baseline_multimodal_harness/prepare_solutions.py \
  --exams PhysikI/wq2npp8i PhysikI/60x4y4xe
```

Exam IDs resolve to `data/raw/vmp/<course>/<stem>.pdf` and
`<stem>.solution.pdf`. Both must exist. The sequential batch renders both PDFs
at 130 DPI (override with `--dpi`) into
`data/items/<course>/<stem>/pages/{exam,solution}_pNN.png`.
Source hashes, page counts, image hashes, and DPI govern render reuse. Stale
images are regenerated, and old generated images are archived in
`pages/render_history/`. Original PDFs are never overwritten.

Solution extraction sends all EXAM pages followed by all SOLUTION pages in one
request, with explicit document labels and separate page numbering. It takes
question text, context, figures, options, and maximum points primarily from the
exam, and official answers and partial-credit rules from the solution sheet.
Missing maxima are checked in both documents; conflicting values are recorded in
grading notes, with the exam maximum preferred. Unprinted allocations are never
invented. The changed prompt invalidates cached preparations automatically.
Besides each item's question, official answer, maximum, steps and notes, the
transcription records `dependencies` (earlier sub-questions whose result an item
explicitly uses), and top-level `exam_grading_rules` (printed exam-wide rules such
as follow-through or MC rules; passed to the judges), `printed_total_points`
(checked against the sum of maxima) and `grading_notes` (transcription remarks).

## Derive partial credit (step 2)

```bash
.venv/bin/python src/baseline_multimodal_harness/derive_rubrics.py --dry-run     # list targets per exam
.venv/bin/python -u src/baseline_multimodal_harness/derive_rubrics.py            # every exam in benchmark_exams.txt
.venv/bin/python -u src/baseline_multimodal_harness/derive_rubrics.py --exams PhysikI/f93frali --models CSCS-Inference/zai-org/GLM-5.3
```

Targets are free-response items worth more than one point without an official
breakdown; items whose official steps have unreadable points (only points are
assigned; the official descriptions are kept); and items whose official step
points do not sum to the maximum (a complete breakdown summing to the maximum,
based on the official steps; the original steps are kept in
`official_partial_credit`). One-point items without a breakdown stay 0 or 1. The model receives the whole transcription, the exam's official
breakdowns as style examples, and per target a point increment: the finest unit
used by the exam's official steps, or 25% of the item maximum when the exam has
none. Its output is merged locally and rejected unless every official field is
unchanged, each derived step is a positive multiple of the increment, and the
steps sum exactly to the maximum. Each step's entry records
`partial_credit_source: official|derived` and a `derivation_note`. A rubric is
reused while the transcription hash, model, request options and prompt match.
GLM 5.3 derives at high reasoning and temperature 0 (`--glm-reasoning-effort`; at high it
took 789 s for 16 items on PhysikI/f93frali, so larger exams may time out); if the request
hits the time limit or the connection drops, it is retried once at `--glm-fallback-effort`
(default `low`; `none` disables). DeepSeek
derives with `--deepseek-reasoning-effort` (default `50`; named levels or 1-100),
temperature 1.0 and top_p 0.95; if that request hits the time limit or the connection
drops, it is retried once at `--deepseek-fallback-effort` (default `5`, `none` disables).
Invalid content is never retried. A rubric published after a fallback records the effort
actually used (`settings`) and the requested one (`requested_settings`). On
PhysikI/f93frali, DeepSeek at effort 5 and 50 gave identical point splits (about 200 s).
`--max-seconds` defaults to 880.

Solution extraction defaults to GLM 5.3 Flash with high reasoning (as in harness v2),
temperature 0, a 65,536-token output budget including reasoning, a 180-second network
read timeout and a 900-second overall streaming budget. DeepSeek V4.1 Flash 1017 can be
chosen with `--model`; it then gets `MODEL_DEFAULTS` (effort `xhigh`, temperature 1.0,
top_p 0.95, 200,000 tokens), but whole-exam DeepSeek transcription did not fit the
endpoint's ~900 s limit at any effort. Explicit flags override the defaults:
`--model`, `--reasoning-effort`, `--max-tokens`, `--temperature`, `--top-p`, `--timeout`,
`--max-seconds`. No automatic inference retries are made.

Validated output is published as:

```text
data/prepared_solutions/
  benchmark_exams.txt
  <course>/<stem>/
    answers.json
    provenance.json
    runs/<run_id>/                  # request, hashes, schema, raw output, reasoning, usage
    published_history/<run_id>/     # previous published outputs, when replaced
  batches/<batch_id>/summary.json
```

The solution JSON preserves question text and shared context, official answers,
maxima, partial-credit steps, per-question notes, and optional global grading
notes. Known question text and maxima are required before an exam is listed.
One-point free-response items with no breakdown or grading notes are scored
all-or-nothing (0 or 1). Explicit fractional-credit rules take precedence.
For evaluation, any question without stated partial-credit grading is scored
0 or its full maximum, including when notes only say no breakdown is provided.
Explicit partial-credit steps and rules in notes take precedence. Empty notes
do not justify inventing partial marks. Ambiguous allocations stay documented; schema validation
is not a human review of extraction accuracy.

`benchmark_exams.txt` contains one `Course/exam` ID per line, not PDF paths.
Successful exams append once in stable order. Blank lines and `#` comment lines
are accepted when reading. Missing PDFs and failed extractions are recorded in
the batch summary, excluded from new list entries, and do not block later exams.
The command exits nonzero if any exam fails.

Matching successful preparations are skipped, including API calls. `--force`
re-extracts solutions without discarding previous runs. A preparation interrupted
midway can be run again with the same IDs: completed preparations are reused.
Dry runs inspect local PDFs only and do not create images/files or contact APIs.

## Answer the benchmark

```bash
# Catalogue lookup only; no inference. Requires API credentials/network access.
.venv/bin/python src/baseline_multimodal_harness/run_benchmark.py --list-models

# Entirely local validation; live availability is checked only on a real run.
.venv/bin/python src/baseline_multimodal_harness/run_benchmark.py \
  --benchmark-file data/prepared_solutions/benchmark_exams.txt \
  --model RCP-AIaaS/zai-org/GLM-5.3-Flash --dry-run

.venv/bin/python -u src/baseline_multimodal_harness/run_benchmark.py \
  --benchmark-file data/prepared_solutions/benchmark_exams.txt \
  --model RCP-AIaaS/zai-org/GLM-5.3-Flash

.venv/bin/python -u src/baseline_multimodal_harness/run_benchmark.py \
  --benchmark-file data/prepared_solutions/benchmark_exams.txt \
  --model RCP-AIaaS/zai-org/GLM-5.3-Flash \
  --resume data/mulidmodal_hanress_benchmark/<model-folder>/batches/<batch_id>
```

**Run sets.** `--output-set NAME` writes the runs and the batch summary under `data/benchmark_sets/NAME/`
(same layout: `<model>[__text]/<course>/<exam>/<run>/` and `<model>/batches/<batch_id>/`) instead of
`data/mulidmodal_hanress_benchmark/`, e.g. for the validation set:

```bash
.venv/bin/python -u src/baseline_multimodal_harness/run_benchmark.py \
  --benchmark-file data/prepared_solutions/validation_set_v1.txt \
  --model RCP-AIaaS/zai-org/GLM-5.3-Flash --output-set validation_set_v1

# Copy finished runs of these exams from earlier batches into the set (no API calls, source only read):
.venv/bin/python src/baseline_multimodal_harness/import_runs_to_set.py \
  --benchmark-file data/prepared_solutions/validation_set_v1.txt --set validation_set_v1 \
  --batch data/mulidmodal_hanress_benchmark/<model-folder>/batches/<batch_id>/summary.json
```

Imported batches (`batches/imported_<source batch_id>/`) keep the judges they were graded with: the v1 runs
imported into `validation_set_v1` have 2 judges (DeepSeek, GLM 5.3), new runs have 3.

Model IDs must be in the reviewed image-capable registry in `models.py` and
present in the live `/models` catalogue. Unknown or text-only IDs are rejected.
The registry covers GLM 5.3 Flash, DeepSeek V4.1 Flash 1017, Qwen 3.8 27B / 3.5 397B / 3.6 35B, Kimi K2.7
Code, Gemma 4 31B / E4B, Mistral Small 3.2, and the listed Apertus v1.5 variants.
The exact deployments currently selectable are printed by `--list-models`.
New deployments need explicit modality review and a registry entry.

Thinking controls are model-specific. `--thinking auto` (the default) preserves
server thinking defaults. Explicit `--thinking on|off` is supported where listed:

| Model | `--thinking` | `--reasoning-effort` |
|---|---|---|
| GLM 5.3 Flash | `auto`, `on` (always thinking) | `default` = `high`; `low`, `high`, `max` |
| DeepSeek V4.1 Flash 1017 | `auto` (thinking), `on`, `off` | `default` (= 50); `low` 25, `high` 50, `xhigh` 75, `max` 100, or an integer 1–100 (sent as an integer in `chat_template_kwargs.reasoning_effort`; `medium`/`minimal` are rejected by the server) |
| GLM 5.3 (text-only; derivation and judging) | `auto`, `on` | `default` = `high`; `low`, `high`, `max` |
| Qwen 3.8 27B | `auto`, `on`, `off` | `default` = server default; `low`, `medium`, `xhigh` while thinking |
| Kimi K2.7 Code | `auto`, `on` (always thinking) | `default` only |
| Gemma 4 31B | `auto`, `on`, `off` | `default` only |
| Apertus v1.5 70B/8B | `auto`, `on`, `off` | `default` only |
| Other registered models | `auto` only | `default` only |

Qwen's documented thinking default is `xhigh`; `default` leaves that choice to
the deployment. Apertus also has separately listed `-thinking` deployment IDs.
Explicit on/off sends `chat_template_kwargs.enable_thinking`, even when using a
`-thinking` ID. Qwen effort is sent as top-level `reasoning_effort`; GLM effort
uses `chat_template_kwargs.reasoning_effort`. Unsupported combinations fail locally.
Effort names are not calibrated across models.

Examples (append `--dry-run` for local preflight without inference):

```bash
.venv/bin/python src/baseline_multimodal_harness/run_benchmark.py --benchmark-file data/prepared_solutions/benchmark_exams.txt --model RCP-AIaaS/zai-org/GLM-5.3-Flash --reasoning-effort max
.venv/bin/python src/baseline_multimodal_harness/run_benchmark.py --benchmark-file data/prepared_solutions/benchmark_exams.txt --model SwissAI-Research/Qwen/Qwen3.8-27B --thinking on --reasoning-effort xhigh
.venv/bin/python src/baseline_multimodal_harness/run_benchmark.py --benchmark-file data/prepared_solutions/benchmark_exams.txt --model SwissAI-Research/Qwen/Qwen3.8-27B --thinking off
.venv/bin/python src/baseline_multimodal_harness/run_benchmark.py --benchmark-file data/prepared_solutions/benchmark_exams.txt --model CSCS-Inference/moonshotai/Kimi-K2.7-Code --thinking on
.venv/bin/python src/baseline_multimodal_harness/run_benchmark.py --benchmark-file data/prepared_solutions/benchmark_exams.txt --model CSCS-Inference/swiss-ai/Apertus-v1.5-70B-thinking --thinking on
.venv/bin/python src/baseline_multimodal_harness/run_benchmark.py --benchmark-file data/prepared_solutions/benchmark_exams.txt --model CSCS-Inference/google/gemma-4-31B-it --thinking off
```

These flags also work in `prepare_solutions.py` and the single-exam tools.
Requested modes and exact API options are recorded in run metadata and resume
fingerprints. Changing a mode requires a new batch; old batches with the previous
settings format cannot be resumed by this version. Completed prepared solutions
remain available for benchmarking. Judge settings are independent and retain
`--judge-reasoning-effort low|high|max`.

References: [GLM](https://docs.z.ai/guides/vlm/glm-5.3-flash),
[Qwen](https://huggingface.co/Qwen/Qwen3.8-27B),
[Kimi](https://huggingface.co/moonshotai/Kimi-K2.7-Code),
[Gemma](https://huggingface.co/google/gemma-4-31B-it),
[Apertus](https://huggingface.co/swiss-ai/Apertus-v1.5-70B).
Synthetic endpoint checks accepted all listed modes and observed Qwen/Gemma
toggles. Apertus returns `<|inner_prefix|>...<|inner_suffix|>` reasoning inside
content on this endpoint. For Apertus thinking runs, the harness omits the JSON
response constraint (which suppresses those markers), then separates inline
reasoning into `reasoning.txt` and validates the final JSON. `response.txt`
preserves the original content. Truncated or unclosed reasoning is rejected.
Server acceptance alone does not prove effort levels differ; examine reasoning
output and usage when validating a deployment.
Temperature and token/time budgets use the same flags as preparation.

Every exam is preflighted before any answering request: published solution hash,
provenance, page count, consecutive numbering, and image hashes must match.

**Answering is per problem (default since 2026-11-07, `per_problem.py`).** Each problem
is one request with the exam's front matter and that problem's pages, from the page map
`data/items/<course>/<stem>/problem_pages.json` (written by `prepare_from_dataset.py`;
question-side only: titles, page numbers, part IDs, types, points). Front matter (since
2026-11-08, policy version 3, `per_problem.front_pages`) is every page before the first
problem's first page: cover, instructions and formula sheets. Before, only page 1 was added, and
56 pages with content in the 86 exams reached no request, among them a formula sheet
(PhysikII/af8o4a86 p3); now every page with content reaches at least one request, at about one
extra image per request. Two exams print a formula appendix after the last problem, which the
page map gives only to the last problem; `per_problem.APPENDIX_PAGES` adds it to every problem
(PhysikII/o5o8kxpx pages 15-17, PhysikII/mryagt1e pages 12-14). The page map files are
unchanged; the front matter and appendix are added when the request is built.

**Exam PDFs that contain the official solutions (checked 2026-11-08: text search of every exam
PDF for solution and grading markers, the two scanned exams and every page seen only by the last
problem viewed).**
- MathematischeMethodenderPhysikI/ui0tqriu: pages 6-23 are the solutions, correction schemes and
  grade scale (the exam is pages 1-5). `per_problem.EXCLUDED_PAGES` keeps them out of every model
  request, per problem and whole exam. Its transcription and rubrics are clean.
- **PhysikIII/d0krekl3: still in the benchmark, but its metrics are not trustworthy; ignore or
  report it separately.** Pages 13-29 of the exam PDF are the solutions, and the dataset located
  the headings of problems 12, 14 and 15 there: the page map shows those problems solution pages,
  and the dataset question text of problems 12 and 14 is solution text (in every input mode,
  `--input text` included). The reference and rubrics of those problems are likely affected too.
  Fix in the dataset build (exclude the solution pages before transcription), then re-export.

The prompt lists the
problem's part IDs and types, and the answers must use exactly those, so answers carry
the dataset IDs and the local MC check can compare them. Up to `--answer-workers`
(default 4) problems run in parallel. HTTP 429/5xx are retried after 30, 60, 120 and
240 s. A time or token limit (the endpoint's ~900 s cut-off, the time budget, or output
cut at `--max-tokens`) is retried once at reasoning effort low when the model has an
effort control (GLM 5.3 Flash, DeepSeek, Qwen 3.8, gpt-oss; `models.lower_effort`); if
that also hits a limit, the problem is left unanswered. `--no-effort-fallback` turns this
off. Models without an effort control, and format or transport failures, get up to 3
attempts, the later ones with a fixed note asking for exactly the listed entries. An
unanswered problem scores 0 (the judges award 0 for its parts), and the exam run's
`provenance.json` and the batch summary list it (`failed_problems`,
`unanswered_question_ids`), so a batch always reaches a final score unless no problem of
an exam is answered.

**Answering metrics.** Every problem records the effort that produced its answer, whether
it fell back (`fallback`: from which effort, after which error), the answer time of the
successful request (`answer_seconds`), the total time including failed attempts and waits
(`total_seconds`) and its attempt count (exam `provenance.json`, `problems`; also
`problems/<problem>/problem.json`). The exam run and each batch exam entry summarise them
(`timing`/`answering`: answered, unanswered, fallback, median/p90/max answer seconds), and
the batch `summary.json` aggregates over all problems (`answering`, with `fallback_rate`).
Beside the main score the batch reports a strict score (`benchmark_score_strict_percent`)
in which the parts of problems answered only at fallback effort count as 0. Why: whole-exam
answering exceeded the endpoint's ~900 s limit (GLM 5.3 Flash, 16 pages, at high and at
low effort) or its image limit (Mistral Small 3.2, 38 pages) on pilot exams. The page
map locates each problem's heading in the dataset's page-marked transcript and spans
the heading's page through the page where the next problem starts (563 of 563 problems
in the 86 exams located; median 2 pages), plus the cover and the dataset's figure pages.
Per-problem output: `<run_id>/problems/<problem>/<attempt>/` as below, then the merged
`<run_id>/answers.json` and `provenance.json`. A resumed batch reuses completed problems.

**Input modes (`--input`).** The same per-problem requests, answer instructions, JSON
format, checks and judges serve two inputs, so scores differ only by what the model sees
(`text+figures` was dropped on 2026-11-14):

| `--input` | the request shows | models | output folder |
|---|---|---|---|
| `pages` (default) | front matter (all pages before the first problem) + the problem's pages as images | multimodal | `<model>/` |
| `text` | the problem as transcribed in the dataset (title, context, figure descriptions, questions, options); no images | any, text-only included | `<model>__text/` |

The transcription comes from the page map (map version m5), which carries only what a
student sees. Since m3 (adapter d4) it also carries `figure_descriptions`: the
`[FIGURE: ...]` lines the vision model wrote into `exam.md` between the problem's heading and
the next one, where the structured items dropped them (in dataset v1, 161 of 470 problems with
figure pages had lost a description that existed in the transcript). m4 also took every line on the
problem's recorded figure pages, which attached other problems' figures (v2: all 138 added lines); m5
(adapter d6) takes figure-page lines only outside every other problem's section (dataset v2: 118
descriptions in 63 of 303 problems). Figures the vision model never described stay undescribed; this
is a known transcription gap, and the page modes show the figures. Text mode prints them
after the context and refuses a page map without them (rerun `prepare_from_dataset.py`). Text-only models in the registry: GLM 5.3, GLM 5.2, Nemotron 3 Super and
gpt-oss-120b (`--reasoning-effort low|medium|high`). Example:

```bash
python -u src/baseline_multimodal_harness/run_benchmark.py --model RCP-AIaaS/openai/gpt-oss-120b --input text --reasoning-effort low
```

`src/answer_exams.py` (prompt a1.1, short final answers for exact matching on dataset v0)
is kept for the v0 results only; text benchmarks on v1 use `--input text` here.

`--whole-exam-answers` keeps the original baseline: one request per exam with all
pages, described next. Batches of the two modes have different fingerprints.
Each whole-exam request sends only that exam's PNGs in numeric order, all pages together,
with the existing baseline prompt. Solutions and rubrics are never included.
Each exam is graded immediately after answering by three judges, DeepSeek V4.1
Flash 1017 at `max` effort, GLM 5.3 at `low` effort and Kimi K3.1 Pro at its deployment default
(it thinks), temperature 0 except DeepSeek (`JUDGE_EFFORT` in `eval_helpers/evaluate_exam.py`, Kimi's settings
in `models.STUDY_JUDGE_SETTINGS`), each with the rubric it derived itself. Kimi replaced gpt-oss-120b (third
judge 2026-11-15 to 2026-11-22) after the judge study: gpt-oss graded ~8 points below the other judges. Every judge grades every model, its own family
included: same-family grading is measured, not avoided. Each judge
makes one request per problem (grouped by `problem_id`, else by the leading number of the
question ID) that grades every item of that problem, multiple choice included; the
results are merged into one validated exam grade. Each request carries only that
problem's rubric entries and the earlier entries they depend on, and the candidate's
answers with matching IDs (ignoring case and punctuation); if a graded item has no
matching ID, the complete candidate document is sent so the judge can match by content.
`--judge-whole-exam` sends one request per exam instead: GLM 5.3 at high or max exceeds
the endpoint's ~900 s limit on a whole exam; DeepSeek at max took 490 s on
PhysikI/f93frali. The judges run in parallel, each with up to `--judge-workers` (default
4) problem requests at a time. A request rejected for rate limits or a server error is
retried after 30, 60, 120 and 240 s; grades that fail validation (for example a stray
field) are sent back with the error for a corrected answer, at most twice. Every attempt
keeps its own folder under `attempts/`. This
follows `external/command_line_scoring`: its prompt template
(`eval_helpers/prompt.template.txt`, adapted from PDFs to JSON) plus a generated
manifest, with the full official solution JSON as the rubric (Document 1) and the full
candidate answer JSON as the submission (Document 2). The answering model never
receives the reference solutions. Configure grading with
`--judge-whole-exam`, `--judge-workers`, `--judge-reasoning-effort low|high|max` (GLM 5.3, default low),
`--judge-deepseek-reasoning-effort` (default max), `--judge-max-tokens` (default 65536),
`--judge-timeout` (180 seconds), and `--judge-max-seconds` (880 seconds per request).

All new model answers and grades live in the user-named folder:

```text
data/mulidmodal_hanress_benchmark/
  RCP-AIaaS__zai-org__GLM-5.3-Flash/    # full model ID; / becomes __
    PhysikI/wq2npp8i/
      <run_id>/
        answers.json
        request.json
        response.txt
        reasoning.txt
        provenance.json
        exam_result.json              # points and exam percentage
        grades/
          evaluation.json             # mean of judges, per-judge scores, agreement, flags
          <judge>/
            evaluation.json           # total / maximum, item grades, review flag
            inputs.json
            problems/<problem>/       # per-problem request.json, grades.json, attempts/
            grades.json               # merged exam grade (whole-exam mode: request.json here)
            mc_check.json             # local exact MC check (diagnostic only)
            attempts/<run_id>/...     # raw judge response, reasoning, provenance
    batches/<batch_id>/summary.json    # benchmark score and all exam run links
```

A new benchmark invocation creates a new batch and a new answer run per exam.
Regeneration never overwrites previous answers or grading attempts. Full API IDs
are encoded in model folders so different providers do not share a directory.
Original PNGs remain in `data/items/`; prepared official solutions remain in
`data/prepared_solutions/`. Historical experiments in the old layout are preserved.

For each exam and judge, `percentage = 100 * awarded_points / max_points`; the
exam percentage is the mean over the three judges. The combined evaluation reports
agreement (percentage difference, exact-agreement rate, mean absolute item
difference, items differing by at least half their points) and sets
`judge_disagreement_flag` when the judges' percentages differ by more than 10
points (`DISAGREEMENT_FLAG_POINTS` in `eval.py`); the flag makes the exam
provisional. The batch summary also reports `per_judge_benchmark_score_percent`
and `judge_disagreement_exams`. The final
`benchmark_score_percent` in the batch summary is the arithmetic mean of these
exam percentages: every exam has equal weight, regardless of its maximum points.
For example, 1/2 and 9/10 produce (50% + 90%) / 2 = **70%**, not 10/12.
The console prints the exam scores and the final benchmark percentage.

A final benchmark score is only published when every listed exam is answered and
graded. Failures are not silently excluded or assigned zero. An incomplete batch
has a null final score, a completed-exam average labelled as partial, and explicit
coverage counts. Review flags propagate to the benchmark's provisional flag.
Exams with zero total maximum points are rejected before inference.

Resume verifies model, generation and judge settings, prompts, schemas, source
hashes, and saved output hashes. Saved answers are reused if only grading failed;
a validated whole-exam grade with an identical request is also reused. Interrupted or failed answer
attempts get new run folders. Each attempt is preserved, and failures do not block
later exams. Resume the same batch to obtain the final full-coverage score.

## Judge study (compare judges)

Every judge in `models.JUDGE_STUDY_MODELS` (the 3 benchmark judges plus Apertus 1.5 70B/8B thinking,
Mistral Small 3.2, Gemma 4 31B, Qwen 3.8 27B, Kimi K3.1 Pro) grades every answer set of a run set. The
answer sets are the batch summaries under `data/benchmark_sets/<set>/` (e.g. the v1 runs imported with
`import_runs_to_set.py`). Settings of the six extra judges: `models.STUDY_JUDGE_SETTINGS` (the same for
rubric derivation and grading; the benchmark judges keep their own). No answering, only grading.

```bash
SET=validation_set_v1; LIST=data/prepared_solutions/validation_set_v1.txt
JUDGES="CSCS-Inference/swiss-ai/Apertus-v1.5-70B-thinking CSCS-Inference/swiss-ai/Apertus-v1.5-8B-thinking \
  RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506 CSCS-Inference/google/gemma-4-31B-it \
  SwissAI-Research/Qwen/Qwen3.8-27B RCP-AIaaS/moonshotai/Kimi-K3.1-Pro"

# 1. Each judge derives its own rubric (the benchmark judges already have theirs). A rubric that fails
#    is flagged (human_review.json beside it); rerun to retry only those. Apertus used --corrections 5.
.venv/bin/python -u src/baseline_multimodal_harness/derive_rubrics.py --benchmark-file $LIST --models $JUDGES --workers 6

# 2a. Own rubrics: each judge grades with the rubric it derived (cells without one: missing_rubric).
.venv/bin/python -u src/baseline_multimodal_harness/judge_study.py --set $SET --benchmark-file $LIST \
  --study judge_study_v1 --exam-workers 1 --workers 4

# 2b. Shared rubric: every judge grades with one judge's rubric (used because several judges could
#     not derive valid rubrics). Copying that judge's 2a grades into the new study avoids regrading them.
.venv/bin/python -u src/baseline_multimodal_harness/judge_study.py --set $SET --benchmark-file $LIST \
  --rubric-from RCP-AIaaS/moonshotai/Kimi-K3.1-Pro --study judge_study_v1_kimi_rubric --exam-workers 1 --workers 4

# 3. Tables (no API calls): bias, spread, r, MC vs free response, family preference, rubric effect.
.venv/bin/python src/baseline_multimodal_harness/judge_study_analysis.py --set $SET \
  --study judge_study_v1_kimi_rubric --compare-study judge_study_v1
```

- **Resume**: rerun the same `judge_study.py` command. Graded problems are reused, only missing or failed
  cells call the API, and the tables are rewritten from all cells of that run (so always run it for all
  judges, or the tables only hold the subset). Use `--dry-run` first: it checks rubrics, answers and settings.
- **Long runs**: 48 answer sets x 9 judges took ~4.5 h. Start them detached so they survive a closed
  session, e.g. `nohup setsid <script> > log 2>&1 < /dev/null &`; examples with retry passes (rerun after
  30 min if cells failed) are in `data/benchmark_sets/validation_set_v1/run_judge_study_*.sh`. The
  student cluster has several login nodes: `ps` only shows jobs on the node you are on; the logs are shared.
- **Failures**: rate limits and server errors are retried inside each request (30 s ... 5 min); a time limit or
  dropped stream once. The CSCS-Inference endpoint closes streams after ~300 s, so slow thinkers there can
  fail repeatedly (Gemma 4 looped at temperature 0, Apertus 8B reasoned past it).
- **Outputs**: per cell `<run>/grades/<study>/<judge>/evaluation.json` (grades with explanations,
  `problems/` with raw requests and responses); per study `data/benchmark_sets/<set>/<study>/` with
  `status.json`, `exam_scores.csv`, `grades_long.csv` and, from step 3, `analysis.md`, `judge_summary.csv`,
  `judge_by_answer_model.csv`. Grades from an earlier setting of a judge are kept in
  `grades/<study>_<judge>_temp0/`.

## Single-exam tools and evaluation

The renamed package retains `baseline_png_harness.py`,
`parse_solution_from_png.py`, `eval.py`, and the `eval_helpers/` directory.
All direct commands now use `src/baseline_multimodal_harness/`.
Existing data, historical requests, answers and evaluations remain in place.

```bash
.venv/bin/python src/baseline_multimodal_harness/baseline_png_harness.py --dry-run
.venv/bin/python src/baseline_multimodal_harness/parse_solution_from_png.py --dry-run
.venv/bin/python src/baseline_multimodal_harness/eval_helpers/check_mc.py
.venv/bin/python src/baseline_multimodal_harness/eval.py --dry-run
.venv/bin/python -u src/baseline_multimodal_harness/eval.py --reasoning-effort low
```

Answer lookup prefers the new model/exam run folders, falling back to historical
`data/items/` experiments. A short model name must identify only one deployment;
use the full API ID if multiple providers share a model name. Evaluation prefers
`data/prepared_solutions/<course>/<stem>/answers.json` when
available. `--solutions` overrides it; legacy solution runs remain the fallback.
Both judges grade all items with one request per problem (`--whole-exam` for one
request per exam), each with its own rubric from `rubrics/<judge>/` beside the
transcription (`--judges` selects a subset). `--glm-reasoning-effort` defaults to `low`
and `--deepseek-reasoning-effort` to `max`. The default judge output budget is 65,536
tokens per request, including reasoning.
`--resume <evaluation-run>` reuses a matching saved grade.
Standalone grading writes beneath the candidate run in `grades/<run_id>/`.
When explicitly grading a historical answer file, it copies that answer into a
new imported run in the model-owned folder and stores new grades there, leaving
the original experiment intact.

The judge returns the toolkit's result format: one grade per manifest item
(`rubric_item`, `rubric_name`, `max_points`, `awarded_points`, `explanation`) and one
exam-level `human_review_recommended` / `human_review_reason`. It is validated like
the toolkit's `validate_result`: every item once in manifest order, exact names and
maxima, scores in the item's domain (MC and items without stated partial credit:
0 or maximum; items with partial-credit steps or rules: continuous), and flag and
reason consistent. `evaluation.json` records the total, MC/free-response subtotals,
all item grades, and the review flag; a flag makes the total provisional. The exam
flag can come from the judge or be added locally for free-response items with
missing/inconsistent allocations or official grading notes; this never alters marks.
`local_mc_check` records the exact-letter MC comparison and lists where it disagrees
with the judge; it does not affect the score.

**Judge-free MC baseline (exact match).** Beside the main score (both judges grade every
item, MC included), every graded exam reports in the combined `grades/evaluation.json`:
`mc_exact_match`, the MC points by exact comparison of the selected option set with the
official set (no model), with each judge's MC points and the share of MC items on which
the judge awarded exactly the exact-match points; and `percentage_mc_exact`, the exam
percentage with MC scored by exact match and free response by the judges' mean. The batch
`summary.json` sums both (`mc_exact_match`, `benchmark_score_mc_exact_percent`; exams
without MC items keep their main percentage in the second score). The agreement rate is
the evidence that the judges score MC reliably; free-response grading has no exact-match
check. Exact matching needs the dataset's item IDs, which per-problem answering supplies.
Extraction accuracy and judge decisions still need independent review.

## Offline checks

```bash
.venv/bin/python -m unittest discover -s tests -v
```

The integration tests use synthetic PDFs, temporary directories, and mocked API
responses. No real exam data is sent and no paid inference runs during tests.

Multiple choice: any item may have several correct options (the official answer is
then a comma-separated set, e.g. `a,c`) and option labels may be roman numerals (`iii`).
For multi-select items the judge manifest states that full points require the exact
official set, in any order; the local diagnostic compares sets. Missing official answers
still block publication.

The judge matches answers by content (in per-problem mode, when IDs do not match it
receives the complete candidate JSON), so a
differently written question ID can still be graded; such IDs are listed in
`unmatched_candidate_ids`. Unanswered items receive zero from the judge. The full
reference maximum remains the denominator.
