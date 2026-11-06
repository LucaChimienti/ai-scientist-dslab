# Multimodal baseline harness

This package replaces `src/baseline_harness/`. Run commands from the repository
root with the project Python environment. Data stays git-ignored under `data/`.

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

Solution extraction defaults to GLM 5.3 Flash with high reasoning, temperature
0, a 65,536-token output budget including reasoning, a 180-second network read
timeout, and a 900-second overall streaming budget checked as chunks arrive.
Use `--model`, `--reasoning-effort`, `--max-tokens`, `--temperature`, `--timeout`,
and `--max-seconds` to configure it. No automatic inference retries are made.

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

Model IDs must be in the reviewed image-capable registry in `models.py` and
present in the live `/models` catalogue. Unknown or text-only IDs are rejected.
The registry covers GLM 5.3 Flash, Qwen 3.8 27B / 3.5 397B / 3.6 35B, Kimi K2.7
Code, Gemma 4 31B / E4B, Mistral Small 3.2, and the listed Apertus v1.5 variants.
The exact deployments currently selectable are printed by `--list-models`.
New deployments need explicit modality review and a registry entry.

Thinking controls are model-specific. `--thinking auto` (the default) preserves
server thinking defaults. Explicit `--thinking on|off` is supported where listed:

| Model | `--thinking` | `--reasoning-effort` |
|---|---|---|
| GLM 5.3 Flash | `auto`, `on` (always thinking) | `default` = `high`; `low`, `high`, `max` |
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
Each request sends only that exam's PNGs in numeric order, all pages together,
with the existing baseline prompt. Solutions and rubrics are never included.
Each exam is graded immediately after answering: MC is checked locally and free
response is graded one question at a time by GLM 5.3, with low reasoning by default.
The judge receives the original question text, official answer, and point breakdown;
the answering model never receives these reference solutions. Configure grading
with `--judge-reasoning-effort low|high|max`, `--judge-max-tokens` (default 65536),
`--judge-timeout` (180 seconds), and `--judge-max-seconds` (1800 seconds per question).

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
          evaluation.json             # total / maximum and question grades
          inputs.json
          mc_check.json
          questions/<index>/...       # checkpointed judge artifacts
    batches/<batch_id>/summary.json    # benchmark score and all exam run links
```

A new benchmark invocation creates a new batch and a new answer run per exam.
Regeneration never overwrites previous answers or grading attempts. Full API IDs
are encoded in model folders so different providers do not share a directory.
Original PNGs remain in `data/items/`; prepared official solutions remain in
`data/prepared_solutions/`. Historical experiments in the old layout are preserved.

For each exam, `percentage = 100 * awarded_points / max_points`. The final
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
validated question-grade checkpoints are also reused. Interrupted or failed answer
attempts get new run folders. Each attempt is preserved, and failures do not block
later exams. Resume the same batch to obtain the final full-coverage score.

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
MC is scored locally. Free response is evaluated sequentially, one sub-question
per request, by GLM 5.3. `--reasoning-effort low|high|max` selects effort (default
low), and `--questions 2a 2b` limits evaluation to specified free-response IDs.
The default judge output budget is 65,536 tokens per question, including reasoning.
Each grade is checkpointed; `--resume <evaluation-run>` reuses matching grades.
Standalone grading writes beneath the candidate run in `grades/<run_id>/`.
When explicitly grading a historical answer file, it copies that answer into a
new imported run in the model-owned folder and stores new grades there, leaving
the original experiment intact.

`evaluation.json` records achieved / maximum points and MC/free-response subtotals.
Subset evaluations are labelled as subsets. Review flags make totals provisional.
Flags can come from the judge or be added locally from missing/inconsistent rubric
allocations or official grading notes; locally added flags never alter marks.
Extraction accuracy and judge decisions still need independent review.

## Offline checks

```bash
.venv/bin/python -m unittest discover -s tests -v
```

The integration tests use synthetic PDFs, temporary directories, and mocked API
responses. No real exam data is sent and no paid inference runs during tests.

Exam-specific exception: `PhysikIII/cv5arst3` permits multiple correct MC options.
Use comma-separated letters (`a,b`). MC grading compares the complete sets,
ignores option order, and awards full points only for an exact match. Other
exams retain single-letter validation. Missing official answers still block
publication; this exception does not supply a missing gold answer.

Unmatched candidate question IDs are ignored (no fuzzy matching). Missing reference
answers receive zero, including free-response items scored locally without a judge
request. The full reference maximum remains the denominator.
