# Code-execution harness (switchable)

This is the baseline per-problem page-image harness with one switch, `--code-exec on|off`. With code
execution on, the model may run Python while it answers a problem. It then returns the usual JSON answers,
which the unchanged benchmark grader scores.

- `src/baseline_multimodal_harness/` is never edited. `answer.py` is a copy of `per_problem.py`, and
  `converse.py` is a copy of `run_pngs`, made multi-turn. Grading, preflight and score bookkeeping are
  imported from the baseline read-only.
- **off** sends the baseline request: the same prompt (checked by a test), one turn, and the JSON response
  format where the baseline uses it.
- **on** appends `CODE_NOTE` to the prompt. The model either replies with one ```python block, or with the
  JSON answers.
  - A code block runs in the sandbox. Its output, capped at 3000 characters, comes back as
    `Output (run k/N)`.
  - After N runs (`--max-code-rounds`, default 4) the model gets one final turn: "return the JSON now".
  - The JSON response format is not requested in this mode, since the model must be able to send code.
  - Format retries, the low-effort fallback and the rate-limit waits are the baseline's. They apply to the
    whole conversation.

## Version 2 (2026-12-07)
Version 2 adds two changes to `--code-exec on`. Off is unchanged.

- **numpy line:** the prompt says numpy and scipy are not installed. In version 1, GLM spent one code run on
  `import numpy`.
- **JSON fallback:** a final reply that fails only because of a raw line break or tab inside a JSON string is
  parsed again with `json.loads(strict=False)`.
  - This relaxes only that one rule. Broken structure and the schema checks still fail.
  - Every use is recorded as `json_repair.control_characters_allowed` in the attempt's `provenance.json`.
  - Why it is needed: code-off requests the JSON response format, which rules this error out; code-on can't,
    because the model must be able to send code. In version 1, GLM lost 4 attempts to this error.

The run fingerprint records `harness_version: 2`, so a version-1 batch cannot be resumed with version 2.

Version-1 batches, stopped after their first two graded exams, are kept for reference:
`code_on_r4/<model>/batches/20261207T1359*` for GLM, Qwen and DeepSeek.

## Version 3 (2026-12-07)
Version 3 changes only how requests are retried, not what the model sees.

- **Rate limits within a conversation:** a rate limit (HTTP 429) or server error (5xx) on turn 2 or later is
  waited out, and the same turn is resent (`converse.TURN_WAITS`).
  - Before, the whole attempt failed and the conversation restarted from scratch. Each code turn is a separate
    request, so code mode was exposed far more often than code off.
  - Mistral's first version-2 code-on run spent 3–4 attempts per problem this way.
- **Record:** retries are listed as `turn_retries` in the attempt's `provenance.json`. The run fingerprint
  records `harness_version: 3`.
- **First turn:** a rate limit on turn 1 is still handled by `answer.py`'s waits, as in the baseline. Nothing
  is lost there.

## Version 4 (2026-12-07)
Version 4 adds a JSON repair turn to `--code-exec on`. Off is unchanged.

- **Repair turn:** a final reply that cannot be used gets one more turn in the same conversation. This covers
  invalid JSON (for example Gemma's stray `S`) and answers that fail the schema or the listed entries.
  - The model is asked to send the same answers as JSON only.
  - This one request carries the JSON response format (where the baseline uses it), so the reply is valid
    JSON.
  - The code turns stay free, because they cannot use the format.
  - If the repair reply also fails, the attempt fails as before, and the usual format retry follows.
- **Record:** `repair_turn` in the attempt's `provenance.json`. The run fingerprint records
  `harness_version: 4`.

## Version 5 (2026-12-09)
Version 5 adds a thinking-off fill within the run. It applies to code on and code off.

- **Thinking-off fill:** a model without an effort control that runs with thinking on (Gemma 4) first uses
  all its normal attempts with thinking on, as before. Only when they have all failed, for any reason, does
  it get up to 3 more attempts with thinking off (`answer.thinking_off_fill`).
  - This is the baseline's `fill_unanswered.py --thinking-off`, done during the run instead of afterwards.
  - An earlier draft switched to thinking off at the first time limit. It was dropped: in the version-4
    Gemma run, 56 problems got a thinking-on answer only on attempt 2 or 3, after a cut-off, and those would
    have become fallbacks.
  - Models with an effort control still fall back to reasoning effort low after a time limit. Models
    without thinking get no fallback.
- **Record:** the fill is recorded on the problem (`fallback.to: "thinking off"`), and the strict score
  counts it as 0, like the baseline's fills. The fingerprint records `harness_version: 5` and Gemma's
  `fallback_settings`, so version-4 Gemma batches cannot be resumed with version 5.
- **CSCS stream cut-off:** a stream that CSCS-Inference drops without a finish reason after 240 s or more
  (80 % of its ~300 s cut-off) counts as a time limit (`answer.STREAM_CUTOFF_SECONDS`). Before, only drops
  after 450 s did. This only matters for CSCS models with an effort control; for Gemma a cut-off is still a
  failed attempt.
- **Code off:** for Gemma, code off no longer equals the baseline harness, which filled afterwards with
  `fill_unanswered.py`. The result should match the baseline harness plus that fill.

## Retrying unanswered problems (`retry_unanswered.py`)
A problem whose attempts all failed is unanswered and scores 0. `retry_unanswered.py --batch <batch>` handles
these for a batch that has stopped:

1. It asks those problems again with the batch's model and settings, using the current harness version (for
   example v4 for a v3 batch).
2. It reopens their exams. Each judge's unchanged per-problem grades are copied back, using the baseline's
   `fill_unanswered.restore_grades`, which it imports read-only.
3. It resumes the batch, so only the new problems are graded.

How it is recorded:
- A retry is recorded in `problem.json` (`retry`) and in the batch summary (`retries`, which lists the
  problems and the old `code_exec`).
- A retry is **not** a fallback: it uses the same model, settings and effort, so the strict score keeps it.
  If the retry itself drops to low effort, it is marked as a fallback as usual.

Use `--dry-run` to list the problems without answering.

## Final results, benchmark v2 (40 exams, three judges), 2026-12-10
Code on is version 4 (some early problems are v3), at each model's baseline settings. Both conditions are
corrected for problems lost to rate limits:
- Code on was retried with `retry_unanswered.py --only-error RateLimitError`.
- Code off was retried on copies with `retry_baseline_rate_limited.py`, written to
  `data/code_exec_harness/baseline_rate_limit_retries/`. That retry changed no baseline score: Kimi and GLM
  answered their problem wrongly, and Mistral's failed the answer check.

Gemma's code-on run was filled with thinking off afterwards, like its baseline (`--thinking-off`). Its strict
score leaves those fills out in both conditions.

| model | code on | code off (v2 baseline) | diff | strict on / off | unanswered problems on / off | problems with code |
|---|---|---|---|---|---|---|
| Kimi K3.1 Pro | 95.34 | 95.33 | +0.0 | 94.45 / 94.67 | 0 / 1 | 28 / 303 |
| GLM 5.3 Flash | 92.11 | 91.52 | +0.6 | 90.18 / 90.84 | 2 / 5 | 182 / 303 |
| Qwen 3.8 27B | 91.71 | 92.37 | −0.7 | 90.42 / 91.00 | 3 / 3 | 119 / 303 |
| DeepSeek V4.1 Flash | 87.89 | 91.81 | −3.9 | 76.10 / 78.54 | 15 / 5 | 22 / 303 |
| Gemma 4 31B | 80.94 | 66.74 | +14.2 | 71.64 / 48.35 | 5 / 26 | 1 / 303 |
| Gemma 4 31B, code off with its failed problems re-run (2026-12-10) | 80.94 | 77.28 | +3.7 | 71.64 / 76.17 | 5 / 14 | 1 / 303 |
| Mistral Small 3.2 | 31.06 | 35.46 | −4.4 | 31.06 / 35.46 | 12 / 17 | 117 / 303 |

How to read it:
- **Kimi, GLM, Qwen:** within ±0.7, which is within single-run noise. Kimi's earlier −0.6 was one problem lost
  to rate limits (QuantenmechanikI/23uzk6ju A), and it is gone after the retry.
- **DeepSeek:** −3.9. It barely runs code (7 % of problems), but leaves 15 problems unanswered against 5,
  mostly by hitting its token limit even at low effort.
- **Gemma:** +14.2 against the original baseline, but this is not a code effect: Gemma ran code once.
  - The CSCS endpoint produced tokens about 1.5× faster than during the baseline (2026-11), so far fewer
    streams were cut off at ~300 s.
  - The baseline's 99 problems that failed with thinking on were run again on 2026-12-10 with code off
    (`retry_baseline_rate_limited.py --error ANY`, on copies in `data/code_exec_harness/baseline_retries_ANY/`).
    85 got a thinking-on answer, and code off rose to 77.28 (strict 76.17).
  - What remains: +3.7 normal, and −4.5 strict. Code on needed more thinking-off fills (36 problems
    against 14).
  - On the 824 parts that both runs answered with thinking on, code on scores 85.7 % against 82.2 %. Most of
    those code-off answers date from 2026-11, so a same-day code-off run would be needed to separate the code
    prompt from the endpoint.
- **Mistral:** −4.4, with fewer unanswered problems, so the loss comes from wrong answers. This matches the
  validation set (−6.0): a weak model that runs code often (39 %) gets worse.

## Model-written code with preloaded helpers
The model writes free Python. `helpers.py` preloads these names into every run, and the prompt lists them:

| name | what it is |
|---|---|
| `sp` | SymPy |
| `math`, `Fraction` | standard library |
| `u` | SI units |
| `const` | CODATA constants, with units |
| `to_unit(q, unit)` | value of `q` in `unit` |
| `dims(q)` | dimension of `q` |
| `num(x, digits)` | `x` rounded to `digits` significant digits |
| `nsolve` | `sp.nsolve` |

Using them is optional. numpy and scipy are not installed. Each run starts fresh, and state does not carry
over between runs.

## Sandbox (`sandbox.py`)
Each code block runs in a new interpreter, started in an empty temporary folder with an empty environment, so
no API keys are present.

**Limits**
- CPU time and a wall-clock timeout (`--exec-timeout`, default 20 s; the whole process group is killed)
- 2 GiB address space
- 10 MB file size

**Backends**
- **`bwrap`** is used where a probe shows it works.
- **`audit`** is used on the student cluster. AppArmor blocks unprivileged user namespaces there, so `bwrap`
  cannot run. This backend installs a Python audit hook that refuses:
  - sockets and subprocesses
  - exec, fork and spawn
  - ctypes, cffi and multiprocessing
  - writes outside the work folder
  - reads and listings outside the Python installation, which keeps `data/` and `.env` out of reach

  It guards against the model's own mistakes and curiosity. It is not a boundary against hostile code.

Every attempt records the backend and the sha256 of `helpers.py`.

## Output
`data/code_exec_harness/runs/<code_off|code_on_r<N>>/<model>/`
- `batches/<id>/summary.json` holds the score, the baseline's answering statistics, and `code_exec_usage`
  (how many problems ran code, and how many runs).
- `<course>/<exam>/<run>/problems/<p>/<attempt>/turns/NN/` holds `response.txt`, `reasoning.txt`,
  `request_delta.json`, and for code turns `code.py` and `exec.json`.

## Validation-set baselines (code off), checked 2026-12-07
`--code-exec off` sends exactly the baseline per-problem request. Runs of the baseline harness on
`validation_set_v1` therefore serve as code-off results, and these models need no new off run.

The answers of these batches were made with the same prompt and retry policy (`per_problem.POLICY` v3) as
`--code-exec off`; the stored fingerprints were checked against the current code. Settings: page images,
temperature 0, default effort.

- **Answers:** `data/benchmark_sets/validation_set_v1/<model>/<course>/<exam>/<run>/answers.json`. The batch
  summary is `.../<model>/batches/imported_20261108T*/summary.json`.
- **Grades:** that summary shows only the **two** judges of the time (DeepSeek V4.1 Flash and GLM 5.3). The
  **three-judge** grades come from the judge study, which regraded every run with nine judges, each using the
  rubric it derived itself. Kimi used the benchmark's rubric
  (`data/prepared_solutions/<exam>/rubrics/RCP-AIaaS__moonshotai__Kimi-K3.1-Pro/`).
  - per run: `.../<run>/grades/judge_study_v1/<judge>/`
  - per exam and judge: `data/benchmark_sets/validation_set_v1/judge_study_v1/exam_scores.csv`
  - Use DeepSeek, GLM 5.3 and Kimi from that file, all from the same grading round.

| model | 3 judges | DeepSeek | GLM 5.3 | Kimi | 2-judge batch summary |
|---|---|---|---|---|---|
| Qwen 3.8 27B | **91.9** | 92.2 | 91.8 | 91.8 | 92.0 |
| GLM 5.3 Flash | **88.9** | 90.5 | 87.2 | 88.8 | 89.4 |
| DeepSeek V4.1 Flash | **86.5** | 87.9 | 84.8 | 87.0 | 87.6 |
| Apertus 1.5 70B | **3.7** | 3.7 | 3.7 | 3.6 | 3.6 |
| Mistral Small 3.2 | **33.5** | 35.7 | 32.4 | 32.6 | – |

The judge study's DeepSeek and GLM grades differ slightly from the two-judge batch because they were
regraded.

**Mistral Small 3.2** has its own code-off run, `code_off/…/batches/20261207T171158_473945Z` (the
baseline request, temperature 0). Its three grades above come from that batch, each judge with its own rubric,
like the other rows. On 2026-12-10 the run was imported into `validation_set_v1`
(`batches/imported_20261207T171158_473945Z`) and added to the judge study (see below).

Other baselines are not equivalent to code off:
- **Apertus 70B-thinking** has only `data/meta_harness/runs/c000_baseline/`. That run differs from code off:
  temperature 1.0, Kimi as the only judge, and the Apertus thinking fallback. It scores 3.2 %. (Mistral
  scored 25.2 % there.)
- **Kimi K3.1 Pro and Gemma 4** have only `data/benchmark_sets/benchmark_v2_pages/`, which contains none of
  the 12 validation exams.

These three models still need a `--code-exec off` run of their own.

### Judge study with Mistral answers (validation_set_v1, Kimi rubric), 2026-12-11
Nine judges grade five answer models with Kimi's rubric. The run added Mistral's code-off answers (above) to
the study's four earlier answer models.
- **Reused grades:** Kimi's existing grades of the Mistral run were copied in (same rubric, settings and
  prompt). DeepSeek's and GLM's existing grades used their own rubrics, so these two regraded with Kimi's.
  The other 48 answer sets were not regraded.
- **Coverage:** 539 of 540 cells. The missing cell is Apertus 8B on Mistral, AllgemeineMechanik/dwpi9eis: its
  output was invalid on all three passes.
- **Files:** script `data/benchmark_sets/validation_set_v1/run_judge_study_mistral.sh`, log
  `judge_study_mistral.log`, tables `judge_study_v1_kimi_rubric/` (`analysis.md`, `exam_scores.csv`).

Mean exam % (12 exams each; Apertus 8B on Mistral: 11). Reference = median of the nine judges per answer
set. Bias = mean(judge − reference) and spread = mean |judge − reference|, both over all five answer models.
r = correlation with the reference over the non-floor answer models (all except Apertus 70B).

| judge | Apertus 70B | DeepSeek V4.1 | **Mistral 3.2** | GLM 5.3 Flash | Qwen 3.8 | bias | spread | r |
|---|---|---|---|---|---|---|---|---|
| Kimi K3.1 Pro | 3.6 | 87.0 | 32.6 | 88.8 | 91.8 | −0.1 | 1.3 | 1.00 |
| GLM 5.3 | 3.4 | 86.8 | 32.7 | 87.1 | 92.2 | −0.5 | 1.5 | 1.00 |
| DeepSeek V4.1 Flash | 3.4 | 88.3 | 34.5 | 90.2 | 91.9 | +0.8 | 1.2 | 1.00 |
| Qwen 3.8 27B | 3.4 | 86.9 | 31.5 | 87.8 | 90.1 | −1.0 | 1.6 | 0.99 |
| Gemma 4 31B | 3.1 | 88.8 | 33.4 | 90.9 | 93.2 | +1.0 | 2.2 | 0.99 |
| Mistral Small 3.2 | 4.6 | 84.4 | 42.5 | 87.0 | 89.7 | +0.7 | 4.5 | 0.97 |
| Apertus 70B-thinking | 3.5 | 81.7 | 33.9 | 85.6 | 85.9 | −2.8 | 6.6 | 0.93 |
| gpt-oss-120b | 3.9 | 74.2 | 28.0 | 79.2 | 82.5 | −7.3 | 7.9 | 0.96 |
| Apertus 8B-thinking | 22.7 | 91.9 | 70.4 | 94.7 | 94.5 | +13.4 | 13.5 | 0.84 |
| *reference (median)* | 3.5 | 87.1 | 33.0 | 88.9 | 91.9 | | | |

How to read it:
- **The strong judges agree on a mid-range model too.** Kimi, GLM, DeepSeek, Qwen and Gemma give Mistral
  31.5–34.5 %. Kimi stays at the median (bias −0.1). Kimi, GLM and DeepSeek stay the judges.
- **Single exams are noisier for a weak model.** Per exam, the five strong judges are on average 8.0 points
  apart on Mistral's answers, against 4–6 for DeepSeek, GLM and Qwen answers. The largest gap on one exam
  is 21.7 points. Compare weak models over all 12 exams or by changed parts, not exam by exam.
- **Mistral favours its own answers.** As a judge it gives Mistral 42.5 % against the 33.0 % median and
  grades the other models slightly low: a family preference of +11.8 points, the only clear one in the
  study. GLM (−1.7), DeepSeek (+0.3) and Qwen (−0.8) show none.
- **gpt-oss is still the strict outlier** (28.0 % on Mistral, −7.3 bias). In free response it awards 69 %
  of the points; the others award about 79 % (non-floor answers).
- **Apertus 8B is unusable as a judge.** It gives Mistral 70.4 %.
- **Rubric choice barely matters for the benchmark judges.** On Mistral, own rubric vs Kimi's: DeepSeek
  35.7 vs 34.5 %, GLM 32.4 vs 32.7 %.

## Results (validation_set_v1, 12 exams, three judges), 2026-12-07
Batches are under `data/code_exec_harness/runs/<condition>/<model>/batches/`. Every row has one run per
condition at temperature 0 with default effort; code on means up to 4 code runs per problem.

| model | code off | code on | diff | code used | off batch | on batch (version) |
|---|---|---|---|---|---|---|
| Qwen 3.8 27B | 91.9 | 93.0 | +1.0 | 31/66 problems, 36 runs | judge-study table above | `20261207T144915_358423Z` (v2) |
| GLM 5.3 Flash | 88.9 | 89.7 | +0.8 (+0.2 without r2v80j3m) | 50/66, 59 runs | judge-study table above | `20261207T144525_419620Z` (v2) |
| Mistral Small 3.2 | 33.5 | 27.5 | **−6.0** | 45/66, 129 runs | `code_off/…/20261207T171158_473945Z` | `20261207T171822_370317Z` (v3) |

How to read it:
- For the strong models, code gives about +1 point, which is within single-run noise. Two exam-level outliers
  are not code effects:
  - **MathematischeMethodenderPhysikI/r2v80j3m, GLM +7.8:** in GLM's code-off (baseline) run, every formula of
    problem 5 is missing. The model wrote `\n` wherever LaTeX should be, apparently because the JSON
    response-format grammar does not let a lone backslash through. Across all baseline answers on this set it
    happened in 6 of 259 free-response parts (GLM), and 0 for Qwen and DeepSeek. Code mode does not use the
    format option, so it cannot hit this.
  - **PhysikIII/x7zpn2rc (GLM +15.2, Qwen +7.4):** the exam has few points, and problem 2 hit a time limit in
    the code-on runs and was answered at low effort. Qwen ran no code there at all.
- **Mistral:** code hurts. It loses on 8 of 12 exams, and all three judges agree (−5.6, −4.9, −7.6). About
  half of its code runs end in an error, its final answers are shorter (median free-response length 280 vs
  350 characters), and it spends turns fixing its own code.
- GLM's two −6.5 exams (AllgemeineMechanik/dwpi9eis, Elektrodynamik/z3y3vanm) have not been examined.
- Superseded runs: the version-1 batches `20261207T1359*` (GLM, Qwen, DeepSeek), and Mistral's first v2
  code-on batch `20261207T171158_432302Z`, abandoned because rate limits restarted its conversations, which
  led to version 3.

## Benchmark v2 (40 exams): code-on runs started 2026-12-07 23:03 on student-cluster1
These are version 3, graded by three judges, with each model at its v2 baseline settings and 2 exams × 2
problems at a time. Logs: `data/code_exec_harness/logs/benchmark_v2_code_on_v3_<model>.log`.

| model | code off: v2 baseline in `data/benchmark_sets/benchmark_v2_pages/` | code-on batch (`code_on_r4/<model>/batches/`) | extra arguments |
|---|---|---|---|
| Kimi K3.1 Pro | 95.3 | `20261207T220332_232297Z` | `--reasoning-effort high` |
| Qwen 3.8 27B | 92.4 | `20261207T220332_041161Z`: **stopped at 23:15, no answers**. The SwissAI-Research endpoint did not respond (a trivial request timed out after 60 s). Relaunch fresh once it responds. | |
| DeepSeek V4.1 Flash | 91.8 | `20261207T220332_113865Z` | |
| Gemma 4 31B | 66.7 | `20261207T220332_050888Z` | `--thinking on` |
| GLM 5.3 Flash | 91.5 | `20261207T221550_023209Z`: started 23:15 instead of Qwen, 1 exam × 2 problems at a time | `--exam-workers 1 --answer-workers 2` (GLM's default effort is high, as in its baseline) |

**Switched to version 4 at 23:35.** The four runs were stopped, then resumed with
`retry_unanswered.py --force`, which set each fingerprint to v4. The batches therefore mix versions:
- Problems finished before 23:35 are v3: Kimi 2 exams, DeepSeek 1, GLM 1, and a few problems of the exams
  in progress.
- Everything after that is v4. The problems in progress at the stop were answered again from scratch.
- Gemma's failed AllgemeineMechanik/5j8wyyn8 K1 was retried, and is recorded under `retries`.

Logs after the switch: `data/code_exec_harness/logs/benchmark_v2_code_on_v4_<model>.log`. To resume one of
these runs again, use `retry_unanswered.py --batch <batch folder> --force`.

Planned once Kimi and DeepSeek are done, to keep load off the RCP-AIaaS endpoint, which those two models
share with two of the judges:
- Mistral Small 3.2 (v2 baseline 35.5)
- Qwen 3.8 27B, again, once its endpoint responds (it will run on version 4)

Once each version-3 run finishes, its unanswered problems are retried with version 4 (`retry_unanswered.py`).

**2026-12-08 evening.** All four runs finished answering. Their ungraded exams (judges rate-limited) are being
graded one model at a time (`retry_unanswered.py --grade-only`, `logs/grade_chain.sh`). When that ends,
`logs/after_grading.sh` starts, in parallel and at 1 exam × 2 problems each:
- Gemma: its 3 exams in which every problem failed are answered again (`--only-empty-exams`);
- Qwen 3.8 27B on v4, a fresh batch (its endpoint answers again);
- Mistral Small 3.2 on v4.

Apertus 70B (4.4) and 70B-thinking (8.5) are skipped: their baselines are too low to measure an effect.

## Commands (from the repository root)
```bash
export PYTHONPATH=src
.venv/bin/python -m unittest tests.test_code_exec_harness                 # offline tests
.venv/bin/python src/code_exec_harness/run.py --model M --code-exec on --dry-run
# A/B on the validation set: run both conditions in parallel; --judges kimi = meta-harness grading (cheaper)
.venv/bin/python -u src/code_exec_harness/run.py --model M --code-exec on  --exam-workers 2 &
.venv/bin/python -u src/code_exec_harness/run.py --model M --code-exec off --exam-workers 2 &
.venv/bin/python src/code_exec_harness/run.py --model M --code-exec on --resume data/code_exec_harness/runs/code_on_r4/<model>/batches/<id>
# after a batch has stopped: re-answer its unanswered problems with the current version, then regrade
.venv/bin/python -u src/code_exec_harness/retry_unanswered.py --batch <batch folder> --dry-run
nohup .venv/bin/python -u src/code_exec_harness/retry_unanswered.py --batch <batch folder> --workers 2 > <log> 2>&1 &
```
