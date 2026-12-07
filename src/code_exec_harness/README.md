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

The judge study's DeepSeek and GLM grades differ slightly from the two-judge batch because they were
regraded.

Other baselines are not equivalent to code off:
- **Mistral Small 3.2 and Apertus 70B-thinking** have only `data/meta_harness/runs/c000_baseline/`. That run
  differs from code off: temperature 1.0, Kimi as the only judge, and the Apertus thinking fallback. The
  scores are 25.2 % for Mistral and 3.2 % for Apertus.
- **Kimi K3.1 Pro and Gemma 4** have only `data/benchmark_sets/benchmark_v2_pages/`, which contains none of
  the 12 validation exams.

All four of these models need a `--code-exec off` run of their own.

## Commands (from the repository root)
```bash
export PYTHONPATH=src
.venv/bin/python -m unittest tests.test_code_exec_harness                 # offline tests
.venv/bin/python src/code_exec_harness/run.py --model M --code-exec on --dry-run
# A/B on the validation set: run both conditions in parallel; --judges kimi = meta-harness grading (cheaper)
.venv/bin/python -u src/code_exec_harness/run.py --model M --code-exec on  --exam-workers 2 &
.venv/bin/python -u src/code_exec_harness/run.py --model M --code-exec off --exam-workers 2 &
.venv/bin/python src/code_exec_harness/run.py --model M --code-exec on --resume data/code_exec_harness/runs/code_on_r4/<model>/batches/<id>
```
