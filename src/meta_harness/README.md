# Meta-harness search (page-image setup, weak models)

An automated search over **answering harnesses** for the models that score low on the page-image benchmark,
in the style of Meta-Harness. A proposer agent reads the code, the scores and the full traces of every
earlier candidate, following [PROPOSER.md](PROPOSER.md). Since 2026-11-30 the proposer is an open model, Kimi
K3.1 Pro (the judges' deployment), driven by `proposer.py`, so the whole loop runs on open models.
`PROPOSER=claude` switches back to Claude Code. It writes new candidates as code. A fixed
runner answers the search set with each one and grades it with the unchanged benchmark grader.

| model (v2 pages, baseline per-problem harness) | score |
|---|---|
| Apertus 1.5 70B | 4.4 % (validation_set_v1: 3.6 %) |
| Apertus 1.5 70B-thinking | 8.5 % (53 % of problems at fallback) |
| Gemma 4 31B | ~67 % provisional (24 % fallback, 26/303 unanswered) |
| strong models (GLM 5.3 Flash, Qwen 3.8, DeepSeek, Kimi) | 91–95 % |

**Rules**
- `src/baseline_multimodal_harness/` and its outputs are never modified. This package imports its read-only
  helpers and its grader (`eval.grade_exam`, `run_benchmark.JUDGE_DEFAULTS`). **The search grades with Kimi
  K3.1 Pro alone** (`runner.JUDGES_USED`, user, 2026-11-30), using the rubric Kimi derived itself. That's a
  third of the benchmark's grading requests, and each run folder records it. `test_heldout.py` grades with
  the benchmark's three judges, so final scores compare with the baseline batches.
- The seed `candidates/c000_baseline/` is a copy of the baseline's per-problem prompt and retry loop. A unit
  test checks that its prompt equals `per_problem.problem_prompt(..., "pages")`. Every later candidate is a
  copy of its parent with edits. Once a candidate has runs, its code is fixed: the runner checks its hash.
- Search set: `data/prepared_solutions/validation_set_v1.txt` (12 exams). Held-out: benchmark v2 pages
  (40 exams), used once at the end through `test_heldout.py`.
- **Search models (user, 2026-11-28):** the two weak ones, Apertus 1.5 70B-thinking (thinking on) and
  Mistral Small 3.2 (no thinking control). Setup rule (user, 2026-11-27), in `api.THINKING_FALLBACK` and
  applied to every candidate: a thinking request that hits a time limit is resent once to the non-thinking
  version (Apertus 1.5 70B). Mistral has no fallback. A time limit is the time
  budget, or a stream dropped after 240 s or more (the CSCS endpoint cuts streams at about 300 s).
  Fallback calls are logged as `target_fallback`. The frontier counts the problems that needed one, and
  the run stays `target_only`. `candidate.json` stores this rule (`api.POLICY`), and a folder run under
  another rule is refused.
- **One common harness (user, 2026-11-28).** The search looks for a single harness that improves every
  model, not per-model tricks:
  - `lint.check_common` rejects `ctx.target`, model names in code or prompts, and per-model settings in
    every candidate except the seed c000. The setup's `api.SETUP_FIXED` sets thinking per model.
  - `frontier.py promote` promotes a candidate to all 12 exams on every model when its mean screen gain over
    its parent across the models exceeds the margin and no model loses more than the margin.
  - `frontier.md` opens with a "Common harness" table.
  - **Every model starts at temperature 1.0 (user, 2026-11-30)**: `api.SETUP_DEFAULTS`, in `api.POLICY`
    version 3. Candidates may change temperature and top_p in `META["settings"]["default"]` or per call;
    thinking stays fixed (`api.SETUP_FIXED`).
  - Archives in `data/meta_harness_archive/`, packed on 2026-12-10 into `data/meta_harness_archive_20261210.tar.gz`
    (file quota; `tar -xzf` in `data/` restores the folder):
    - `20261128_iteration1_gemma/`: a first iteration on Apertus-thinking and Gemma 4 31B.
    - `20261130_claude_proposer_temp0/`: 2 full iterations and a partial third, on Apertus-thinking and Mistral
      at temperature 0 with Claude as the proposer. The best was c008_part_groups, +15.9 points mean on 12
      exams. None of its runs carry over to temperature 1.0.
  - The final test (`test_heldout.py`) runs the search models plus any `HELDOUT_MODELS`: weak models that are
    never searched (none chosen yet). Strong models are not tested. Each model is compared with c000 on the
    same 40 exams.
- Every score carries a **condition**:
  - `target_only`: only the model under test was called.
  - `helper_assisted`: some call went to a helper the candidate declared in `META["helpers"]`.
  - `dataset_text`: the candidate read the dataset transcription; this is a control.

## Text search (`META_HARNESS_MODE=text`, user, 2026-12-05)
The same method on the benchmark's **text input** (`per_problem.problem_text`: the transcription with the page
map m5 figure descriptions), so the text and page-image results come from one protocol: same search set
(`validation_set_v1`, screen 4, promotion rule), same proposer (Kimi K3.1 Pro), same search judge (Kimi alone),
temperature 1.0 at the start, and the same held-out test (benchmark v2, three judges).
- Set `META_HARNESS_MODE=text` for every script (runner, frontier, lint, proposer, test_heldout, loop.sh).
  `mode.py` then switches the folders: candidates in `src/meta_harness/candidates_text/`, runs, frontier and
  iterations in `data/meta_harness_text/`, held-out results in `data/benchmark_sets/benchmark_v2_meta_harness_text/`,
  proposer instructions `PROPOSER_TEXT.md`. Without the variable everything is as before (pages).
- Targets: Apertus 1.5 70B **without thinking** (`api.SETUP_FIXED`, a call cannot switch it on) and Mistral
  Small 3.2. Held out: Gemma 4 31B (`test_heldout.HELDOUT_MODELS`), thinking on as in pages.
- A candidate reads the problem with `ctx.problem_text()`; there are no page images (`ctx.problem_pages` is empty
  and `ctx.page_png` refuses every page). The seed `candidates_text/c000_baseline` sends exactly the
  benchmark's text prompt (unit test against `per_problem.problem_prompt(..., "text")`).
- The two proposers never read each other's candidates (`proposer.HIDDEN`). The text loop uses the open-model
  proposer only. `api.POLICY` gains an `input` entry in text mode only, so the pages runs stay valid.
- Windows: `frontier.py` locks with `msvcrt` when `fcntl` is missing; `loop.sh` takes `PY=<python>` and runs under
  Git Bash (`.gitattributes` keeps `*.sh` at LF line endings).
```bash
META_HARNESS_MODE=text PY=<python> src/meta_harness/loop.sh 10 > data/meta_harness_text/loop.log 2>&1
META_HARNESS_MODE=text python -u src/meta_harness/test_heldout.py --candidate c000_baseline cBEST --confirm
```

## Commands (from the repository root)
```bash
export PYTHONPATH=src
# local only: lint, page maps, the first request each candidate would send
.venv/bin/python src/meta_harness/runner.py --candidate c000_baseline --model CSCS-Inference/swiss-ai/Apertus-v1.5-70B --screen 1 --dry-run
# every candidate x model pair runs in parallel; --screen 4 = first 4 search exams
.venv/bin/python -u src/meta_harness/runner.py --candidate c000_baseline c001_x \
    --model CSCS-Inference/swiss-ai/Apertus-v1.5-70B CSCS-Inference/swiss-ai/Apertus-v1.5-70B-thinking CSCS-Inference/google/gemma-4-31B-it --screen 4
.venv/bin/python src/meta_harness/frontier.py                    # leaderboard -> data/meta_harness/frontier.md
.venv/bin/python src/meta_harness/lint.py                        # all candidates
.venv/bin/python -m unittest tests.test_meta_harness             # offline tests
# unattended search: Kimi K3.1 Pro proposes (proposer.py; PROPOSER=claude for Claude Code), the script evaluates
setsid nohup src/meta_harness/loop.sh 5 > data/meta_harness/loop.log 2>&1 < /dev/null &   # detached; STOP file ends it;
#   an iteration cut off (e.g. by the Sunday-midnight reboot) is resumed on the next launch
src/meta_harness/loopctl.sh status     # host, PID, process group, phase, iteration, child PIDs (data/meta_harness/loop_state.json)
src/meta_harness/loopctl.sh stop       # soft stop after the current phase;  loopctl.sh kill: stop now (whole process group)
# end of search only, once:
.venv/bin/python -u src/meta_harness/test_heldout.py --candidate c000_baseline cBEST --confirm   # search models (+ HELDOUT_MODELS)
```
Parallelism: `--exam-workers` (exams per pair, default 2), `--answer-workers` (problems per exam, default 2),
`--grade-workers` (exams being graded at the same time across the process, default 4) and
`--max-inflight CSCS-Inference=2 RCP-AIaaS=2` (answer requests in flight per provider, shared by all pairs of
one process; default 2 each). Answered exams wait for grading in their own queue and free their exam worker, so
grading never blocks answering. The endpoints allow about 15 requests per minute. With higher values on
2026-11-27, three runner processes got mostly HTTP 429. A problem that exhausts its 429 waits counts as a
failed attempt, so contention can lower a score.
HTTP 429/5xx are retried after 30–300 s waits, as in the baseline. `--no-grade` answers without judges, so
the traces can be checked first. Reruns reuse finished problems and grades. An interrupted problem is moved
aside (`*.stale_<time>`) and redone. A failed grading (for example the judge's 880 s request budget on a large
problem) is retried up to `runner.GRADE_ATTEMPTS` (3) times. Each retry reuses every problem grade already
saved, so only the failed problems are graded again (2026-12-03; the 10 exams that had failed before were
regraded this way, logs in `data/meta_harness/regrade_20261203/`).

## Layout
```
src/meta_harness/
  api.py          Context given to candidates: parts, pages, crops, ctx.call (logged, model-gated, retried)
  runner.py       candidate x model x exams -> answers, traces, grades, score.json (parallel)
  frontier.py     leaderboard + Pareto (score vs completion tokens per problem), iteration log
  lint.py         static checks: allowed imports, no file/network access, no exam content in strings
  test_heldout.py one-off held-out evaluation on benchmark v2
  PROPOSER.md     the proposer's instructions, search space included
  proposer.py     the open-model proposer: Kimi K3.1 Pro with sandboxed tools (read src/meta_harness and
                  data/meta_harness only; write new candidates only; lint; log the iteration)
  loopctl.sh      status / stop / kill of a running loop
  candidates/<id>/harness.py   META + answer_problem(ctx)
data/meta_harness/
  runs/<id>/<model>/{candidate.json, harness.py, score.json, <course>/<exam>/...}
  frontier.json, frontier.md, history.jsonl
data/benchmark_sets/benchmark_v2_meta_harness/<id>/<model>/...      held-out results
```
Inside an exam folder: `problems/<p>/calls/NNN_<label>/{request.json, response.txt, reasoning.txt, reply.json}`,
`problems/<p>/{trace.jsonl, problem.json}`, `answers.json`, `provenance.json`, and `grades/` (as in the
benchmark). The runner keeps every valid listed entry a candidate returns, so a problem can be `partial`.
A problem with no valid entries is `failed` and scores 0. An exam with no answers at all scores 0 without
grading.
