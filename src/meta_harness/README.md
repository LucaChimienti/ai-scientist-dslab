# Meta-harness (harness lift for weak models)

Design, exam split and rules: `docs/decisions.md`, entry 2026-11-28 "meta-harness experiment".

| File | Role |
|---|---|
| `interface.py` | What a harness gets: `solve(problem, model, tools)`; the budgeted `Model` (only the target model; 8 calls, 200k tokens, 900 s model time per problem; rate limits retried for free), `Tools` (sandboxed Python, JSON parsing, answer validation, baseline prompt) |
| `sandbox.py` | Model-written Python in a separate process: no keys, temp folder, 30 s, audit hook refusing file access outside the interpreter and temp folder, sockets and subprocesses (a guard rail, not a security boundary) |
| `static_check.py` | Runs before any harness: import allowlist, no file/OS/network/exec/private attributes, no 8-word passage of any prepared exam's questions, solutions, rubrics or page maps |
| `runner.py` | One harness x one model x an exam list: answers per problem, grades with DeepSeek + GLM 5.3 (`eval.grade_exam`), writes scores, traces and per-problem judge feedback; resumable |
| `loop.py` | Workspace, seeds (`--init`), and the Kimi K3.1 Pro proposer loop with workspace tools (list, read, grep, write candidate, smoke test, notes) |
| `seeds/` | Hand-built harnesses: baseline, majority vote, self-check, plan-then-solve, sympy tool |

```bash
# one harness, one model (resumable; rerun the same command)
PYTHONPATH=src python -u src/meta_harness/runner.py --harness src/meta_harness/seeds/baseline.py \
  --model RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506 \
  --exams data/prepared_solutions/meta_search_v1.txt --out data/meta_harness/runs/baseline

# seeds into the workspace, evaluated for Apertus and Mistral; then the proposer loop
PYTHONPATH=src python -u src/meta_harness/loop.py --workspace data/meta_harness/search_v1 --init
PYTHONPATH=src python -u src/meta_harness/loop.py --workspace data/meta_harness/search_v1 --iterations 20

# check a harness file by hand
PYTHONPATH=src python src/meta_harness/static_check.py path/to/harness.py
```

Everything under `data/meta_harness/` is git-ignored and holds exam content (traces, judge feedback): only
open models on the Swiss AI endpoint may read it. Offline tests: `tests/test_meta_harness.py` (stub model,
fake exam, scripted proposer; no API calls).
