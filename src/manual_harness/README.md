# Manual post-stage harnesses (verify → decide)

Hand-designed candidates that revise a **saved** meta-harness run instead of answering from scratch. They run
alongside the search loop without touching it: own code folder, own output folder, and the proposer never sees them.

- Source run: `data/meta_harness/runs/c027_grounded_serializers/<model>/` (read only): its answers are stage A,
  its Kimi grades are the control, and its calls count against the same 24-call cap per problem.
- Output: `data/manual_harness/runs/<candidate>/<model>/`, summary in `data/manual_harness/summary.md`.
- Nothing in `src/meta_harness/`, `src/baseline_multimodal_harness/` or `data/meta_harness/` is changed.
  `run.py` refuses an `--out-root` inside `data/meta_harness/`.

## Post-stage (m001_verify_decide)
```
A. PRIOR      saved c027 answers (problems c027 failed stay failed)
B. EXTRACT    1 call, thinking off, JSON check sheet per part: final result; for free response also
              expr (SymPy syntax), symbol units, expected unit, given values, claimed number
C. TOOLS      tools.py, no model: parse / dimensions / numeric (1 %) / finite → pass | fail | n/a
D. VERIFY     1 call, fresh context: pages + final results + tool results, no derivation →
              ok | suspect | wrong with issue + evidence (tool | recomputation | reading); no concrete issue → ok
E. GATE       free response flagged on suspect/wrong or a failed tool check; MC only on "wrong"
F. DECIDE     1 call + 1 serializer, solver view (pages + own answer + feedback): KEEP | REVISE per flagged part
G. GUARD      revert an empty revision, invalid MC labels, or one that fails a tool check that passed before
```
2 new calls when nothing is flagged, 4 otherwise. If fewer calls are left under the cap, the problem is skipped.

| candidate | tools | verifier | isolates |
|---|---|---|---|
| m001_verify_decide | ✓ | ✓ | the full idea |
| m002_tools_only | ✓ | – | value of the verifier (tool failures alone flag parts) |
| m003_verifier_only | – | ✓ | value of the tools (guard checks validity only) |
| m004_verify_decide_v2 | ✓ | ✓ | v2 of m001 after its step-2 screen (see its docstring): stricter extraction with a natural-units switch, flags only on "wrong" or a failed tool check, KEEP by default with a quoted error required to revise, bare JSON lists accepted |

m001–m003 are identical except for `MODE` and `META`; m004 is a copy of m001 with the v2 changes.

## Rules
- The loop's lint and its one-harness rule apply, with **one exception**: candidates may import
  `manual_harness.tools`. It is deterministic SymPy code with no file, network or model access. Expressions are
  parsed from a character and name whitelist, without evaluation first, and exponents above 64 are refused
  (a huge power would hold the GIL past any timeout). The exception is recorded in every `candidate.json`.
- Condition `target_only`, api.POLICY, thinking fallback and Kimi-only grading are the loop's.
- `candidate.json` pins the harness code, `tools.py` and the source run by hash: change any of them → new ID.
- Grading: before an exam is graded, the source run's saved problem grades are copied in where the grading
  request is byte-identical, so only problems with a changed answer go to the judge again.

## Commands (from the repository root)
```bash
export PYTHONPATH=src
.venv/bin/python -m unittest tests.test_manual_harness                       # offline tests
.venv/bin/python src/manual_harness/run.py --candidate m001_verify_decide m002_tools_only m003_verifier_only --dry-run
# step 2: inspect check sheets and flag rates, no grading
.venv/bin/python -u src/manual_harness/run.py --candidate m001_verify_decide \
    --model RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506 --screen 2 --no-grade
# step 3: all 12 validation exams, both search models (defaults: 1 request in flight per provider, 1 exam at a time)
.venv/bin/python -u src/manual_harness/run.py --candidate m001_verify_decide m002_tools_only m003_verifier_only
.venv/bin/python src/manual_harness/run.py --summary                          # rebuild the comparison table
```
Reruns resume: finished problems and grades are reused.
