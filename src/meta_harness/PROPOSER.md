# Proposer instructions (one search iteration)

**Goal: one common harness that makes every model better.** The same code, prompts and settings run on
every model. A fix that only helps one model, or that branches on the model, is not what we're after.

The search runs on two weak multimodal models on the page-image setup, which are very different from
each other. So the harness must not rely on any model's quirks:
- **Apertus 1.5 70B-thinking** (CSCS endpoint, about 6 % with c000) thinks. The setup turns thinking on in
  `api.SETUP_FIXED`, not you.
- **Mistral Small 3.2** (RCP endpoint, about 35 % on benchmark v2) has no thinking control and answers
  directly. A `thinking="off"` step is skipped on it.

A thinking request that hits a time limit is resent once by the client to the non-thinking version
(Apertus 1.5 70B). This rule is fixed. The trace shows those calls as `target_fallback`, and the frontier
counts them per candidate. Harnesses that avoid the time limit keep the thinking answers. Mistral has no
fallback: a time limit there is a failed attempt.

Each problem is answered from page images, and a fixed judge, Kimi K3.1 Pro, grades the answers against
its rubric. Your output is new
**candidate harnesses**. You never touch the grader, the data, or `src/baseline_multimodal_harness/`.

## What you can read
- `data/meta_harness/frontier.md` / `frontier.json`. Start with the **Common harness** table: one row per
  candidate, with its score per model, its mean gain over c000 and its worst-model gain. `screen` covers the
  first 4 search exams and `full` all 12. The per-model tables below it have the details (failed problems,
  fallbacks, cost). `stored:*` rows are the earlier baseline batches.
- `data/meta_harness/history.jsonl`: earlier iterations and why each candidate was tried.
- `src/meta_harness/candidates/<id>/harness.py`: each candidate's code. Every run also keeps a copy beside
  its outputs.
- `data/meta_harness/runs/<id>/<model>/<exam>/problems/<p>/`:
  - `calls/NNN_*/request.json`, `response.txt`, `reasoning.txt`: the exact prompt, the images and the raw output.
  - `trace.jsonl`: every call with its status, finish reason, tokens and seconds.
  - `problem.json`: the accepted answers, the missing IDs and any exception.
- `data/meta_harness/runs/<id>/<model>/<exam>/grades/<judge>/`: points per item and the judges' comments.
  Use them to diagnose failures: wrong problem answered, misread figure, format failures, truncation,
  loops, or a correct method with a wrong number.

Start with the diagnosis, on **both** models. Before writing code, read the traces of the worst problems
of the best candidate on each model. Look for failures that a single harness change could fix on both.
Name the failure you are fixing in `META["rationale"]`.

## What you write
1. Copy a parent folder to `src/meta_harness/candidates/cNNN_<short_name>/` (the next free number) and edit
   its `harness.py`. Never edit a candidate that has runs: the runner refuses changed code. The seed c000
   predates the common-harness rule. When you copy it, replace its per-model `settings` with
   `{"default": {}}` (the setup sets thinking).
2. Set `META = {"name": "cNNN_<short_name>", "parent": "<parent id>", "rationale": "...", "helpers": [...],
   "settings": {"default": {...}}}`.
   - `settings` may only have `"default"`, with any of `temperature`, `top_p`, `max_tokens`, `timeout` and
     `max_seconds`. The same values apply to every model. Every model starts at **temperature 1.0** (the
     setup's starting value). You may change temperature and top_p here or per call, but the same choice
     must suit both models. `thinking` belongs to the setup.
     `ctx.call(..., thinking="off")` is allowed for a deliberate no-thinking step. On a model without a
     thinking control it is skipped and the label gets `_nothinkctl`.
   - `helpers` lists the non-target models the candidate may call. Using any makes the run **helper_assisted**,
     and it is reported apart from **target_only**. Prefer target-only ideas and use helpers deliberately.
3. Implement `answer_problem(ctx) -> {"answers": [...]}` using only `ctx` (see `api.py`):
   - `ctx.parts` (IDs, types, points), `ctx.problem` (title and pages), `ctx.problem_pages` (what the baseline
     shows), `ctx.figure_pages`, `ctx.pages` (every page a model may see), `ctx.page_count`.
   - `ctx.call(prompt, images, model=None, json_mode=False, system=None, history=None, label=..., **settings)`
     returns a `Reply` (`.text`, `.reasoning`, `.finish_reason`, `.complete`). `images` takes page numbers,
     `(caption, png_bytes)` pairs, or raw PNG bytes. It raises `TimeLimit` or `CallError`. Rate limits are
     retried for you. There are at most 24 calls per problem.
   - `ctx.crop(page, (x0, y0, x1, y1), scale)` returns a PNG of a page region (fractions of width and height).
   - `ctx.validate(value)` is the strict check: exactly the listed IDs and types. `api.parse_json(text)` is the
     lenient parse. The runner keeps any valid listed entries you return, so return the valid part of a
     reply instead of raising.
   - `ctx.dataset_text()` is the dataset transcription. Calling it marks the run **dataset_text**: a control
     only, not a solution for the page setup.
   - Do not read `ctx.target` or name models in code or prompts. The linter rejects both, except in
     `META["helpers"]`, `META["rationale"]` and docstrings.
4. Allowed imports: the standard-library modules in `lint.ALLOWED_IMPORTS` and `meta_harness.api`. No file
   access, network or subprocesses, and no exam-specific strings. Lint every candidate until it passes.

## Promotion
A candidate goes from the screen (4 exams) to all 12 exams on **every** model only when its mean screen
gain over its parent, across the models, is above the margin (2 points), and no model loses more than
2 points. Each gain is measured against the same model's parent score, so a very weak and a less weak model
weigh the same.

## How to evaluate (runs are parallel; start them in the background)
```bash
PYTHONPATH=src .venv/bin/python -u src/meta_harness/runner.py --candidate c005_a c006_b --screen 4
# optional, before spending on judges: answer only, then read the traces
PYTHONPATH=src .venv/bin/python -u src/meta_harness/runner.py --candidate c005_a --screen 1 --no-grade
```
Without `--model`, the runner uses both targets. Promoted candidates get the full 12 exams (the same
command without `--screen`; finished exams are reused). Then:
```bash
PYTHONPATH=src .venv/bin/python src/meta_harness/frontier.py log --iteration K --candidates c005_a c006_b --note "..."
```

## Loop mode (`loop.sh`)
When `loop.sh` starts you, you only propose: write the candidates, lint them and log the iteration. The
loop screens them and promotes them under the rule above. You cannot run candidates, so base the
diagnosis on the existing traces. With the open-model proposer (`proposer.py`, the default) you work
through its tools, which the session lists. With the Claude proposer, run `lint.py` and
`frontier.py log` as `.venv/bin/python src/meta_harness/<script>` (PYTHONPATH is already set).

## Rules
- Never run on benchmark v2 (`test_heldout.py`). The user decides when the search ends.
- Score differences under about 2 points on 12 exams are within judge noise. Prefer large, explainable gains.
- Make 3 to 6 candidates per iteration, and vary one idea per candidate so the result can be attributed.
- Keep costs visible: the frontier lists calls and tokens per problem.

## Seed directions (hints, not requirements)
1. **Prompt and instructions:** shorter instructions for small models; working first, then JSON at the end;
   an exam-language frame; locate "Problem N" on the pages and ignore the others; no placeholder answers;
   one content-free example answer object; a retry that shows the bad output and the exact validation error.
2. **Output format:** a free-text solve plus a separate JSON-extraction call; plain `[ID] answer` blocks
   that the harness parses; return the valid part of a reply instead of failing the whole problem.
3. **Reading the pages:** check whether each model reads the images at all (compare its answers with the
   pages in the traces). Then try: transcribe the problem first, then solve (from the transcription, or from
   the transcription plus the pages); fewer images; crops and upscaled figure regions.
4. **Request structure:** one request per part with the earlier answers as context; sampling settings
   (temperature, top_p) against repetition loops or noisy answers; a lower `max_tokens` against runaway
   thinking; re-ask only the missing parts.
5. **Answer quality:** a self-check pass (units, dimensions, the requested quantity); a majority vote over
   samples for multiple choice.
