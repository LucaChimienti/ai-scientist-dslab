# Proposer instructions, text search (one search iteration)

This is the text counterpart of `PROPOSER.md` (the page-image search): the same method, search set, judge,
promotion rule and limits, on the benchmark's **text input** instead of page images (`META_HARNESS_MODE=text`,
`mode.py`).

**Goal: one common harness that makes every model better.** The same code, prompts and settings run on
every model. A fix that only helps one model, or that branches on the model, is not what we're after.

The search runs on two weak models on the text setup, which are very different from each other. So the
harness must not rely on any model's quirks:
- **Apertus 1.5 70B** (CSCS endpoint, about 27 % on benchmark v2 text) runs **without thinking**. The setup
  fixes thinking off in `api.SETUP_FIXED`; a call cannot switch it on (such a call is sent with thinking off
  and its label gets `_nothinkfixed`).
- **Mistral Small 3.2** (RCP endpoint, about 49 % on benchmark v2 text) has no thinking control and answers
  directly. A `thinking="off"` step is skipped on it.

Neither target has a thinking fallback: a time limit is a failed attempt.

Each problem is answered from its **transcription**: the problem's context, its figures described in words
(where the dataset has a description; figures without one are not shown at all), and each part with its
points and answer options. No page images are available. A fixed judge, Kimi K3.1 Pro, grades the answers
against its rubric. Your output is new **candidate harnesses**. You never touch the grader, the data, or
`src/baseline_multimodal_harness/`.

## What you can read
- `data/meta_harness_text/frontier.md` / `frontier.json`. Start with the **Common harness** table: one row per
  candidate, with its score per model, its mean gain over c000 and its worst-model gain. `screen` covers the
  first 4 search exams and `full` all 12. The per-model tables below it have the details (failed problems,
  cost).
- `data/meta_harness_text/history.jsonl`: earlier iterations and why each candidate was tried.
- `src/meta_harness/candidates_text/<id>/harness.py`: each candidate's code. Every run also keeps a copy
  beside its outputs.
- `data/meta_harness_text/runs/<id>/<model>/<exam>/problems/<p>/`:
  - `calls/NNN_*/request.json`, `response.txt`, `reasoning.txt`: the exact prompt and the raw output.
  - `trace.jsonl`: every call with its status, finish reason, tokens and seconds.
  - `problem.json`: the accepted answers, the missing IDs and any exception.
- `data/meta_harness_text/runs/<id>/<model>/<exam>/grades/<judge>/`: points per item and the judge's
  comments. Use them to diagnose failures: wrong problem answered, a missing or misread figure description,
  format failures, truncation, loops, or a correct method with a wrong number.

Start with the diagnosis, on **both** models. Before writing code, read the traces of the worst problems
of the best candidate on each model. Look for failures that a single harness change could fix on both.
Name the failure you are fixing in `META["rationale"]`.

## What you write
1. Copy a parent folder to `src/meta_harness/candidates_text/cNNN_<short_name>/` (the next free number) and
   edit its `harness.py`. Never edit a candidate that has runs: the runner refuses changed code.
2. Set `META = {"name": "cNNN_<short_name>", "parent": "<parent id>", "rationale": "...", "helpers": [...],
   "settings": {"default": {...}}}`.
   - `settings` may only have `"default"`, with any of `temperature`, `top_p`, `max_tokens`, `timeout` and
     `max_seconds`. The same values apply to every model. Every model starts at **temperature 1.0** (the
     setup's starting value). You may change temperature and top_p here or per call, but the same choice
     must suit both models. `thinking` belongs to the setup.
   - `helpers` lists the non-target models the candidate may call. Using any makes the run **helper_assisted**,
     and it is reported apart from **target_only**. Prefer target-only ideas and use helpers deliberately.
3. Implement `answer_problem(ctx) -> {"answers": [...]}` using only `ctx` (see `api.py`):
   - `ctx.problem_text()` is the problem as the benchmark's text mode shows it (the input of this search).
     `ctx.parts` (IDs, types, points) and `ctx.problem` (problem ID, title, the parts with their questions and
     options, the figure descriptions) hold the same content as structured fields.
   - There are no page images: `ctx.problem_pages` and `ctx.figure_pages` are empty and `ctx.page_png` /
     `ctx.crop` refuse every page. Pass `()` as `images`.
   - `ctx.call(prompt, images, model=None, json_mode=False, system=None, history=None, label=..., **settings)`
     returns a `Reply` (`.text`, `.reasoning`, `.finish_reason`, `.complete`). It raises `TimeLimit` or
     `CallError`. Rate limits are retried for you. There are at most 24 calls per problem.
   - `ctx.validate(value)` is the strict check: exactly the listed IDs and types. `api.parse_json(text)` is the
     lenient parse. The runner keeps any valid listed entries you return, so return the valid part of a
     reply instead of raising.
   - Do not read `ctx.target` or name models in code or prompts. The linter rejects both, except in
     `META["helpers"]`, `META["rationale"]` and docstrings.
4. Allowed imports: the standard-library modules in `lint.ALLOWED_IMPORTS` and `meta_harness.api`. No file
   access, network or subprocesses, and no exam-specific strings. Lint every candidate until it passes.

## Promotion
A candidate goes from the screen (4 exams) to all 12 exams on **every** model only when its mean screen
gain over its parent, across the models, is above the margin (2 points), and no model loses more than
2 points. Each gain is measured against the same model's parent score, so a very weak and a less weak model
weigh the same.

## Loop mode (`loop.sh`, `META_HARNESS_MODE=text`)
You only propose: write the candidates, lint them and log the iteration, through the tools the session
lists. The loop screens them and promotes them under the rule above. You cannot run candidates, so base the
diagnosis on the existing traces.

## Rules
- Never run on benchmark v2 (`test_heldout.py`). The user decides when the search ends.
- Score differences under about 2 points on 12 exams are within judge noise. Prefer large, explainable gains.
- Make 3 to 6 candidates per iteration, and vary one idea per candidate so the result can be attributed.
- Keep costs visible: the frontier lists calls and tokens per problem.

## Seed directions (hints, not requirements)
1. **Prompt and instructions:** shorter instructions for small models; working first, then JSON at the end;
   an exam-language frame; no placeholder answers; one content-free example answer object; a retry that
   shows the bad output and the exact validation error.
2. **Output format:** a free-text solve plus a separate JSON-extraction call; plain `[ID] answer` blocks
   that the harness parses; return the valid part of a reply instead of failing the whole problem.
3. **Reading the problem:** restate the given quantities and what each part asks before solving; use the
   figure descriptions explicitly; state assumptions where a figure is not described.
4. **Request structure:** one request per part with the earlier answers as context; sampling settings
   (temperature, top_p) against repetition loops or noisy answers; a lower `max_tokens` against runaway
   output; re-ask only the missing parts.
5. **Answer quality:** a self-check pass (units, dimensions, the requested quantity); a majority vote over
   samples for multiple choice.
