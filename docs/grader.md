# Rubric grader (`src/grade_answers.py`, config `configs/grader_v1_1.json`)

Status 2026-10-29: **g1.1 is the default** (judges think before scoring; test below). g1.0 (`configs/grader_v1.json`,
no thinking) was built and validated on 3 v0 answer runs on 2026-10-27.
Design: `docs/decisions.md` (Benchmark design v1, judges revised 2026-10-27).

## What it is
A text adaptation of Devos' `command_line_scoring` grader (`external/command_line_scoring`, branch
`openai-compatible-endpoints`, toolkit `EXAM_TOOLKIT_1.0.0`). His `score_exams.py` sends the rubric PDF and
one student PDF through the OpenAI Responses API; the Swiss AI endpoint has no PDF input, so the tool cannot
run as a black box. We keep his grading contract and replace only the transport:

| | Devos | ours |
|---|---|---|
| criteria | `rubric_manifest.json` items (label, name, max, score mode, dependencies, notes) | built per problem from our rubric steps with his `exam_common.Item` (one item per step; MC part = one `allowed {0, max}` item with the key) |
| prompt | `prompt.template.txt` + manifest JSON | same template, reading/evidence wording adapted from PDF/handwriting to a typed text answer (`GRADER_TEMPLATE`), same manifest block |
| input | rubric PDF + student PDF | Document 1: problem statement, per part question, official solution, correct final answer; Document 2: the model's full reply |
| output | `{grades: [{rubric_item, rubric_name, max_points, awarded_points, explanation}], human_review_recommended, human_review_reason}`, strict JSON schema | identical (his `output_schema`) |
| validation | `validate_result` (one grade per item, in order, exact names/maxima, score grid, flag ↔ reason) | identical (his function); an invalid result is fed back to the judge, up to 3 attempts |
| transport | Responses API, Azure/OpenAI | `chat/completions` with strict `json_schema`, Swiss AI endpoint only (open models; rule: no solutions to closed APIs) |

Granularity: one judge call per problem, covering the parts that judge grades (answers are also one reply per
problem, so dependencies and follow-through are visible). Score mode `step` with step 0.5 when the step's
points are a multiple of 0.5, else `continuous`; 0-point steps are skipped (his schema needs max > 0).
Dependencies: the steps of the parts listed in `depends_on`. Exam-level note (config `exam_notes`):
follow-through credit, typed answer with a FINAL ANSWERS block, numerical results within ~2 % count.
A truncated reply is marked as cut off; a problem without any reply gets 0 points without a judge call.

## Judges
`configs/grader_v1_1.json`: DeepSeek V4.1 Flash (thinking on), GLM 5.3 (thinking on, reasoning effort low),
gpt-oss-120b (reasoning medium, `only_given`). g1.0 had thinking off for DeepSeek and GLM. Each part: the first two judges whose family differs from the graded model; gpt-oss only
on parts whose rubric steps are all `given` (it wrote most generated rubrics). Step points = mean over the
judges. MC parts are scored by exact match (`score_answers.py`); `--include-mc` grades them as a test.

## Commands
```bash
python -X utf8 src/grade_answers.py grade   --run <run> [--items v0|v1] [--exam PhysikI/0dpd8u5c] [--judge gptoss]
python -X utf8 src/grade_answers.py combine --run <run>      # grades.jsonl (per step) + grade_summary.json
python -X utf8 src/grade_answers.py check   --run <run> ...  # judge vs exact match, judge vs judge
```
`--judge <name>` forces one judge (ignores the per-answer cap and `only_given`, never the same family); its
grades are reported next to the regular ones but not averaged into the score.
Cache: `data/results/runs/<run>/grades/<judge>/<course>/<stem>/problem_<id>.json` (prompt sha, grader version,
manifest, judge result, attempts); reruns skip finished calls.

## Validation (judge v0)
On v0 answer runs (Gemma 4, gpt-oss low, Apertus 1.5: 59.5 / 50.1 / 19.3 % exact match):
1. judge vs exact match on expression/number parts: does the judge give the result step full points exactly
   when exact match says the final answer is right (agreement, Cohen's κ, both error directions)?
2. judge vs judge: mean absolute difference of part scores, identical scores, correlation;
3. MC test with `--include-mc` (key given, should be near-perfect).
Exact match is not ground truth either: in the pilot (Physik I `0dpd8u5c`, Gemma) the only disagreement was a
"show that" part where exact match failed to parse an equation answer and both judges were right.

### Result (2026-10-27, g1.0, 2832 judge calls, all valid after the second pass)
| run | exact match (v0) | grader overall (judged + MC by EM) | judged parts |
|---|---|---|---|
| Gemma 4 31B | 59.5 % | 81.0 % | 82.3 % |
| gpt-oss-120b low | 50.1 % | 66.3 % | 65.2 % |
| Apertus 1.5 70B | 19.3 % | 29.1 % | 27.0 % |
Ranking unchanged; scores higher because of partial credit (method steps) and exact-match false negatives.

Result step vs exact match (513 expression/number parts per run): agreement 72–89 %, κ 0.41–0.61.
Judge vs judge (part scores): DeepSeek–GLM r = 0.83 / 0.69 / 0.83, identical 65–80 %; gpt-oss (on Gemma)
r = 0.77 with DeepSeek, κ vs EM 0.50 (best of the three).

Disagreements, read by hand (20 + 12 sampled):
- judge full, EM wrong (~110–130 per run for Gemma/gpt-oss): the judge is right in ~18/20 (EM fails on vectors,
  units, matrices, "x = ..." prefixes, rounding, equivalent forms); 2 doubtful (one follow-through, one judge error).
- EM right, judge not full (9–31 per run): mostly **GLM 5.3**: explanation says the answer matches but awards
  half or zero (once "These match numerically. Awarding 0.5." with 0 awarded), or penalises a missing derivation.
  Likely cause: Devos' schema orders `awarded_points` before `explanation` and the judges run without thinking,
  so the score is committed before any justification.
- Invalid results: 23/2832 on the first try (GLM copying a maximum from the solution's printed marks instead of
  the manifest); all fixed by feeding back the manifest values.

### g1.1: judges think before scoring (2026-10-28/29)
Test: the 273 problems where DeepSeek or GLM disagreed with exact match in g1.0, plus 45 random agreeing problems,
re-graded with thinking on (634 calls, `data/results/grader_g1.1_test.log`, results in `runs/<run>/grades_g1.1/`).
| | DeepSeek, thinking | GLM 5.3, thinking (default = max effort) | GLM 5.3, thinking, effort low (40 calls) |
|---|---|---|---|
| valid | 310 / 318 | 199 / 318 (106 ran out of 32k tokens) | 40 / 40 (incl. 20 that failed at max effort) |
| median time / output tokens | 112 s / 7.8k | 435 s / 22k | 16–34 s / 0.9–2.2k |
| step score below a positive-only explanation | 8 → 8 of 3324 | 33 → 8 of 1967 | 3 → 2 of 381 |
| EM right, judge not full | 45 → 35 | 31 → 16 | 9 → 2 |
Agreement with exact match on this (hard, biased) subset barely moves (DeepSeek 628 → 615 of 946, GLM 360 → 361 of
585). Read by hand, DeepSeek's new "full points while EM says wrong" are mostly the follow-through credit the exam
notes ask for, plus one case where it caught a wrong v0 reference answer (R² instead of R, Physik II `lbg1lon5`,
an exam v0 had paired with the wrong solution). Decision: DeepSeek thinking on; GLM 5.3 thinking on at effort low
(max effort is unaffordable for ~9.5k benchmark calls).
