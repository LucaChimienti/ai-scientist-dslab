# Evaluation pipeline v0: models answer the exams, exact-match scoring

Status 2026-10-18: built and running. Scores the 827 of 1163 items (71 %) whose gold answer is
checkable without a judge: multiple choice (311), closed-form expressions (428), numbers (88).
Equation/system (211) and qualitative (125) items are carried through the files as `judge_only`
and wait for the LLM judge (`docs/exam-structure.md` §5).

## Files
| File | Role |
|---|---|
| `src/answer_exams.py` | Answering runner. One call per problem (context + all parts, as a student sees it), **questions only**. The model must end with a `### FINAL ANSWERS` block, one line per part id. Results cached per problem under `data/results/runs/<run>/<course>/<stem>/problem_<id>.json`; `run.json` records model, options and the full system prompt (`PROMPT_VERSION`). Failed problems are retried on rerun, `--force` redoes all. |
| `src/score_answers.py` | Exact-match scorer. Writes `scores.jsonl` (one row per part, incl. judge-only rows) and `score_summary.json` per run, and `data/results/leaderboard.md/.json` across all runs. `--show <kind> <n>` prints mismatches for calibration. |
| `src/swissai.py` | `chat(..., allow_empty=True)` returns an empty reply instead of raising when a thinking model exhausts `max_tokens`; the runner records it as status `empty`. |

Run:
```bash
python -X utf8 src/answer_exams.py --model RCP-AIaaS/openai/gpt-oss-120b --reasoning-effort low --all --workers 4
python -X utf8 src/answer_exams.py --model CSCS-Inference/zai-org/GLM-5.3 --thinking off --all     # run name gets __think-off
python -X utf8 src/score_answers.py --all-runs
python -X utf8 src/score_answers.py --run gpt-oss-120b__effort-low --show expression 30
```
Options: `--thinking on|off` (GLM/Qwen/Apertus/DeepSeek/Nemotron/Kimi chat-template switch),
`--reasoning-effort` (gpt-oss), `--images` (attach exam page PNGs for `figure_pages`; multimodal
models only, experimental), `--max-tokens` (16000 default), `--course/--exam/--limit`.

## Answer contract (prompt a1.1)
- MC: option key(s) only (`B`, `A,C`).
- Symbolic: ONE LaTeX expression in the given quantities, no `symbol =`, no units, no alternatives.
- Numeric: number + unit (unit asked for, else SI), 3 significant figures.
- Several quantities in one part: `symbol = expr; symbol = expr`.
- Equation: LaTeX with `=`. Qualitative: one-sentence summary.
Figures are not sent by default; the transcription's `[FIGURE: ...]` descriptions are in the
question text. 36 % of exact-match items reference a figure (`by_figure` in the summary splits them).

## Scoring rules (`score_answers.py`)
| kind | rule | `how` labels |
|---|---|---|
| choice | set of option keys (case-insensitive, roman numerals ok) equals the gold set | `symbolic`, `mismatch` |
| number | parse `2.2 cm`, `3.0 \times 10^8 m/s`, `1.5e3 J`, unicode (`×`, `10⁻⁷`); convert both to SI with a prefix × unit table (dimension not checked); correct if within `--tol` (2 %) or half a unit of the gold's last digit; a bare number is also accepted if it matches the gold in SI | `numeric`, `numeric_si_assumed`, `numeric_unit_unchecked`, `unit_mismatch`, `mismatch` |
| expression | candidates from the answer: `x = a = b` chains (any right-hand side), `;`/comma-separated named results (gold symbol picks one, else any named result may match), prose remarks dropped; each candidate: math-verify symbolic equivalence → random-substitution numeric equivalence → sign test for inequalities | `symbolic`, `numeric_subst`, `relation_sign`, `*_chain`, `*_named_multi`, `*_multi`, `ambiguous_multi`, `mismatch` |
Unnamed alternatives for one quantity (`a; b` with a ≠ b) count as wrong (`ambiguous_multi`): no
shotgun answers. Missing/unparsable answers count as wrong and are tallied (`n_missing`, `n_unparsable`).

Normalisation before parsing (both sides): unicode → LaTeX, `\dfrac/\tfrac` → `\frac`,
`\left/\right/\bigl..`, `[ ]` → `( )`, `\mathbf/\vec/\hat{x}` → `x`, `\coth` → cosh/sinh, and two
latex2sympy quirks: `E` is parsed as symbol *e* and `E_s`/`e_r` do not parse at all, while `e` is
Euler's number → `E` → `\Xi`, subscripted `e` → `\Upsilon` on both sides.
Known limits: math-verify lower-cases symbols (`m`/`M` collide; both sides, so only false positives
of a rare kind); `I` is the imaginary unit (subscripts on `I` are dropped); answers expressed in
different variables than the gold (e.g. `h/\sqrt{l^2+h^2}` for `\sin\alpha`, or a previous part's
result substituted) are scored wrong — that is judge territory.

## Metrics (`score_summary.json`, `leaderboard.md`)
- `pct`: points obtained / points available on scored items (primary, matches the exam metric on this subset).
- `acc`: item accuracy; `by_kind`, `by_course`, `by_exam`, `by_figure`; `how` histogram.
- `grade_linear = 1 + 5·pct` rounded to 0.25: placeholder until real exam grading scales are known.

## Observations from the first sweep (gpt-oss-120b, reasoning low)
- Format compliance is high: 228/228 problems parsed, 0–2 unparsable answers per run.
- About 10 s per problem; the 15 req/min endpoint limit makes a full run ≈ 60–75 min regardless of model speed.
- Gold-answer slips surface here: e.g. a gold missing a factor *m* in one term, a gold with a unit
  inside a symbolic expression, a gold that is an inequality typed as `expression`. Each such item
  penalises every model equally, but they should be fixed in `data/items/` (see the transcription
  fidelity check in `docs/transcription-pipeline.md`).

## Next
- Finish the first sweep (gpt-oss-120b low, Gemma 4 31B, Apertus 1.5 70B), then Nemotron 3,
  Kimi K2.7, GLM 5.3 (thinking on/off), Qwen 3.5, DeepSeek V4.1 Flash.
- LLM judge for the remaining 336 items and for partial credit; calibrate it against the exact-match
  scores on items that have both.
- Repeated runs (temperature > 0) for robustness; `--images` runs on multimodal models for the
  figure items.
