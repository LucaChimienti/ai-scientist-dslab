# Notes on `command_line_scoring` (Devos' starter toolkit)

Cloned 2026-10-17 into `external/command_line_scoring` (git-ignored), branch
`openai-compatible-endpoints` (2 commits ahead of `main`). Version 1.0.0, dated 2 Oct 2026.
Status on this machine: **demo runs, 101/103 tests pass** (see "Windows setup").

## What it actually is
A **whole-PDF exam grading pipeline**, not a benchmark harness. Per student submission it
sends *two PDFs* to a model — (1) the instructor-approved rubric PDF, (2) the complete
student submission PDF — plus a generated prompt, and asks for a strict-JSON grade per
rubric criterion. It then compiles all grades into xlsx/csv and a human-review list.
It was written for Azure OpenAI; the branch we use adds generic OpenAI-compatible endpoints.

Pipeline and files:
| Step | Script | Notes |
|---|---|---|
| 1 | `prepare_exam.py --config ws/exam_config.json` | Validates rubric PDF headings against `rubric_manifest.json`, renders `Prompts/prompt.txt` from `prompt.template.txt` + manifest + notes. Byte-exact; regenerate with `--overwrite`. |
| 2 | `normalize_exam_pdfs.py --check` | Optional scan geometry preflight. |
| 3 | `score_exams.py --config ... [--check \| --exam X.pdf]` | Uploads rubric + submission, calls model, validates JSON, writes `evals/<stem>.json` + `.provenance` sidecar. Blocked until `approved_for_scoring=true` and `.env` present. |
| 4 | `compile_ai_grades.py --config ... --require-complete` | Score matrix `ai_grades.{xlsx,csv}` + `human_reviews.{xlsx,csv}`. No API calls. |
| demo | `run_demo.py` | Copies `examples/minimal_exam` to `demo_workspace/`, runs steps 1 and 4 on authored fixture JSONs. Never calls a model. |

Workspace layout (one per exam): `exam_config.json`, `rubric_manifest.json`,
`Rubrics/rubric.pdf`, `Prompts/prompt.template.txt` → `Prompts/prompt.txt`,
`RawExams/*.pdf`, `evals/*.json`, private `.env`.

## Data model (the part we must reuse / be compatible with)
- **Manifest item** = one independently scored criterion:
  `rubric_item` (stable id, e.g. `2.b.b`), `rubric_name`, `max_points`, `part_id`,
  `problem_id`, `score_mode` ∈ {`allowed` (list of `allowed_points`), `step`
  (`score_step`), `continuous`}, `notes`, `dependencies` (ids of earlier items,
  for follow-through), optional `correct_option`/`correct_answer` for MC.
  `expected_total_max_points` must equal the sum.
- **Rubric PDF** must contain, per item, a heading line exactly
  `2.b.b - Later distance - 2 points:` followed by the marking rule (parser checks
  labels, names, maxima, order). Alternative: `rubric_validation.mode="sha256"` to pin a
  reviewed PDF by hash.
- **Result JSON** = `{"grades":[{rubric_item, rubric_name, max_points, awarded_points,
  explanation}], "human_review_recommended": bool, "human_review_reason": str}` in
  manifest order; validated against a generated strict JSON schema.
- Config: `filename_pattern` with `(?P<id>...)` group, `identity_mode`,
  `max_combined_pdf_bytes` (50 MB), free-text `notes` (injected into prompt).

## How it maps onto our project
Our task: *model answers the exam → score the model's answer against the rubric*. So:
1. Exam questions (from VMP) → an **answering** step (not in this toolkit) with the model
   under test. Questions only, so closed models allowed here.
2. Render the model's answer to a PDF named like a submission (`Exam001.pdf` …; one
   "student" = one model/run/config).
3. Use `score_exams.py` with an **open model on the Swiss AI endpoint as the judge**
   (the judge sees the rubric, so it must never be a closed model).
4. `compile_ai_grades.py` gives the per-criterion score matrix → leaderboard.
The manifest format is a good starting point for the "machine-readable scored item"
from the project brief (points per step, dependencies, MC keys). We will need extra
metadata (course, year, language, difficulty, question type) alongside it.

## Swiss AI endpoint compatibility — RESULT (tested 2026-10-17, `src/swissai_check.py`)
- `GET /v1/models`: 39 models. Includes every model from the brief:
  `CSCS-Inference/swiss-ai/Apertus-70B-Instruct-2509`, `.../Apertus-v1.5-70B(-thinking)`,
  `CSCS-Inference/google/gemma-4-31B-it`, `CSCS-Inference/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16`,
  `CSCS-Inference/moonshotai/Kimi-K2.7-Code`, `CSCS-Inference/zai-org/GLM-5.2`, `GLM-5.3`;
  plus `RCP-AIaaS/openai/gpt-oss-120b`, `RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash`,
  `RCP-AIaaS/Qwen/Qwen3.5-397B-A17B`, Mistral-Small-3.2, embeddings/rerankers.
- `chat/completions` works, including `response_format: json_schema` (strict).
- `/v1/responses` exists (vLLM implementation) **but `input_file` is rejected**
  ("Unsupported chat content part type"). Supported parts: `text`, `image_url`,
  `input_image`, audio/video. **No Files API** (`/v1/files` → 404).
- ⇒ `score_exams.py` cannot run unchanged against Swiss AI: its PDF transport (files or
  inline) is unsupported. Options: (a) adapter that renders PDF pages to images and sends
  `image_url` parts (vision models only), (b) text-based scoring (extract text/LaTeX from
  the PDFs; most VMP PDFs are typeset, so text extraction is good). Likely both: text
  first, images for figures.
- Thinking models (e.g. Qwen3.8) return the answer in `reasoning_content` when
  `max_tokens` is small; use large `max_tokens` or non-thinking variants.
- **Image input test** (rendered PDF page at 110 dpi as `image_url` PNG, chat/completions):
  works and reads the page correctly on `gemma-4-31B-it`, `Qwen3.8-27B`,
  `Apertus-v1.5-70B` (answered, but sloppily), `Kimi-K2.7-Code`.
  **Text-only** (HTTP 400 "not a multimodal model"): `Nemotron-3-Super-120B`, `GLM-5.3`.
  **Re-test 2026-10-22** (dummy image "7 + 5 = ?"): also multimodal: `RCP-AIaaS/zai-org/GLM-5.3-Flash`,
  `RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash`, `RCP-AIaaS/Qwen/Qwen3.5-397B-A17B`. Still text-only (HTTP 400):
  `GLM-5.2`, `GLM-5.3`, Nemotron. `gpt-oss-120b` accepts image parts but answers without seeing them ("42").
  ⇒ a text-based item format is required anyway to benchmark all models; images are an
  optional extra for figure-heavy questions and for a vision judge.

## Original compatibility question (kept for context)
`score_exams.py` calls the OpenAI **Responses API** (`client.responses.create`) with
`input_file` PDF parts, `text.format = json_schema (strict)`, `reasoning.effort`,
`store=False`, `truncation="disabled"`. The Swiss AI platform is "OpenAI-compatible" but
most such servers (vLLM-style) implement **chat completions only**, often without PDF
file input or the Responses endpoint. Things to check with the key:
- `GET /v1/models` (works?), then a minimal `POST /v1/responses` — supported at all?
- If not: we need a chat-completions adapter (text-only rubric + answer, or PDF pages
  rendered to images) — a natural first code contribution.
- `.env` for the branch: `SCORING_PROVIDER=openai`, `OPENAI_API_KEY`, `OPENAI_MODEL`,
  `OPENAI_BASE_URL=https://api.swissai.svc.cscs.ch/v1`, `SCORING_PDF_TRANSPORT=inline`
  (no Files API on the endpoint), `OPENAI_REASONING_EFFORT=` (blank for models without it).

## Windows setup (what was needed on Luca's machine)
- `git config core.autocrlf false` in the clone + re-checkout. With CRLF conversion the
  byte-exact prompt check and `.env.example` hash fail ("Prompt is stale or edited").
- `.venv` (Python 3.12) with `requirements.txt`; **a shim `fcntl.py` was placed in
  `.venv/Lib/site-packages/`** mapping `flock` to `msvcrt.locking`. Upstream repo
  untouched. Not needed on macOS/Linux.
- Remaining 2 test errors: symlink tests need Windows developer mode / admin. Ignore.
- Run commands with `./.venv/Scripts/python.exe <script>` from the toolkit root.

## Other docs worth reading next
`docs/FORMATS.md` (identifiers, point modes, JSON contract), `docs/KNOWN_SITUATIONS.md`
(cropping, variants, conflicting solutions), `docs/OPERATIONS.md` (env vars, costs,
provenance), `docs/SECURITY_AND_SHARING.md`, `docs/ARCHITECTURE_AND_CHANGES.md`.
