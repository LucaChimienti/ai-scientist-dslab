# AI Scientist for D-PHYS: an ETH physics exam benchmark and harness for open-weight LLMs

Project #23 of the ETH Data Science Lab, Fall 2026 (ETH AI Center), one of the "AI Scientist" projects
with one benchmark per ETH department. Ours is D-PHYS (Physics).
Team: Luca Chimienti and Joan Lafuente Baeza. Supervisor: Dr. Arnout Devos (ETH AI Center).

**The question.** How far do today's open-weight LLMs get on real ETH physics exams, and how much further
does a well-engineered harness (the code around the model: prompting, splitting, retries, tools) take them?

## What this repository does

1. **Collect.** Written exams and their official solutions are downloaded from the
   [VMP exam collection](https://exams.vmp.ethz.ch/) (the physics and maths student association; ETH login required).
2. **Transcribe.** A vision model turns each exam and solution PDF into Markdown + LaTeX, and a second step
   structures it into scored items: problems and parts with the question as students saw it, the official
   answer, points per part and per rubric step, type (multiple choice or free response), language and course.
   Multiple-choice keys are read deterministically from the PDFs where possible.
3. **Build a dataset.** Dataset **v2** (the benchmark) has 40 exams and 1268 parts, from first-year BSc
   to MSc (Physik I–III, Mechanics, Electrodynamics, Mathematical Methods, Quantum Mechanics, Nuclear and
   Particle Physics, Solid State, General Relativity, Quantum Optics, QFT, Statistical Physics), in German and English.
4. **Answer.** A model sits each exam one problem at a time, through a harness, in one of two input modes:
   `pages` (the exam page images) or `text` (the transcription, with figure descriptions).
5. **Score.** Three open judge models (DeepSeek V4.1 Flash, GLM 5.3, Kimi K3.1 Pro) grade every part
   against the official solution. Where the official solution prints no step-level points, each judge first
   derives its own partial-credit rubric. The exam score is the mean of the three judges; multiple-choice
   parts are also scored by exact match, which checks the judges.
6. **Improve the harness.** Hand-built harnesses (code execution, verify-and-decide) and an automated
   **meta-harness search**, in which an open model (Kimi K3.1 Pro) reads earlier candidates' code, scores and
   traces and writes new harnesses. Searches run on a 12-exam validation set; the selected harness is
   tested once on the held-out benchmark.

All model calls go to open-weight models on the Swiss AI Research Platform (CSCS), through an
OpenAI-compatible endpoint.

## Data availability

**This repository contains code only.** Exams, solutions, transcriptions, rubrics, model answers and grades
are not included and are never committed (everything under `data/` is git-ignored): published solutions in
a public repository could end up in model training data and spoil the benchmark. The exams can be
downloaded from the VMP collection with an ETH account (`src/vmp_download.py`). The frozen dataset and
benchmark inputs are shared privately within ETH on request.

## Code map

| Path | What it is |
|---|---|
| `src/swissai.py`, `src/swissai_check.py` | client for the Swiss AI endpoint (throttling, retries, thinking switch) and a capability probe |
| `src/vmp_download.py` | VMP exam catalogue and PDF downloader (session cookie in `.env`) |
| `src/transcribe_exam.py`, `src/pdf_mc_answers.py`, `src/item_schema.py`, `src/validate_items.py` | PDF → items transcription, deterministic MC keys from the PDFs, item schema (Pydantic), consistency checks |
| `src/build_dataset.py`, `configs/dataset_v1.json`, `configs/dataset_v2.json` | dataset build: select → transcribe → validate → release |
| `src/baseline_multimodal_harness/` | the benchmark: references from the dataset, rubric derivation, per-problem answering (`pages` / `text`), three-judge grading, run sets, judge study. Its own README has all commands |
| `src/code_exec_harness/` | the baseline harness with a switch that lets the model run Python while answering |
| `src/manual_harness/` | hand-designed post-stage harnesses that verify and revise saved answers |
| `src/meta_harness/` | automated harness search (pages and text mode), held-out test and analysis scripts. Its own README explains the protocol |
| branch `luca-meta-harness` | the first, independent text-mode harness search (stricter protocol: separate search and selection exam sets, two judges; winner `007`), kept apart from `main` as a robustness check for the search on `main` |
| `src/answer_exams.py`, `src/score_answers.py`, `src/grade_answers.py`, `src/batch_transcribe.py`, `src/plot_results.py`, `configs/grader_v1*.json` | first evaluation (v0, October 2026): short final answers scored by exact match. Superseded by the benchmark above, kept for the record |
| `src/plot_pipeline_scheme.py` | draws the pipeline figure |
| `tests/` | offline unit tests (synthetic fixtures, no API calls) |

## Setup

1. Python 3.12: `pip install -r requirements.txt`.
2. Copy `.env.example` to `.env` (git-ignored) and fill in `SWISSAI_API_KEY` (Swiss AI Research Platform,
   ETH account) and, for downloading exams, `VMP_COOKIE` from a logged-in browser session on the VMP site.
   Check the endpoint with `python src/swissai_check.py`.
3. Run everything from the repository root with `PYTHONPATH=src`. On Windows, enable long paths
   (run folders exceed 260 characters) and use `python -X utf8`.

## Typical commands

```bash
# 1. exams and dataset (needs VMP access)
python src/vmp_download.py --list
python src/vmp_download.py --download --slugs PhysikI PhysikII
python -X utf8 src/build_dataset.py transcribe --config configs/dataset_v2.json   # resumable, cached per page and problem
python -X utf8 src/build_dataset.py release --config configs/dataset_v2.json      # -> data/dataset/v2/

# 2. benchmark references and rubrics (dataset v2)
python -u src/baseline_multimodal_harness/prepare_from_dataset.py --dataset data/dataset/v2 \
    --benchmark-file data/prepared_solutions/benchmark_v2.txt
python -u src/baseline_multimodal_harness/derive_rubrics.py --benchmark-file data/prepared_solutions/benchmark_v2.txt

# 3. answer and grade with one model (text or page images)
python -u src/baseline_multimodal_harness/run_benchmark.py --benchmark-file data/prepared_solutions/benchmark_v2.txt \
    --model RCP-AIaaS/zai-org/GLM-5.3-Flash --input text

# 4. harness search (see src/meta_harness/README.md)
META_HARNESS_MODE=text PY=python src/meta_harness/loop.sh 10
META_HARNESS_MODE=text python -u src/meta_harness/test_heldout.py --candidate c000_baseline <best> --confirm

# offline tests
python -m unittest tests.test_per_problem tests.test_meta_harness tests.test_meta_harness_text
```

Model outputs are not bit-reproducible (sampling, endpoint load, time limits), so transcriptions, rubrics
and runs are cached and frozen once validated rather than regenerated.

## Acknowledgements

Exams and official solutions: VMP exam collection, ETH Zurich. Compute: Swiss AI Research Platform at CSCS.
The rubric-based grading follows the design of Arnout Devos' `command_line_scoring` toolkit.

## License

The code is released under the [MIT License](LICENSE). The license covers the code only; exams and
solutions belong to their authors and are not part of this repository.
