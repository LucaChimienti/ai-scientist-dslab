# AI Scientist for D-PHYS — ETH Data Science Lab, Fall 2026 (project #23)

Benchmark and harness for open-weight LLMs on real ETH physics exams: collect exams and
official solutions, turn them into machine-readable scored items, let models answer through
a shared harness, score the answers, and measure what harness engineering adds.
Supervisor: Dr. Arnout Devos (ETH AI Center). Private repository.

**Data rules (non-negotiable):** exams, solutions and results never leave this machine
except through private ETH channels; solutions and rubrics go only to open models on the
Swiss AI endpoint; keys and cookies live only in the git-ignored `.env`.
Details: `docs/supervisor-message.md`.

## Setup from scratch

1. **Clone** this repo (private, GitHub) and create a Python 3.12 environment:
   ```bash
   pip install -r requirements.txt
   ```
2. **Secrets:** copy `.env.example` to `.env` and fill in
   - `SWISSAI_API_KEY` from https://serving.swissai.svc.cscs.ch/ (sign in with ETH account)
   - `VMP_COOKIE` from a logged-in browser session on https://exams.vmp.ethz.ch/
     (procedure in `docs/vmp-download.md`; the cookie expires, refresh on 401)
   Check the endpoint: `python src/swissai_check.py`
3. **Starter toolkit** (needs ETH VPN): clone Devos' `command_line_scoring`, branch
   `openai-compatible-endpoints`, into `external/` and run its demo.
   Instructions and Windows fixes: `docs/toolkit-notes.md`.
4. **Exams:** build the catalogue and download PDFs into `data/raw/vmp/` (git-ignored):
   ```bash
   python src/vmp_download.py --list
   python src/vmp_download.py --download --slugs PhysikI PhysikII
   ```
5. **Items:** transcribe one exam + official solution into `data/items/<course>/<stem>/items.json`
   and validate it:
   ```bash
   python -X utf8 src/transcribe_exam.py --course PhysikI --exam wq2npp8i
   python -X utf8 src/validate_items.py data/items/PhysikI/wq2npp8i/items.json
   ```
   Model outputs are not bit-reproducible: the **frozen, validated `data/items/` set is shared
   between team members through a private ETH share, not regenerated**.
   **Dataset v1** (all 120 exams with an official solution, labelled rubrics) is built in one go
   from `configs/dataset_v1.json` (`docs/dataset.md`):
   ```bash
   python -X utf8 src/build_dataset.py transcribe      # resumable, cached per page / problem
   python -X utf8 src/build_dataset.py release --zip   # -> data/dataset/v1/ + v1.zip
   ```
6. **Evaluate:** a model answers all exams (questions only) and the exact-match scorer builds the
   leaderboard (`docs/evaluation-pipeline.md`):
   ```bash
   python -X utf8 src/answer_exams.py --model RCP-AIaaS/openai/gpt-oss-120b --reasoning-effort low --all
   python -X utf8 src/score_answers.py --all-runs      # -> data/results/leaderboard.md
   ```

## Repository map

For the multimodal baseline, prepare a benchmark and answer its exams with:

```bash
python -u src/baseline_multimodal_harness/prepare_benchmark.py      # steps 1+2 for the EXAMS listed in the script
# or step by step:
python src/baseline_multimodal_harness/prepare_solutions.py --exams PhysikI/wq2npp8i PhysikI/60x4y4xe --dry-run
python -u src/baseline_multimodal_harness/prepare_solutions.py --exams PhysikI/wq2npp8i PhysikI/60x4y4xe
python -u src/baseline_multimodal_harness/derive_rubrics.py
python src/baseline_multimodal_harness/run_benchmark.py --list-models
python -u src/baseline_multimodal_harness/run_benchmark.py --benchmark-file data/prepared_solutions/benchmark_exams.txt --model RCP-AIaaS/zai-org/GLM-5.3-Flash
```

Preparation publishes validated solutions in `data/prepared_solutions/` and appends
successful exam IDs to `benchmark_exams.txt`. Answering sends only ordered exam
images, one exam per request; each result is then graded by two judges (GLM 5.3
at low effort and DeepSeek V4.1 Flash 1017 at max), each with its own derived
partial-credit rubric, in one whole-exam request each (MC included), following
the external toolkit's prompt; the exam score is the mean of the two. The Swiss AI
endpoint ends requests at about 900 s (observed), which limits thinking efforts;
see the harness README. Results and grades live in `data/mulidmodal_hanress_benchmark/`, grouped
by model, exam, and run. The benchmark score is the mean of each exam's percentage.
See
[the batch and evaluation instructions](src/baseline_multimodal_harness/README.md)
for caching, dry runs, resume, model settings, and output paths.

| Path | Content |
|---|---|
| `docs/project-brief.md` | course and project description (from the kickoff slides) |
| `docs/supervisor-message.md` | supervisor's kickoff message, annotated: data and key rules |
| `docs/resources.md` | all links |
| `docs/toolkit-notes.md` | the starter grading toolkit: what it is, how it maps to our benchmark, endpoint compatibility |
| `docs/vmp-download.md` | exam source (VMP collection), access model, download procedure, what we have |
| `docs/exam-structure.md` | how the exams and solutions are built; scoring design (exact match + symbolic check + LLM judge) |
| `docs/transcription-pipeline.md` | PDF → items pipeline, code map, known issues, results per exam |
| `docs/dataset.md` | dataset v1 build: selection, labels (`rubric_source` given/generated), release layout, corrections |
| `docs/evaluation-pipeline.md` | answering runner + exact-match scorer, answer contract, scoring rules, leaderboard |
| `docs/decisions.md` | decision log and open questions |
| `src/swissai.py` | client for the Swiss AI endpoint (throttle, retry, thinking switch) |
| `src/swissai_check.py` | capability probe of the endpoint |
| `src/vmp_download.py` | exam catalogue and PDF downloader |
| `src/item_schema.py` | item format (Pydantic) |
| `src/transcribe_exam.py` | two-stage transcription (vision → Markdown, text → structured items) |
| `src/pdf_mc_answers.py` | deterministic MC gold answers from PDF fonts |
| `src/validate_items.py` | consistency checks on items files |
| `src/baseline_multimodal_harness/` | benchmark preparation (`prepare_benchmark.py` runs `prepare_solutions.py` transcription + `derive_rubrics.py` per-model partial credit), multimodal answering, and two-judge JSON evaluation |
| `src/build_dataset.py` | dataset build: select → transcribe → validate → release (exams, `parts.jsonl`, manifest, datasheet) |
| `configs/dataset_v1.json` | the dataset v1 recipe (courses, exam types, prompt version, paths) |
| `src/answer_exams.py` | models answer the exams (questions only), one call per problem, cached per run |
| `src/score_answers.py` | exact-match scoring (MC, numbers with units, symbolic expressions) + leaderboard |
| `data/` | git-ignored: `raw/` PDFs, `items/` transcribed items, `results/runs/<run>/` model answers + scores, `results/leaderboard.md` |
| `external/` | git-ignored: cloned reference repos |

## Key dates

Check-in #1 Tue 20 Oct 2026 · Check-in #2 Tue 17 Nov · Poster session Tue 15 Dec ·
Written report due Fri 18 Dec.
