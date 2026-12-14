"""Final, one-off evaluation of chosen candidates on the held-out benchmark v2 pages (40 exams).

  python -u src/meta_harness/test_heldout.py --candidate c000_baseline cBEST --confirm

Never part of the search loop: run it once at the end of the search, for c000 and the best common
harness (one harness for all models). Default models: the search targets plus the held-out models,
listed in HELDOUT_MODELS (Gemma 4 31B), which are never used in the search. Strong models are
deliberately not tested (user, 2026-11-28). Each model is compared with c000 on the same 40 exams. A candidate must be scored on the whole search set for every search target. Output (beside the
baseline batches, which stay untouched):
  data/benchmark_sets/benchmark_v2_meta_harness/<candidate>/<model>/...   (same layout as runs/)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import threading

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swissai import ROOT
from baseline_multimodal_harness import batch_common as common
from baseline_multimodal_harness.output_paths import model_slug
from baseline_multimodal_harness.run_benchmark import preflight
from baseline_multimodal_harness.eval_helpers.evaluate_exam import JUDGES
from meta_harness import api, lint, mode, runner

HELDOUT = ROOT / "data/prepared_solutions/benchmark_v2.txt"
OUT = mode.HELDOUT_OUT  # pages: benchmark_v2_meta_harness; text: benchmark_v2_meta_harness_text (mode.py)
# Never part of the search; weak models only (user, 2026-12-05; held out in both modes). Gemma 4 31B: 66.7 % with
# the baseline on v2 pages (strict 48.3 %, 26/303 unanswered), thinking on, CSCS ~300 s cut-off -> api.THINKING_FALLBACK.
HELDOUT_MODELS = (api.GEMMA,)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--candidate", nargs="+", required=True)
    p.add_argument("--model", nargs="+", default=[*runner.TARGETS, *HELDOUT_MODELS])
    p.add_argument("--exam-workers", type=int, default=3)
    p.add_argument("--answer-workers", type=int, default=4)
    p.add_argument("--grade-workers", type=int, default=2)
    p.add_argument("--judge-workers", type=int, default=runner.JUDGE_WORKERS)
    p.add_argument("--max-inflight", nargs="*", default=[], metavar="PROVIDER=N",
                   help="Answer requests in flight per provider (default 2 each), e.g. CSCS-Inference=3")
    p.add_argument("--skip-search-check", action="store_true",
                   help="Run search models without a full search-set score (user decision, 2026-12-11: c052)")
    p.add_argument("--confirm", action="store_true", help="Required: this spends the held-out set")
    args = p.parse_args()
    search = common.read_manifest(runner.SEARCH_SET)
    for cid in args.candidate:
        if lint.check(cid):
            p.error(f"{cid} fails lint")
        for model in [m for m in args.model if m in runner.TARGETS and not args.skip_search_check]:
            score_path = runner.RUNS / cid / model_slug(model) / "score.json"
            score = json.loads(score_path.read_text(encoding="utf-8")) if score_path.exists() else {}
            if score.get("code_sha256") != runner.code_sha(cid) or \
                    any(score.get("exams", {}).get(e, {}).get("status") != "scored" for e in search):
                p.error(f"{cid} is not scored on the whole search set for {model}")
    if not args.confirm:
        p.error("Pass --confirm to run on the held-out set")
    api.configure_limits({k: int(v) for k, v in (item.split("=", 1) for item in args.max_inflight)})
    strong = [m for m in args.model if m in api.STRONG_EFFORT]
    if mode.TEXT and strong:  # text strong-model transfer test (2026-12-11): never mixed with the earlier runs
        if any(m not in api.STRONG_EFFORT and m != api.APERTUS_THINKING for m in args.model):
            p.error("Run the strong models (and Apertus thinking) apart from Apertus, Mistral and Gemma")
        api.use_strong_setup()
    snapshots = preflight(ROOT, common.read_manifest(HELDOUT))
    runner.JUDGE_WORKERS = args.judge_workers
    runner.JUDGES_USED = tuple(JUDGES)  # the benchmark's three judges: comparable with the baseline batches
    grade_lock = threading.Semaphore(args.grade_workers)
    pairs = [(c, m) for c in args.candidate for m in args.model]
    with ThreadPoolExecutor(len(pairs)) as pool:  # all pairs in parallel, as in the runner
        scores = list(pool.map(lambda pair: runner.run_pair(*pair, snapshots, OUT, exam_workers=args.exam_workers,
                                                            answer_workers=args.answer_workers,
                                                            grade_lock=grade_lock), pairs))
    for (cid, model), score in zip(pairs, scores):
        print(f"{cid} | {model}: {score['mean_percent']} % over {score['scored_exams']}/{len(snapshots)} "
              f"exams ({score['condition']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
