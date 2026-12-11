"""Answer the held-out set with one candidate by replaying another candidate's saved model replies.

  python -u src/meta_harness/replay_heldout.py --source c027_grounded_serializers --candidate c053_parser_only \
      --model CSCS-Inference/google/gemma-4-31B-it [--verify] [--grade]

For a candidate that sends the same calls as its source and changes only how replies are read (c053 =
c027 + parser), this reuses the source's generations wherever the candidate asks exactly what the source
asked. Each ctx.call is replayed from the reply saved at the same index under
data/benchmark_sets/benchmark_v2_meta_harness/<source>/<model>/<exam>/problems/<p>/calls/ when that call
has the same label, model, prompt, images and settings. From the first call that differs (a later draft
quotes earlier answers, which the new parser may have recovered), the problem goes live: that call and
every later call of the problem are sent to the model as in a normal run (api.Context._send, setup
rules included). So every reply a problem uses was generated for exactly the request it answers.
Trace records carry `replayed_from` for replayed calls; live calls have their own calls/ folders.

Output (kept apart from the held-out runs, as it mixes saved and new replies):
  data/benchmark_sets/benchmark_v2_meta_harness_replay/<candidate>__replay_<source>/<model>/...
Answering and grading are runner.run_pair (unchanged accept / answers.json / grader, the three benchmark
judges as in test_heldout.py). The judges grade one problem per request and the grader reuses a saved
grade only for the identical request: wherever the rebuilt request equals the source's saved one (the
problem's answers did not change), the source's grade is copied instead of asking the judges again.

--verify replays the source candidate itself into the scratch folder given by --verify-root and checks
that every problem gets exactly the source's saved answers (no grading).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys
import threading

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swissai import ROOT
from baseline_multimodal_harness import batch_common as common
from baseline_multimodal_harness.baseline_png_harness import split_answer_content
from baseline_multimodal_harness import eval as grader, rubrics
from baseline_multimodal_harness.eval_helpers import evaluate_exam
from baseline_multimodal_harness.eval_helpers.evaluate_exam import JUDGES
from baseline_multimodal_harness.output_paths import model_slug
from baseline_multimodal_harness.run_benchmark import preflight
from meta_harness import api, lint, runner
from meta_harness.test_heldout import HELDOUT, OUT as HELDOUT_OUT

REPLAY_OUT = ROOT / "data/benchmark_sets/benchmark_v2_meta_harness_replay"
LiveContext = api.Context


class ReplayMismatch(api.CallError):
    """The candidate asked for a call the source never made at this index."""


# Set by main(): where the replayed candidate's pairs live (dest root/<cid>) and the source's pairs.
DEST_PAIRS: Path | None = None
SOURCE_PAIRS: Path | None = None
ALLOW_LIVE = True  # --verify: a source replayed on itself must never need a live call


class ReplayContext(LiveContext):
    def _saved_call(self, model, current, label, meta):
        """The source's saved call folder for the next index if it asked exactly this request, else None."""
        if getattr(self, "_live", False):
            return None
        index = len(self.call_records()) + 1
        name = f"{index:03d}_{''.join(c if c.isalnum() else '_' for c in label)[:40]}"
        saved = SOURCE_PAIRS / self.out.relative_to(DEST_PAIRS) / "calls" / name
        if not (saved / "request.json").exists():
            return None
        request = json.loads((saved / "request.json").read_text(encoding="utf-8"))
        same = (request.get("model") == model and request.get("prompt") == meta["prompt"] and
                request.get("images") == meta["images"] and request.get("system") == meta["system"] and
                request.get("history") == meta["history"] and
                request.get("settings") == json.loads(json.dumps(current.record(model))))
        return saved if same else None

    def _send(self, model, current, messages, json_mode, label, role, meta):
        saved = self._saved_call(model, current, label, meta)
        if saved is None:
            if not ALLOW_LIVE:
                raise ReplayMismatch(f"{self.out}: call {label} differs from the source")
            self._live = True  # every later call of this problem depends on this one: all live
            return LiveContext._send(self, model, current, messages, json_mode, label, role, meta)
        with self._lock:
            if len(self._calls) >= api.MAX_CALLS_PER_PROBLEM:
                raise api.BudgetExceeded(f"More than {api.MAX_CALLS_PER_PROBLEM} calls for one problem")
            index = len(self._calls) + 1
            self._calls.append(None)
        source = saved.parent.parent
        records = {r["index"]: r for r in map(json.loads, (source / "trace.jsonl").read_text("utf-8").splitlines())}
        record = dict(records[index])
        request = json.loads((saved / "request.json").read_text(encoding="utf-8"))
        record["replayed_from"] = str(saved.relative_to(ROOT))
        status = record.get("status")
        if status == "time_limit":
            self._log(index, record)
            raise api.TimeLimit(record.get("error", "time limit (replayed)"))
        if status != "completed":
            self._log(index, record)
            raise api.CallError(f"replayed failure: {record.get('error_type') or status}")
        text = (saved / "response.txt").read_text(encoding="utf-8")
        reasoning = (saved / "reasoning.txt").read_text(encoding="utf-8") if (saved / "reasoning.txt").exists() else ""
        finish = record.get("finish_reason")
        try:  # as api._stream
            answer, inline = split_answer_content(text, request.get("model", model))
        except ValueError:
            answer, inline, finish = "", text, "length" if finish == "stop" else finish
        reply = api.Reply(text=answer, reasoning=reasoning + inline, finish_reason=finish,
                          model=request.get("model", model), seconds=record.get("seconds") or 0.0,
                          usage=record.get("usage"), folder=saved)
        self._log(index, record)
        return reply


def verify(source: str, model: str, snapshots: list[dict], root: Path, workers: int) -> int:
    """Replay the source on itself: every problem must get exactly its saved answers."""
    score = runner.run_pair(source, model, snapshots, root, exam_workers=workers, answer_workers=4,
                            grade_lock=threading.Semaphore(1), grade=False)
    bad = 0
    for problem in (root / source / model_slug(model)).glob("*/*/problems/*/problem.json"):
        rel = problem.relative_to(root / source)
        mine = json.loads(problem.read_text(encoding="utf-8"))["answers"]
        theirs = json.loads((SOURCE_PAIRS / rel).read_text(encoding="utf-8"))["answers"]
        if mine != theirs:
            bad += 1
            print(f"  MISMATCH {rel}", flush=True)
    errors = [e for e in score["exams"].values() if e.get("status") == "error"]
    print(f"verify {source} | {model}: {bad} problems differ, {len(errors)} exam errors", flush=True)
    return bad + len(errors)


def reuse_identical_grades(cid: str, source: str, model: str, dest_root: Path,
                           snapshots: list[dict]) -> tuple[int, int, int]:
    """Copy the source's grades wherever the judges would get the identical request.

    An exam with byte-identical answers takes the source's whole grades folder. Otherwise each judge's
    per-problem request is rebuilt exactly as the grader builds it (eval.grade_with_judge) and compared
    with the source's saved request.json; a match copies that problem's grade, and the grader reuses it
    (grade_request re-checks the request). Returns (exams copied whole, problem grades copied, problem
    grades to ask the judges for)."""
    solution_of = {s["exam_id"]: Path(s["solution_path"]) for s in snapshots}
    exams = problems_copied = problems_new = 0
    settings = {k: v for k, v in runner.JUDGE_DEFAULTS.items() if k not in {"split", "workers"}}
    for answers in (dest_root / cid / model_slug(model)).glob("*/*/answers.json"):
        rel = answers.parent.relative_to(dest_root / cid)
        src = SOURCE_PAIRS / rel
        grades = answers.parent / "grades"
        if (grades / "evaluation.json").exists() or not (src / "grades" / "evaluation.json").exists():
            continue
        if not grades.exists() and (src / "answers.json").read_bytes() == answers.read_bytes():
            shutil.copytree(src / "grades", grades)
            exams += 1
            continue
        solution = solution_of["/".join(rel.parts[1:3])]
        for judge in JUDGES:
            rubric_path = rubrics.rubric_path(solution, judge)
            judge_settings = grader.judge_settings(judge, **settings)
            args = (grader.exam_label(solution), rubric_path.read_bytes(), answers.read_bytes(), judge, judge_settings)
            rubric_refs = rubrics.load_rubric(rubric_path, solution, exam_id=grader.exam_label(solution))["answers"]
            for pid, ids in evaluate_exam.problem_groups(rubric_refs):
                mine = grades / model_slug(judge) / "problems" / pid
                theirs = src / "grades" / model_slug(judge) / "problems" / pid
                if (mine / "grades.json").exists():
                    continue
                if (theirs / "grades.json").exists() and json.loads(
                        (theirs / "request.json").read_text(encoding="utf-8")) == json.loads(
                        json.dumps(evaluate_exam.build_request(*args, only=ids))):
                    if mine.exists():  # an unfinished attempt of this run: the saved grade replaces it
                        shutil.rmtree(mine)
                    mine.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(theirs, mine)
                    problems_copied += 1
                else:
                    problems_new += 1
    return exams, problems_copied, problems_new


def main() -> int:
    global DEST_PAIRS, SOURCE_PAIRS, ALLOW_LIVE
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--model", nargs="+", required=True)
    p.add_argument("--verify", action="store_true", help="Replay --source on itself and compare (no grading)")
    p.add_argument("--verify-root", type=Path, help="Scratch folder for --verify")
    p.add_argument("--grade", action="store_true", help="Grade with the three benchmark judges")
    p.add_argument("--exam-workers", type=int, default=4)
    p.add_argument("--grade-workers", type=int, default=2)
    p.add_argument("--judge-workers", type=int, default=runner.JUDGE_WORKERS)
    args = p.parse_args()
    if lint.check(args.candidate):
        p.error(f"{args.candidate} fails lint")
    snapshots = preflight(ROOT, common.read_manifest(HELDOUT))
    SOURCE_PAIRS = HELDOUT_OUT / args.source
    api.Context = ReplayContext  # runner.run_exam builds api.Context: every call is now a replay
    if args.verify:
        ALLOW_LIVE = False
        if not args.verify_root:
            p.error("--verify needs --verify-root")
        DEST_PAIRS = args.verify_root / args.source
        return 1 if sum(verify(args.source, m, snapshots, args.verify_root, args.exam_workers)
                        for m in args.model) else 0
    cid = args.candidate
    dest_root = REPLAY_OUT / f"{cid}__replay_{args.source}"
    DEST_PAIRS = dest_root / cid
    runner.JUDGE_WORKERS = args.judge_workers
    runner.JUDGES_USED = tuple(JUDGES)  # the benchmark's three judges, as test_heldout.py
    grade_lock = threading.Semaphore(args.grade_workers)
    for model in args.model:
        pair = dest_root / cid / model_slug(model)
        pair.mkdir(parents=True, exist_ok=True)
        common.save_json(pair / "REPLAY.json", {"candidate": cid, "source": args.source,
                                                "source_pairs": str((SOURCE_PAIRS / model_slug(model)).relative_to(ROOT)),
                                                "note": "answers from the source's saved replies; no model was called"})

    def one(model):
        runner.run_pair(cid, model, snapshots, dest_root, exam_workers=args.exam_workers, answer_workers=4,
                        grade_lock=grade_lock, grade=False)
        exams, copied, new = reuse_identical_grades(cid, args.source, model, dest_root, snapshots)
        print(f"{cid} | {model}: answered; from {args.source}: {exams} identical exams' grades and {copied} "
              f"problem grades reused, {new} problem grades to request", flush=True)
        if args.grade:
            return runner.run_pair(cid, model, snapshots, dest_root, exam_workers=args.exam_workers,
                                   answer_workers=4, grade_lock=grade_lock, grade=True)
        return None

    with ThreadPoolExecutor(len(args.model)) as pool:
        scores = list(pool.map(one, args.model))
    for model, score in zip(args.model, scores):
        if score:
            print(f"{cid} (replay of {args.source}) | {model}: {score['mean_percent']} % over "
                  f"{score['scored_exams']}/{len(snapshots)} exams", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
