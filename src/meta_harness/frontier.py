"""Leaderboard of every evaluated candidate, per target model, plus the iteration log.

  python src/meta_harness/frontier.py                        rebuild data/meta_harness/frontier.{json,md}
  (META_HARNESS_MODE=text: data/meta_harness_text/, the text search; mode.py)
  python src/meta_harness/frontier.py log --iteration 3 --candidates c007 c008 --note "why these"

Scores compare on the same exams: `screen` = the first SCREEN exams of the search set, `full` = all of
it; a column is empty until every exam of it is scored. Stored baseline batches of the search set
(data/benchmark_sets/validation_set_v1, read only) appear as reference rows. Pareto = no other row of
the same model has a higher score with fewer target+helper completion tokens per problem.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swissai import ROOT
from baseline_multimodal_harness import batch_common as common
from meta_harness import mode

try:
    import fcntl
except ImportError:  # Windows (the text search runs there): msvcrt byte-range lock instead
    fcntl = None
    import msvcrt

BASE = mode.BASE  # pages: data/meta_harness; text: data/meta_harness_text (mode.py)
RUNS = BASE / "runs"
SEARCH_SET = ROOT / "data/prepared_solutions/validation_set_v1.txt"
STORED = ROOT / "data/benchmark_sets/validation_set_v1"
SCREEN = 4
# The models the common harness is searched on (runner.TARGETS); the held-out models stay out of the search.
TARGETS = ("CSCS-Inference/swiss-ai/Apertus-v1.5-70B-thinking", "RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506")
if mode.TEXT:  # text setup (user, 2026-12-05): Apertus 1.5 70B without thinking
    TARGETS = ("CSCS-Inference/swiss-ai/Apertus-v1.5-70B", "RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506")
ROLES = ("target", "target_fallback", "helper")


@contextmanager
def locked():
    BASE.mkdir(parents=True, exist_ok=True)
    with (BASE / ".lock").open("w") as handle:
        if fcntl is None:
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)  # retries for ~10 s, then raises OSError
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            return
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def subset_mean(exams: dict, ids: list[str]) -> float | None:
    values = [exams.get(i, {}).get("percentage") for i in ids]
    return None if any(v is None or exams[i].get("status") not in {"scored", "completed"} for i, v in zip(ids, values)) \
        else sum(values) / len(values)


def stored_rows(ids: list[str]) -> list[dict]:
    rows = []
    for summary in sorted(STORED.glob("*/batches/*/summary.json")):
        data = json.loads(summary.read_text(encoding="utf-8"))
        exams = {e["exam_id"]: {**e, "percentage": e.get("percentage") if e.get("status") == "completed" else None}
                 for e in data["exams"]}
        # A stored exam that failed outright (no problem answered) scored nothing: count it as 0, as the runner does.
        for e in data["exams"]:
            if e.get("status") == "failed":
                exams[e["exam_id"]] = {"status": "scored", "percentage": 0.0}
        rows.append({"candidate": f"stored:{summary.parent.name}", "model": data["model"], "parent": None,
                     "condition": "target_only", "reference": True,
                     "screen": subset_mean(exams, ids[:SCREEN]), "full": subset_mean(exams, ids),
                     "scored_exams": sum(e.get("percentage") is not None for e in exams.values())})
    return rows


def rows() -> list[dict]:
    ids = common.read_manifest(SEARCH_SET)
    # The stored baseline batches (stored_rows) are graded by three judges and cover other models; since the
    # search grades with Kimi alone (runner.JUDGES_USED, 2026-11-30) they are not comparable and left out.
    out = []
    for path in sorted(RUNS.glob("*/*/score.json")):
        s = json.loads(path.read_text(encoding="utf-8"))
        problems = max(1, s.get("problems") or 1)
        tokens = sum((s.get(f"{r}_calls") or {}).get("completion_tokens", 0) for r in ROLES)
        out.append({"candidate": s["candidate"], "model": s["model"], "parent": s.get("parent"),
                    "condition": s.get("condition"), "reference": False,
                    "screen": subset_mean(s["exams"], ids[:SCREEN]), "full": subset_mean(s["exams"], ids),
                    "scored_exams": s.get("scored_exams"), "problems_failed": s.get("problems_failed"),
                    "missing_parts": s.get("missing_parts"),
                    "calls_per_problem": round(sum((s.get(f"{r}_calls") or {}).get("calls", 0)
                                                   for r in ROLES) / problems, 2),
                    "fallback_problems": s.get("fallback_problems"),
                    "completion_tokens_per_problem": round(tokens / problems),
                    "helper_calls": (s.get("helper_calls") or {}).get("calls", 0),
                    "rationale": s.get("rationale"), "path": str(path.parent)})
    for row in out:
        score = row["full"] if row["full"] is not None else row["screen"]
        cost = row.get("completion_tokens_per_problem")
        row["pareto"] = score is not None and cost is not None and not any(
            other is not row and other["model"] == row["model"] and other.get("completion_tokens_per_problem") is not None
            and (other["full"] if other["full"] is not None else other["screen"]) is not None
            and (other["full"] if other["full"] is not None else other["screen"]) > score
            and other["completion_tokens_per_problem"] <= cost for other in out)
    return out


def fmt(value) -> str:
    return "" if value is None else f"{value:.1f}"


def common_lines(table: list[dict]) -> list[str]:
    """One row per candidate over the target models: gains over c000 per model, mean and worst."""
    models = list(TARGETS)
    by = {(r["candidate"], r["model"]): r for r in table if not r["reference"]}
    cands = sorted({c for c, m in by if m in models})
    short = [m.rsplit("/", 1)[-1] for m in models]
    head = " | ".join(f"{s} screen / full" for s in short)
    lines = ["## Common harness (all target models)", "",
             "Gain = points over c000 on the same model and exams. A candidate is promoted when its mean "
             "screen gain over its parent exceeds the margin and no model loses more than the margin.", "",
             f"| candidate | parent | {head} | mean gain screen / full | worst gain screen / full |",
             "|---|---|" + "---|" * len(models) + "---|---|"]
    for c in cands:
        cells = [" / ".join(fmt((by.get((c, m)) or {}).get(col)) for col in ("screen", "full")) for m in models]
        stats = []
        for col in ("screen", "full"):
            g = gains(by, c, "c000_baseline", models, col)
            stats.append((f"{sum(g.values()) / len(g):+.1f}", f"{min(g.values()):+.1f}") if g else ("", ""))
        parent = next((by[(c, m)]["parent"] for m in models if (c, m) in by), "") or ""
        lines.append(f"| {c} | {parent} | " + " | ".join(cells) +
                     f" | {stats[0][0]} / {stats[1][0]} | {stats[0][1]} / {stats[1][1]} |")
    return lines + [""]


def rebuild() -> dict:
    with locked():
        table = rows()
        by_model = {}
        for row in table:
            by_model.setdefault(row["model"], []).append(row)
        for model_rows in by_model.values():
            model_rows.sort(key=lambda r: (-(r["full"] if r["full"] is not None else -1),
                                           -(r["screen"] if r["screen"] is not None else -1)))
        result = {"updated_utc": datetime.now(timezone.utc).isoformat(), "screen_exams": SCREEN,
                  "search_set": str(SEARCH_SET.relative_to(ROOT)), "models": by_model}
        common.save_json(BASE / "frontier.json", result)
        lines = [f"# Meta-harness frontier ({result['updated_utc'][:16]} UTC)", "",
                 f"screen = first {SCREEN} exams of {SEARCH_SET.name}; full = all of it. Mean exam %, graded by Kimi K3.1 Pro "
                 "alone (the search judge; the held-out test uses the benchmark's three judges).", ""]
        lines += common_lines(table)
        for model, model_rows in sorted(by_model.items()):
            lines += [f"## {model}", "", "| candidate | parent | condition | screen | full | failed problems | "
                      "non-thinking fallbacks | missing parts | calls/problem | tokens/problem | pareto |", "|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in model_rows:
                lines.append(f"| {r['candidate']} | {r['parent'] or ''} | {r['condition'] or ''} | {fmt(r['screen'])} | "
                             f"{fmt(r['full'])} | {r.get('problems_failed', '')} | {r.get('fallback_problems', '')} | {r.get('missing_parts', '')} | "
                             f"{r.get('calls_per_problem', '')} | {r.get('completion_tokens_per_problem', '')} | "
                             f"{'*' if r['pareto'] else ''} |")
            lines.append("")
        (BASE / "frontier.md").write_text("\n".join(lines), encoding="utf-8")
        return result


def log_iteration(iteration: int, candidates: list[str], note: str) -> None:
    with locked():
        with (BASE / "history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "iteration": iteration,
                                "candidates": candidates, "note": note}, ensure_ascii=False) + "\n")


def gains(table: dict, cid: str, ref: str, models: list[str], column: str) -> dict | None:
    """Per-model gain of cid over ref in a column (screen or full), or None if any score is missing."""
    out = {}
    for model in models:
        a, b = table.get((cid, model)), table.get((ref, model))
        if not a or not b or a[column] is None or b[column] is None:
            return None
        out[model] = a[column] - b[column]
    return out


def promote(candidates: list[str], models: list[str], margin: float) -> list[tuple[str, str]]:
    """One common harness for all models (user, 2026-11-28): a candidate earns the full search set on
    every model when its screen scores beat its parent's by more than `margin` points on average over the
    models, and no model loses more than `margin`. Each gain is measured on that model against the same
    model's parent score, so a weak and a strong model weigh the same. A candidate without a parent
    (c000) is always promoted."""
    table = {(r["candidate"], r["model"]): r for r in rows() if not r["reference"]}
    out = []
    for cid in candidates:
        rows_of = [table.get((cid, m)) for m in models]
        if not all(r and r["screen"] is not None for r in rows_of):
            continue
        parent = rows_of[0]["parent"]
        if parent is None:
            out += [(cid, m) for m in models]
            continue
        # Per model, the parent's screen score; c000's where the parent never ran on that model (a target
        # added later). No reference on some model: not promoted (the c000 bootstrap provides one).
        delta = {}
        for model in models:
            for ref in (parent, "c000_baseline"):
                d = gains(table, cid, ref, [model], "screen")
                if d is not None:
                    delta[model] = d[model]
                    break
        if len(delta) == len(models) and sum(delta.values()) / len(delta) > margin \
                and min(delta.values()) > -margin:
            out += [(cid, m) for m in models]
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command")
    log = sub.add_parser("log")
    log.add_argument("--iteration", type=int, required=True)
    log.add_argument("--candidates", nargs="+", required=True)
    log.add_argument("--note", required=True)
    pro = sub.add_parser("promote", help="Print 'candidate model' lines that earned the full search set")
    pro.add_argument("--candidates", nargs="+", required=True)
    pro.add_argument("--models", nargs="+", required=True)
    pro.add_argument("--margin", type=float, default=2.0)
    args = p.parse_args()
    if args.command == "promote":
        for cid, model in promote(args.candidates, args.models, args.margin):
            print(cid, model)
        return 0
    if args.command == "log":
        log_iteration(args.iteration, args.candidates, args.note)
    rebuild()
    print((BASE / "frontier.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
