"""Offline tests of the text mode of src/meta_harness (META_HARNESS_MODE=text, mode.py), and that the
pages mode keeps its folders, targets and api.POLICY. The mode is read once at import, so each check runs
in a fresh interpreter with the environment variable set."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest

ROOT = Path(__file__).resolve().parents[1]
APERTUS = "CSCS-Inference/swiss-ai/Apertus-v1.5-70B"
APERTUS_THINKING = "CSCS-Inference/swiss-ai/Apertus-v1.5-70B-thinking"
MISTRAL = "RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506"
GEMMA = "CSCS-Inference/google/gemma-4-31B-it"

PROBLEM = {"problem_id": "2", "title": "Pendel", "context": "Ein Pendel der Laenge l schwingt.",
           "figure_descriptions": ["[FIGURE: a pendulum of length l at angle phi]"], "pages": [1, 3], "figure_pages": [3],
           "parts": [{"question_id": "2a", "type": "free_response", "max_points": 2, "question": "Bestimme T."},
                     {"question_id": "2b", "type": "multiple_choice", "max_points": 1, "question": "Welche?",
                      "options": {"a": "eins", "b": "zwei"}}]}


def run(code: str, mode: str | None) -> dict:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONIOENCODING": "utf-8"}
    env.pop("META_HARNESS_MODE", None)
    if mode:
        env["META_HARNESS_MODE"] = mode
    out = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=ROOT, env=env, capture_output=True,
                         text=True, encoding="utf-8", timeout=120)
    if out.returncode:
        raise AssertionError(out.stderr[-3000:])
    return json.loads(out.stdout.strip().splitlines()[-1])


class TextMode(unittest.TestCase):
    def test_folders_targets_and_heldout(self):
        got = run("""
            import json
            from meta_harness import api, frontier, lint, mode, proposer, runner, test_heldout
            print(json.dumps({"runs": mode.rel(runner.RUNS), "cands": mode.rel(runner.CANDIDATES),
                              "lint": mode.rel(lint.CANDIDATES), "prop": mode.rel(proposer.CANDIDATES),
                              "base": mode.rel(frontier.BASE), "out": mode.rel(test_heldout.OUT),
                              "targets": list(runner.TARGETS), "ftargets": list(frontier.TARGETS),
                              "heldout": list(test_heldout.HELDOUT_MODELS), "doc": mode.PROPOSER_DOC.name,
                              "policy_input": api.POLICY.get("input"), "fixed": api.SETUP_FIXED.get(api.APERTUS)}))
        """, "text")
        self.assertEqual(got["runs"], "data/meta_harness_text/runs")
        self.assertEqual({got["cands"], got["lint"], got["prop"]}, {"src/meta_harness/candidates_text"})
        self.assertEqual(got["base"], "data/meta_harness_text")
        self.assertEqual(got["out"], "data/benchmark_sets/benchmark_v2_meta_harness_text")
        self.assertEqual(got["targets"], [APERTUS, MISTRAL])
        self.assertEqual(got["ftargets"], [APERTUS, MISTRAL])
        self.assertEqual(got["heldout"], [GEMMA])
        self.assertEqual(got["doc"], "PROPOSER_TEXT.md")
        self.assertTrue(got["policy_input"].startswith("text"))
        self.assertEqual(got["fixed"], {"thinking": "off"})

    def test_pages_mode_unchanged(self):
        got = run("""
            import json
            from meta_harness import api, frontier, lint, mode, runner, test_heldout
            print(json.dumps({"runs": mode.rel(runner.RUNS), "cands": mode.rel(lint.CANDIDATES),
                              "base": mode.rel(frontier.BASE), "out": mode.rel(test_heldout.OUT),
                              "targets": list(runner.TARGETS), "heldout": list(test_heldout.HELDOUT_MODELS),
                              "policy": api.POLICY, "paths": mode.paths("data/meta_harness/runs src/meta_harness/candidates")}))
        """, None)
        self.assertEqual(got["runs"], "data/meta_harness/runs")
        self.assertEqual(got["cands"], "src/meta_harness/candidates")
        self.assertEqual(got["base"], "data/meta_harness")
        self.assertEqual(got["out"], "data/benchmark_sets/benchmark_v2_meta_harness")
        self.assertEqual(got["targets"], [APERTUS_THINKING, MISTRAL])
        self.assertEqual(got["heldout"], [GEMMA])
        self.assertEqual(got["paths"], "data/meta_harness/runs src/meta_harness/candidates")
        # The pages policy as on main (Joan's version 4, 2026-12-11): no text-only entries leak into it
        # (claim_folder refuses a folder run under another one).
        self.assertEqual(set(got["policy"]), {"version", "thinking_fallback", "setup_defaults", "setup_fixed",
                                              "time_limit", "max_calls_per_problem"})
        self.assertEqual(got["policy"]["version"], 4)
        self.assertEqual(set(got["policy"]["setup_defaults"]), {APERTUS_THINKING, MISTRAL, GEMMA})
        self.assertNotIn("strong_setup", got["policy"])

    def test_seed_prompt_equals_benchmark_text_prompt(self):
        got = run(f"""
            import json
            from baseline_multimodal_harness import per_problem
            from meta_harness import lint, runner
            problem = {PROBLEM!r}
            module = runner.load_candidate("c000_baseline")
            seed = module.problem_prompt(problem, per_problem.problem_text(problem))
            print(json.dumps({{"same": seed == per_problem.problem_prompt(problem, "text"),
                              "lint": lint.check("c000_baseline"), "common": lint.check_common(
                                  runner.candidate_path("c000_baseline").read_text(encoding="utf-8"))}}))
        """, "text")
        self.assertTrue(got["same"])
        self.assertEqual(got["lint"], [])
        # Exempt by name like the pages seed (it calls lower_effort(ctx.target, ...) as the baseline does).
        self.assertEqual([p for p in got["common"] if "ctx.target" not in p], [])

    def test_context_text_input_and_fixed_thinking(self):
        got = run(f"""
            import json, tempfile
            from pathlib import Path
            from meta_harness import api
            problem = {PROBLEM!r}
            sent = []
            with tempfile.TemporaryDirectory() as tmp:
                ctx = api.Context(exam_id="X/y", problem=problem, pages={{}}, page_count=4, target=api.APERTUS,
                                  out=Path(tmp), settings=api.Settings(thinking="off"))
                ctx._send = lambda model, current, messages, json_mode, label, role, meta: sent.append(
                    (current.thinking, label, messages[-1]["content"])) or "reply"
                text = ctx.problem_text()
                ctx.call("hi", (), thinking="on", label="step")
                try:
                    ctx.call("hi", (3,))
                    refused = False
                except ValueError:
                    refused = True
                print(json.dumps({{"text": text, "flag": ctx.used_dataset_text, "pages": ctx.problem_pages,
                                  "figs": ctx.figure_pages, "sent": sent, "refused": refused}}))
        """, "text")
        self.assertIn("[FIGURE: a pendulum of length l at angle phi]", got["text"])
        self.assertIn("Part [2b] (1 points):", got["text"])
        self.assertFalse(got["flag"])  # the text is the input in text mode: no dataset_text condition
        self.assertEqual((got["pages"], got["figs"]), ([], []))
        self.assertEqual(got["sent"], [["off", "step_nothinkfixed", "hi"]])
        self.assertTrue(got["refused"])  # no page images in text mode

    def test_proposer_never_reads_the_other_search(self):
        for mode, hidden, visible in (("text", "src/meta_harness/candidates/c000_baseline/harness.py",
                                       "src/meta_harness/candidates_text/c000_baseline/harness.py"),
                                      (None, "src/meta_harness/candidates_text/c000_baseline/harness.py",
                                       "src/meta_harness/candidates/c000_baseline/harness.py")):
            got = run(f"""
                import json
                from meta_harness import proposer
                def ok(path):
                    try:
                        proposer.resolve_readable(path)
                        return True
                    except proposer.ToolError:
                        return False
                listing = proposer.Session(1, []).list_dir("src/meta_harness")
                print(json.dumps({{"hidden": ok({hidden!r}), "visible": ok({visible!r}),
                                  "listed": [n for n in listing.splitlines() if n.startswith("candidates")],
                                  "prompt": proposer.user_prompt(1, ["m"])}}))
            """, mode)
            self.assertFalse(got["hidden"], mode)
            self.assertTrue(got["visible"], mode)
            self.assertEqual(len(got["listed"]), 1, mode)
            if mode == "text":
                self.assertIn("data/meta_harness_text/frontier.md", got["prompt"])
                self.assertNotIn("data/meta_harness/", got["prompt"])


if __name__ == "__main__":
    unittest.main()
