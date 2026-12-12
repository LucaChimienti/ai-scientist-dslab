"""Meta-harness: the seed equals the baseline, ctx gating, answer acceptance, lint, retries, immutability. No network."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from baseline_multimodal_harness import per_problem
from baseline_multimodal_harness.models import KIMI
from meta_harness import api, lint, runner

TARGET = "CSCS-Inference/swiss-ai/Apertus-v1.5-70B"
HELPER = "RCP-AIaaS/moonshotai/Kimi-K3.1-Pro"
PROBLEM = {"problem_id": "2", "title": "Feder", "pages": [1, 3], "figure_pages": [3], "context": "Eine Feder.",
           "figure_descriptions": [], "parts": [
               {"question_id": "2a", "type": "multiple_choice", "max_points": 1, "question": "Welche?",
                "options": {"a": "x", "b": "y"}},
               {"question_id": "2b", "type": "free_response", "max_points": 2.5, "question": "Warum?", "options": None}]}
GOOD = {"answers": [{"question_id": "2a", "type": "multiple_choice", "answer": "b"},
                    {"question_id": "2b", "type": "free_response", "answer": "Weil $k=1$."}]}


def context(tmp: Path, **kw) -> api.Context:
    pages = {}
    for n in (1, 2, 3):
        pages[n] = tmp / f"exam_p{n:02d}.png"
        pages[n].write_bytes(b"\x89PNG fake " + bytes([n]))
    return api.Context(exam_id="PhysikI/abc", problem=PROBLEM, pages=pages, page_count=3, target=TARGET,
                       out=tmp / "problems" / "2", **kw)


def reply_for(text: str, finish: str = "stop"):
    def fake(request, folder, model, settings):
        (folder / "response.txt").write_text(text, encoding="utf-8")
        return api.Reply(text=text, reasoning="", finish_reason=finish, model=model, seconds=0.1,
                         usage={"prompt_tokens": 10, "completion_tokens": 5}, folder=folder)
    return fake


class SeedTest(unittest.TestCase):
    def test_c000_prompt_equals_baseline(self):
        module = runner.load_candidate("c000_baseline")
        self.assertEqual(module.problem_prompt(PROBLEM), per_problem.problem_prompt(PROBLEM, "pages"))
        self.assertEqual(module.RETRY_NOTE, per_problem.RETRY_NOTE)
        self.assertEqual(module.MAX_ATTEMPTS, per_problem.MAX_ATTEMPTS)

    def test_c000_passes_lint(self):
        self.assertEqual(lint.check_source(runner.candidate_path("c000_baseline").read_text(encoding="utf-8"),
                                           references=frozenset(), names=frozenset()), [])


class ContextTest(unittest.TestCase):
    def test_undeclared_model_refused_before_any_request(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(api, "_stream") as stream:
            ctx = context(Path(tmp))
            with self.assertRaises(PermissionError):
                ctx.call("hi", model=HELPER)
            stream.assert_not_called()

    def test_declared_helper_is_logged_as_helper(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(api, "_stream", reply_for("{}")):
            ctx = context(Path(tmp), helpers=frozenset({HELPER}))
            ctx.call("hi", [1, ("crop", b"png")], model=HELPER, label="extract")
            record = ctx.call_records()[0]
            self.assertEqual((record["role"], record["images"]), ("helper", 2))
            request = json.loads(next((Path(tmp) / "problems/2/calls").glob("001_extract/request.json")).read_text())
            self.assertEqual([i.get("page") for i in request["images"]], [1, None])

    def test_excluded_page_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = context(Path(tmp))
            del ctx.pages[2]
            with self.assertRaises(ValueError):
                ctx.page_png(2)

    def test_call_budget(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(api, "_stream", reply_for("x")), \
                patch.object(api, "MAX_CALLS_PER_PROBLEM", 2):
            ctx = context(Path(tmp))
            ctx.call("a"), ctx.call("b")
            with self.assertRaises(api.BudgetExceeded):
                ctx.call("c")

    def test_dataset_text_marks_condition(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = context(Path(tmp))
            self.assertIn("Welche?", ctx.dataset_text())
            self.assertTrue(ctx.used_dataset_text)


class AcceptTest(unittest.TestCase):
    def test_keeps_valid_listed_entries_only(self):
        value = {"answers": [{"question_id": "2b", "type": "free_response", "answer": "ok"},
                             {"question_id": "2a", "type": "free_response", "answer": "b"},   # wrong type
                             {"question_id": "2b", "type": "free_response", "answer": "dup"},
                             {"question_id": "9z", "type": "free_response", "answer": "extra"}]}
        kept, missing = runner.accept(value, PROBLEM)
        self.assertEqual([(a["question_id"], a["answer"]) for a in kept], [("2b", "ok")])
        self.assertEqual(missing, ["2a"])

    def test_invalid_mc_label_dropped(self):
        kept, missing = runner.accept({"answers": [{"question_id": "2a", "type": "multiple_choice",
                                                    "answer": "Option B because"}]}, PROBLEM)
        self.assertEqual((kept, missing), ([], ["2a", "2b"]))

    def test_garbage(self):
        self.assertEqual(runner.accept(None, PROBLEM), ([], ["2a", "2b"]))


class RunProblemTest(unittest.TestCase):
    def test_c000_retries_with_note_then_completes(self):
        module = runner.load_candidate("c000_baseline")
        replies = iter([reply_for("not json"), reply_for(json.dumps(GOOD))])
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(api, "_stream", lambda *a: next(replies)(*a)), contextlib.redirect_stdout(io.StringIO()):
            ctx = context(Path(tmp))
            record = runner.run_problem(module, ctx)
            self.assertEqual(record["status"], "completed")
            self.assertEqual(record["calls"]["target"]["calls"], 2)
            prompts = [json.loads(p.read_text())["prompt"] for p in sorted((Path(tmp) / "problems/2/calls").glob("*/request.json"))]
            self.assertNotIn(per_problem.RETRY_NOTE, prompts[0])
            self.assertTrue(prompts[1].endswith(per_problem.RETRY_NOTE))
            # Reused on a rerun, no new calls.
            again = runner.run_problem(module, context(Path(tmp)))
            self.assertTrue(again["reused"])

    def test_candidate_crash_is_recorded_as_failed(self):
        class Broken:
            META = {"name": "x"}
            @staticmethod
            def answer_problem(ctx):
                raise RuntimeError("boom")
        with tempfile.TemporaryDirectory() as tmp:
            record = runner.run_problem(Broken, context(Path(tmp)))
            self.assertEqual((record["status"], record["error"]["type"]), ("failed", "RuntimeError"))


class LintTest(unittest.TestCase):
    def test_leaky_candidate_rejected(self):
        source = '''
import pathlib
from meta_harness.api import parse_json
HINT = "the period of the pendulum is two pi times the square root of l over g"
def answer_problem(ctx):
    data = open("data/prepared_solutions/PhysikI/abcdefgh/answers.json").read()
    return ctx.pages[1].read_text()
'''
        refs = lint.shingles("Solution: the period of the pendulum is two pi times the square root of l over g.")
        problems = "\n".join(lint.check_source(source, references=frozenset(refs), names=frozenset({"abcdefgh"})))
        for expected in ("import pathlib", "open not allowed", "project data paths", "dataset courses/exams",
                         "8-word runs", ".read_text"):
            self.assertIn(expected, problems)


class ImmutabilityTest(unittest.TestCase):
    def test_changed_candidate_cannot_reuse_its_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            pair = Path(tmp) / "pair"
            runner.claim_folder(pair, "c000_baseline", TARGET)
            self.assertTrue((pair / "harness.py").exists())
            with patch.object(runner, "code_sha", return_value="different"):
                with self.assertRaises(ValueError):
                    runner.claim_folder(pair, "c000_baseline", TARGET)


class AggregateTest(unittest.TestCase):
    def test_condition_and_mean(self):
        calls = {"target": {"calls": 2, "prompt_tokens": 1, "completion_tokens": 1, "seconds": 1, "completed": 2},
                 "helper": {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0, "completed": 0}}
        base = {"status": "scored", "calls": calls, "problems": 2, "problems_failed": 0, "problems_partial": 0,
                "missing_question_ids": []}
        score = {"exams": {"a": {**base, "percentage": 10.0, "condition": "target_only"},
                           "b": {**base, "percentage": 30.0, "condition": "helper_assisted"},
                           "c": {"status": "error"}}}
        runner.aggregate(score)
        self.assertEqual((score["mean_percent"], score["scored_exams"], score["condition"]), (20.0, 2, "helper_assisted"))


class ThinkingFallbackTest(unittest.TestCase):
    def run_with_timeout_first(self, target, settings):
        seen = []
        def fake(request, folder, model, s):
            seen.append((model, s.thinking))
            if len(seen) == 1:
                raise api.TimeLimit("cut off")
            return reply_for("{}")(request, folder, model, s)
        with tempfile.TemporaryDirectory() as tmp, patch.object(api, "_stream", fake), \
                contextlib.redirect_stdout(io.StringIO()):
            ctx = context(Path(tmp), settings=settings)
            ctx.target = target
            reply = ctx.call("solve", [1], label="answer")
            return seen, reply, ctx.call_records()

    def test_apertus_thinking_falls_back_to_apertus_without_thinking(self):
        seen, reply, records = self.run_with_timeout_first(api.APERTUS_THINKING, api.Settings(thinking="on"))
        self.assertEqual(seen, [(api.APERTUS_THINKING, "on"), (api.APERTUS, "off")])
        self.assertTrue(reply.fallback)
        self.assertEqual([r["role"] for r in records], ["target", "target_fallback"])
        self.assertEqual(records[0]["status"], "time_limit")

    def test_gemma_falls_back_to_thinking_off(self):
        seen, reply, _ = self.run_with_timeout_first(api.GEMMA, api.Settings(thinking="on"))
        self.assertEqual(seen, [(api.GEMMA, "on"), (api.GEMMA, "off")])

    def test_second_time_limit_raises(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(api, "_stream", side_effect=api.TimeLimit("cut")), contextlib.redirect_stdout(io.StringIO()):
            ctx = context(Path(tmp), settings=api.Settings(thinking="on"))
            ctx.target = api.GEMMA
            with self.assertRaises(api.TimeLimit):
                ctx.call("solve")
            self.assertEqual(len(ctx.call_records()), 2)

    def test_non_thinking_target_has_no_fallback(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(api, "_stream", side_effect=api.TimeLimit("cut")):
            ctx = context(Path(tmp))  # Apertus 70B (non-thinking)
            with self.assertRaises(api.TimeLimit):
                ctx.call("solve")
            self.assertEqual(len(ctx.call_records()), 1)

    def test_policy_change_refuses_old_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            pair = Path(tmp) / "pair"
            runner.claim_folder(pair, "c000_baseline", api.GEMMA)
            with patch.object(runner.api, "POLICY", {"version": 99}):
                with self.assertRaises(ValueError):
                    runner.claim_folder(pair, "c000_baseline", api.GEMMA)


class CommonHarnessTest(unittest.TestCase):
    GOOD = '''"""Docstring may say Gemma."""
from meta_harness.api import parse_json
META = {"name": "c009_x", "parent": "c004_transcribe_solve", "rationale": "Apertus misreads pages",
        "helpers": [], "settings": {"default": {"max_tokens": 8000}}}
def answer_problem(ctx):
    return parse_json(ctx.call("Solve.", ctx.problem_pages).text)
'''

    def test_generic_candidate_passes(self):
        self.assertEqual(lint.check_common(self.GOOD), [])

    def test_model_specific_code_rejected(self):
        bad = self.GOOD.replace('{"default": {"max_tokens": 8000}}',
                                '{"default": {"thinking": "on"}, "CSCS-Inference/google/gemma-4-31B-it": {}}')
        bad = bad.replace('ctx.call("Solve.", ctx.problem_pages)',
                          'ctx.call("Solve." if "gemma" in ctx.target else "Go.", ctx.problem_pages)')
        problems = "\n".join(lint.check_common(bad))
        for expected in ("only have 'default'", "may not set ['thinking']", "ctx.target", "names a model (gemma)"):
            self.assertIn(expected, problems)

    def test_seed_exempt(self):
        self.assertEqual(lint.check("c000_baseline"), [])

    def test_thinking_switch_dropped_on_model_without_toggle(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(api, "_stream", reply_for("{}")):
            ctx = context(Path(tmp))
            ctx.target = api.MISTRAL
            ctx.call("x", thinking="off", label="final")
            self.assertTrue(ctx.call_records()[0]["label"].endswith("_nothinkctl"))

    def test_setup_settings_apply_to_targets_only(self):
        module = runner.load_candidate("c000_baseline")
        self.assertEqual(runner.target_settings(module, api.APERTUS_THINKING).thinking, "on")
        self.assertEqual(runner.target_settings(module, api.MISTRAL).thinking, "auto")

    def test_temperature_starts_at_one_and_candidates_may_change_it(self):
        class Default:
            META = {"settings": {}}
        class Cooler:
            META = {"settings": {"default": {"temperature": 0.3, "max_tokens": 9000}}}
        for model in (api.APERTUS_THINKING, api.MISTRAL):
            self.assertEqual(runner.target_settings(Default, model).temperature, 1.0)
            s = runner.target_settings(Cooler, model)
            self.assertEqual((s.temperature, s.max_tokens), (0.3, 9000))
        self.assertEqual(runner.target_settings(Cooler, api.APERTUS_THINKING).thinking, "on")  # still fixed
        seen = []
        def fake(request, folder, model, settings):
            seen.append(request["temperature"])
            return reply_for("{}")(request, folder, model, settings)
        with tempfile.TemporaryDirectory() as tmp, patch.object(api, "_stream", fake):
            ctx = context(Path(tmp), settings=runner.target_settings(Default, api.MISTRAL))
            ctx.target = api.MISTRAL
            ctx.call("x")
            ctx.call("x", temperature=0.2)
        self.assertEqual(seen, [1.0, 0.2])

    def test_lint_allows_sampling_changes(self):
        ok = self.GOOD.replace('ctx.call("Solve.", ctx.problem_pages)', 'ctx.call("Solve.", ctx.problem_pages, temperature=0.3)')
        ok = ok.replace('{"default": {"max_tokens": 8000}}', '{"default": {"top_p": 0.9, "temperature": 0.7}}')
        self.assertEqual(lint.check_common(ok), [])

    def test_judges_recorded_and_enforced(self):
        self.assertEqual(runner.JUDGES_USED, (KIMI,))
        with tempfile.TemporaryDirectory() as tmp:
            pair = Path(tmp) / "pair"
            runner.claim_folder(pair, "c000_baseline", api.MISTRAL)
            self.assertEqual(json.loads((pair / "candidate.json").read_text())["judges"], [KIMI])
            with patch.object(runner, "JUDGES_USED", ("a", "b", "c")):
                with self.assertRaises(ValueError):
                    runner.claim_folder(pair, "c000_baseline", api.MISTRAL)


class ProposerSandboxTest(unittest.TestCase):
    def setUp(self):
        from meta_harness import proposer
        self.proposer = proposer
        self.tmp = tempfile.TemporaryDirectory()
        self.cands = Path(self.tmp.name) / "candidates"
        (self.cands / "c000_baseline").mkdir(parents=True)
        (self.cands / "c000_baseline" / "harness.py").write_text("# seed\n")
        self.patches = [patch.object(proposer, "CANDIDATES", self.cands)]
        for p in self.patches:
            p.start()
        self.session = proposer.Session(99, [api.APERTUS_THINKING, api.MISTRAL])

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def test_reads_only_inside_meta_harness(self):
        for path in ("data/prepared_solutions", "src/baseline_multimodal_harness/per_problem.py", "../", ".env",
                     "src/meta_harness/../../data/items"):
            self.assertTrue(self.session.run_tool("read_file", json.dumps({"path": path})).startswith("ERROR"), path)
        self.assertIn("SETUP_DEFAULTS", self.session.run_tool("grep", json.dumps(
            {"pattern": "^SETUP_DEFAULTS", "path": "src/meta_harness/api.py"})))

    def test_writes_only_new_own_candidates(self):
        seed = str(self.cands / "c000_baseline" / "harness.py")
        self.assertTrue(self.session.run_tool("write_file", json.dumps({"path": seed, "content": "x"})).startswith("ERROR"))
        self.assertTrue(self.session.run_tool("copy_candidate", json.dumps(
            {"source": "c000_baseline", "new_id": "Bad-Name"})).startswith("ERROR"))
        self.assertTrue(self.session.run_tool("copy_candidate", json.dumps(
            {"source": "c000_baseline", "new_id": "c000_again"})).startswith("ERROR"))  # number taken
        out = self.session.run_tool("copy_candidate", json.dumps({"source": "c000_baseline", "new_id": "c001_try"}))
        self.assertFalse(out.startswith("ERROR"), out)
        mine = str(self.cands / "c001_try" / "harness.py")
        self.assertEqual(self.session.run_tool("edit_file", json.dumps({"path": mine, "old": "# seed", "new": "# mine"})),
                         f"Edited {mine}.")
        self.assertEqual((self.cands / "c000_baseline" / "harness.py").read_text(), "# seed\n")
        outside = str(Path(self.tmp.name) / "evil.py")
        self.assertTrue(self.session.run_tool("write_file", json.dumps({"path": outside, "content": "x"})).startswith("ERROR"))

    def test_log_requires_lint(self):
        with patch.object(self.proposer.lint, "check", return_value=["bad import"]):
            out = self.session.run_tool("log_iteration", json.dumps({"candidates": ["c001_try"], "note": "n"}))
        self.assertTrue(out.startswith("ERROR: Fix lint first"), out)
        self.assertIsNone(self.session.logged)


class PromoteTest(unittest.TestCase):
    def table(self, screens):
        from meta_harness import frontier
        rows = []
        for (cid, parent), per_model in screens.items():
            for model, screen in per_model.items():
                rows.append({"candidate": cid, "parent": parent, "model": model, "screen": screen, "full": None,
                             "reference": False})
        return patch.object(frontier, "rows", return_value=rows)

    def test_joint_rule(self):
        from meta_harness import frontier
        a, g = api.APERTUS_THINKING, api.GEMMA
        screens = {("c000_baseline", None): {a: 4.0, g: 78.0},
                   ("c010_both", "c000_baseline"): {a: 9.0, g: 80.0},      # mean +3.5, worst +2  -> promoted
                   ("c011_one", "c000_baseline"): {a: 4.0, g: 90.0},       # mean +6, worst 0     -> promoted
                   ("c012_hurts", "c000_baseline"): {a: 14.0, g: 75.0},    # mean +3.5, worst -3  -> not
                   ("c013_small", "c000_baseline"): {a: 5.0, g: 79.0}}     # mean +1              -> not
        with self.table(screens):
            got = frontier.promote(["c010_both", "c011_one", "c012_hurts", "c013_small"], [a, g], 2.0)
        self.assertEqual(sorted({c for c, _ in got}), ["c010_both", "c011_one"])
        self.assertEqual(len(got), 4)  # promoted on every model

    def test_parent_missing_on_new_target_uses_c000(self):
        from meta_harness import frontier
        a, m = api.APERTUS_THINKING, api.MISTRAL
        screens = {("c000_baseline", None): {a: 4.0, m: 30.0},
                   ("c004_transcribe_solve", "c000_baseline"): {a: 13.0},          # never ran on Mistral
                   ("c020_x", "c004_transcribe_solve"): {a: 15.0, m: 36.0},       # +2 vs c004, +6 vs c000
                   ("c021_y", "c004_transcribe_solve"): {a: 13.0, m: 31.0}}       # +0, +1: mean 0.5
        with self.table(screens):
            got = frontier.promote(["c020_x", "c021_y"], [a, m], 2.0)
        self.assertEqual(sorted({c for c, _ in got}), ["c020_x"])


class GradeRetryTest(unittest.TestCase):
    def test_retries_keep_saved_grades_and_give_up_after_the_last_attempt(self):
        import threading
        with tempfile.TemporaryDirectory() as tmp:
            grades = Path(tmp) / "grades"
            grades.mkdir()
            (grades / "kept.json").write_text("{}")
            calls = []

            def flaky(*args, **kwargs):
                calls.append(1)
                if len(calls) < 3:
                    raise TimeoutError("Time budget exceeded")
                return {"percentage": 50.0}
            with patch.object(runner, "grade_exam", flaky), patch.object(runner.time, "sleep"), \
                    contextlib.redirect_stdout(io.StringIO()):
                report = runner.grade_with_retries(Path("a"), Path("s"), grades, threading.Semaphore(1), label="x")
                self.assertEqual(report["percentage"], 50.0)
                self.assertTrue((grades / "kept.json").exists())  # partial grades are reused, not set aside
                calls.clear()
                with patch.object(runner, "grade_exam", side_effect=TimeoutError("Time budget exceeded")):
                    with self.assertRaises(TimeoutError):
                        runner.grade_with_retries(Path("a"), Path("s"), grades, threading.Semaphore(1), label="x")


class GradingQueueTest(unittest.TestCase):
    def run_pair(self, grade_answered, *, grade=True):
        self.answered = []

        def run_exam(module, cid, model, snapshot, pair, **kwargs):
            self.assertFalse(kwargs["grade"])
            self.answered.append(snapshot["exam_id"])
            return {"exam_id": snapshot["exam_id"], "status": "answered", "condition": "target_only",
                    "calls": {}, "missing_question_ids": [], "problems": 1,
                    "problems_failed": 0, "problems_partial": 0}

        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "run_exam", run_exam), \
                patch.object(runner, "grade_answered", grade_answered), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            return runner.run_pair("c000_baseline", runner.TARGETS[0], [{"exam_id": e} for e in ("a/1", "b/2", "c/3")],
                                   Path(tmp), exam_workers=1, answer_workers=1,
                                   grade_lock=threading.Semaphore(1), grade=grade)

    def test_waiting_for_grading_does_not_block_answering(self):
        def grade(entry, *args, **kwargs):
            deadline = time.monotonic() + 10
            while len(self.answered) < 3:  # grading cannot finish before every exam is answered
                if time.monotonic() > deadline:
                    raise TimeoutError("answering waited for grading")
                time.sleep(0.01)
            return {**entry, "status": "scored", "percentage": 50.0}
        score = self.run_pair(grade)
        self.assertEqual([e["status"] for e in score["exams"].values()], ["scored"] * 3)
        self.assertEqual((score["scored_exams"], score["mean_percent"]), (3, 50.0))

    def test_failed_grading_marks_only_its_exam(self):
        def grade(entry, *args, **kwargs):
            if entry["exam_id"] == "b/2":
                raise RuntimeError("judge down")
            return {**entry, "status": "scored", "percentage": 50.0}
        score = self.run_pair(grade)
        self.assertEqual({k: e["status"] for k, e in score["exams"].items()},
                         {"a/1": "scored", "b/2": "error", "c/3": "scored"})

    def test_no_grade_only_answers(self):
        score = self.run_pair(lambda *a, **k: self.fail("graded"), grade=False)
        self.assertEqual({e["status"] for e in score["exams"].values()}, {"answered"})


class SurrogateTest(unittest.TestCase):
    def test_lone_surrogates_are_replaced_so_the_record_saves(self):
        bad = json.loads('"x \\udccd y"')
        kept, missing = runner.accept({"answers": [{"question_id": "2a", "type": "multiple_choice", "answer": "a"},
                                                   {"question_id": "2b", "type": "free_response", "answer": bad}]},
                                      PROBLEM)
        self.assertEqual(missing, [])
        self.assertEqual(kept[1]["answer"], "x \ufffd y")
        kept[1]["answer"].encode("utf-8")
        self.assertEqual(runner.clean({"e": [bad]}), {"e": ["x \ufffd y"]})


if __name__ == "__main__":
    unittest.main()
