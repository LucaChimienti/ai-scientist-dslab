"""Meta-harness: static check, budget, sandbox guard rails and the runner, with a stub model (no API calls)."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from baseline_multimodal_harness.models import Settings
from meta_harness import runner, sandbox, static_check
from meta_harness.interface import BudgetExceeded, Model, ModelCallError, Tools, accept, problem_view

MODEL = "RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506"
PROBLEM = {"problem_id": "1", "title": "Pendel", "context": "Ein Pendel.", "figure_descriptions": [],
           "pages": [1, 2], "figure_pages": [], "pages_source": "heading",
           "parts": [{"question_id": "1a", "type": "free_response", "max_points": 2, "question": "Periode?", "options": {}},
                     {"question_id": "1b", "type": "multiple_choice", "max_points": 1, "question": "Welche?",
                      "options": {"a": "x", "b": "y"}}]}
GOOD = json.dumps({"answers": [{"question_id": "1a", "type": "free_response", "answer": "T = 2\\pi\\sqrt{l/g}"},
                               {"question_id": "1b", "type": "multiple_choice", "answer": "a"}]})


def stub(replies):
    """A backend returning the given texts in turn (a str, or an exception to raise)."""
    replies = list(replies)
    calls = []

    def call(messages, **options):
        calls.append({"messages": messages, **options})
        reply = replies.pop(0) if replies else GOOD
        if isinstance(reply, BaseException):
            raise reply
        return {"text": reply, "reasoning": "", "usage": {"prompt_tokens": 100, "completion_tokens": 50},
                "finish_reason": "stop"}
    call.calls = calls
    return call


class Status(Exception):
    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class StaticCheckTests(unittest.TestCase):
    def test_seeds_pass(self):
        for path in sorted(Path(runner.__file__).with_name("seeds").glob("*.py")):
            with self.subTest(seed=path.name):
                self.assertEqual(static_check.check_source(path.read_text(encoding="utf-8")), [])

    def test_forbidden_constructs(self):
        cases = {"import os\ndef solve(p, m, t): pass": "import of os",
                 "from pathlib import Path\ndef solve(p, m, t): pass": "import from pathlib",
                 "def solve(p, m, t): return open('x')": "name open",
                 "def solve(p, m, t): return m._backend": "attribute _backend",
                 "def solve(p, m, t): return getattr(m, 'x')": "name getattr",
                 "def solve(p, m, t): return t.__class__": "attribute __class__",
                 "def solve(p, m): pass": "solve must take",
                 "def answer(p, m, t): pass": "no top-level function solve"}
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertTrue(any(expected in msg for msg in static_check.check_source(source)))

    def test_exam_text_rejected(self):
        exam = "Berechnen Sie die Schwingungsdauer des mathematischen Pendels mit der Fadenlaenge und Masse"
        index = frozenset(static_check.shingles(exam))
        source = f'HINT = "{exam}"\ndef solve(problem, model, tools):\n    return HINT\n'
        self.assertTrue(any("match exam" in m for m in static_check.check_source(source, index)))
        self.assertEqual(static_check.check_source('def solve(problem, model, tools):\n    return 1\n', index), [])


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())

    def model(self, backend, **budget):
        limits = {"calls": 8, "tokens": 200_000, "model_seconds": 900, "python_runs": 20, **budget}
        return Model(MODEL, Settings(), self.folder, backend=backend, budget=limits, sleep=lambda s: None)

    def test_call_budget(self):
        model = self.model(stub([]), calls=2)
        model.chat("a")
        model.chat("b")
        with self.assertRaises(BudgetExceeded):
            model.chat("c")
        self.assertEqual(len(list((self.folder / "calls").glob("*.json"))), 2)

    def test_token_budget(self):
        model = self.model(stub([]), tokens=150)
        model.chat("a")
        with self.assertRaises(BudgetExceeded):
            model.chat("b")

    def test_rate_limit_retried_without_budget(self):
        backend = stub([Status(429), Status(503), GOOD])
        model = self.model(backend, calls=1)
        self.assertEqual(model.chat("a"), GOOD)
        self.assertEqual(model.used["calls"], 1)

    def test_cut_off_reply_raises(self):
        def cut(messages, **options):
            return {"text": "{", "reasoning": "", "usage": None, "finish_reason": "length"}
        with self.assertRaises(ModelCallError) as caught:
            self.model(cut).chat("a")
        self.assertEqual(caught.exception.kind, "incomplete")

    def test_options_checked(self):
        model = self.model(stub([]))
        with self.assertRaises(ValueError):
            model.chat("a", temperature=1.5)
        with self.assertRaises(ValueError):
            model.chat("a", max_tokens=10 ** 6)
        with self.assertRaises(TypeError):
            model.chat([{"role": "tool", "content": "x"}])

    def test_closed_model_refuses(self):
        model = self.model(stub([]))
        model.close()
        with self.assertRaises(BudgetExceeded):
            model.chat("a")


class ToolsTests(unittest.TestCase):
    def test_view_has_question_side_only(self):
        view = problem_view(PROBLEM)
        self.assertEqual(set(view), {"problem_id", "title", "context", "figure_descriptions", "parts"})
        self.assertEqual(set(view["parts"][0]), {"question_id", "type", "max_points", "question", "options"})

    def test_validate_and_parse(self):
        tools = Tools(PROBLEM, Path(tempfile.mkdtemp()))
        self.assertIsNone(tools.validate(tools.parse_json("```json\n" + GOOD + "\n```")))
        self.assertIn("listed question IDs", tools.validate({"answers": json.loads(GOOD)["answers"][:1]}))
        with self.assertRaises(ValueError):
            tools.parse_json("no json here")
        self.assertIn("1a", tools.default_prompt())
        self.assertIn('"1b": multiple_choice', tools.answer_format())

    def test_accept_rejects_wrong_ids(self):
        with self.assertRaises(ValueError):
            accept(PROBLEM, {"answers": [{"question_id": "9", "type": "free_response", "answer": "x"}]})


class SandboxTests(unittest.TestCase):
    def test_computes(self):
        result = sandbox.run("import sympy as sp\nx = sp.symbols('x')\nprint(sp.diff(x**3, x))")
        self.assertTrue(result["ok"], result["stderr"])
        self.assertEqual(result["stdout"].strip(), "3*x**2")

    def test_guard_rails(self):
        repo_file = str(Path(runner.__file__).resolve())
        for code in [f"open({repo_file!r}).read()", "import socket; socket.socket().connect(('127.0.0.1', 9))",
                     "import subprocess; subprocess.run(['python', '-V'])", "import os; os.listdir('/')"]:
            with self.subTest(code=code):
                result = sandbox.run(code)
                self.assertFalse(result["ok"])
                self.assertIn("PermissionError", result["stderr"])

    def test_no_key_and_timeout(self):
        with mock.patch.dict("os.environ", {"SWISSAI_API_KEY": "sk-test"}):
            result = sandbox.run("import os; print('SWISSAI_API_KEY' in os.environ)")
        self.assertEqual(result["stdout"].strip(), "False")
        self.assertTrue(sandbox.run("while True: pass", timeout=1)["timed_out"])


class FakeExam(unittest.TestCase):
    """A fake prepared exam; grading is replaced by a stub that awards half the points."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.exam = "PhysikI/fake0001"
        items, prepared = self.root / "data/items" / self.exam, self.root / "data/prepared_solutions" / self.exam
        items.mkdir(parents=True)
        prepared.mkdir(parents=True)
        (items / "pages").mkdir()
        (items / "pages" / "exam_p01.png").write_bytes(b"x")
        (items / "pages" / "exam_p02.png").write_bytes(b"x")
        (items / "problem_pages.json").write_text(json.dumps(
            {"exam_id": self.exam, "map_version": "m5", "page_count": 2, "problems": [PROBLEM]}), encoding="utf-8")
        (prepared / "answers.json").write_text(json.dumps({"answers": [
            {"question_id": p["question_id"], "type": p["type"]} for p in PROBLEM["parts"]]}), encoding="utf-8")
        self.harness = self.root / "h.py"
        self.graded = []

    def fake_grade(self, answers, solution, out, judges):
        self.graded.append(out)
        for judge in judges:
            folder = out / runner.model_slug(judge)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "grades.json").write_text(json.dumps({"grades": [
                {"rubric_item": p["question_id"], "awarded_points": p["max_points"] / 2, "explanation": "half"}
                for p in PROBLEM["parts"]]}), encoding="utf-8")
        return {"percentage": 50.0, "percentage_mc_exact": 50.0,
                "per_judge": {j: {"percentage": 50.0} for j in judges}}

    def run_harness(self, source, backend):
        self.harness.write_text(source, encoding="utf-8")
        return runner.run(self.harness, MODEL, [self.exam], self.root / "out", backend=backend, root=self.root,
                          grade_fn=self.fake_grade, use_index=False, sleep=lambda s: None)


class RunnerTests(FakeExam):
    def test_baseline_seed_end_to_end_and_resume(self):
        source = (Path(runner.__file__).with_name("seeds") / "baseline.py").read_text(encoding="utf-8")
        backend = stub(["not json", GOOD])
        summary = self.run_harness(source, backend)
        self.assertEqual(summary["score_percent"], 50.0)
        self.assertEqual(summary["calls_per_problem"], 2)
        problem = self.root / "out" / runner.model_slug(MODEL) / self.exam / "problems" / "1"
        feedback = json.loads((problem / "feedback.json").read_text(encoding="utf-8"))
        self.assertEqual(feedback["parts"][0]["judges"]["GLM-5.3"]["explanation"], "half")
        self.assertEqual(len(list((problem / "calls").glob("*.json"))), 2)
        self.run_harness(source, backend)  # resume: the finished problem is reused, no new call
        self.assertEqual(len(backend.calls), 2)
        with self.assertRaises(ValueError):  # another harness in the same folder
            self.run_harness(source + "\n# changed\n", backend)

    def test_failures_score_zero_and_infra_failures_rerun(self):
        summary = self.run_harness("def solve(problem, model, tools):\n    return {'answers': []}\n", stub([]))
        self.assertEqual(summary["score_percent"], 0.0)
        self.assertEqual(summary["failures_by_type"], {"InvalidAnswers": 1})
        self.assertEqual(self.graded, [])
        source = "def solve(problem, model, tools):\n    return tools.parse_json(model.chat('x'))\n"
        self.harness.write_text(source, encoding="utf-8")
        out = self.root / "out2"
        down = stub([Status(503)] * 9)
        summary = runner.run(self.harness, MODEL, [self.exam], out, backend=down, root=self.root,
                             grade_fn=self.fake_grade, use_index=False, sleep=lambda s: None)
        self.assertEqual(summary["failed_problems"], 1)
        summary = runner.run(self.harness, MODEL, [self.exam], out, backend=stub([]), root=self.root,
                             grade_fn=self.fake_grade, use_index=False, sleep=lambda s: None)
        self.assertEqual((summary["failed_problems"], summary["score_percent"]), (0, 50.0))


class LoopTests(FakeExam):
    """Seeds and one proposer iteration on the fake exam, with a scripted proposer instead of Kimi."""

    def workspace(self):
        from meta_harness import loop
        return loop.Workspace(self.root / "ws", [self.exam], root=self.root, backend=stub([]),
                              grade_fn=self.fake_grade, use_index=False)

    def test_init_and_iteration(self):
        from meta_harness import loop
        ws = self.workspace()
        loop.init(ws, exam_workers=1, workers=1)
        rows = json.loads((ws.path / "index.json").read_text(encoding="utf-8"))
        self.assertEqual([r["id"][4:] for r in rows], list(loop.SEEDS))
        self.assertTrue(all(r["objective"] == 50.0 for r in rows))
        loop.init(ws, exam_workers=1, workers=1)  # a rerun adds no seed twice
        self.assertEqual(len(ws.candidate_ids()), len(loop.SEEDS))
        code = (Path(runner.__file__).with_name("seeds") / "baseline.py").read_text(encoding="utf-8")
        script = [
            [("read_file", {"path": "index.json"}), ("read_file", {"path": "../../secret.txt"})],
            [("write_candidate", {"name": "Try One!", "code": code + "\n# variant\n", "rationale": "from 000"})],
            [("write_candidate", {"name": "bad", "code": "import os\ndef solve(p, m, t): pass", "rationale": "x"})],
            [("smoke_test", {"candidate": "005_try_one"}), ("append_notes", {"text": "baseline variant"})],
            [("finish", {"summary": "done"})]]
        seen = []

        def chat(messages):
            seen.append([m for m in messages if m["role"] == "tool"][-2:])
            calls = script.pop(0)
            return {"role": "assistant", "content": "", "tool_calls": [
                {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                for i, (n, a) in enumerate(calls)]}
        loop.loop(ws, 1, loop.datetime(2100, 1, 1, tzinfo=loop.timezone.utc), chat=chat, exam_workers=1, workers=1)
        tool_results = [m["content"] for m in json.loads((ws.path / "proposer/iter_01/messages.json").read_text(
            encoding="utf-8")) if m["role"] == "tool"]
        self.assertIn("outside the workspace", tool_results[1])
        self.assertIn("REJECTED", tool_results[3])
        self.assertTrue(json.loads(tool_results[4])["valid"])
        rows = json.loads((ws.path / "index.json").read_text(encoding="utf-8"))
        self.assertEqual(rows[-1]["id"], "005_try_one")
        self.assertEqual(rows[-1]["objective"], 50.0)
        problems = json.loads((ws.path / "problems.json").read_text(encoding="utf-8"))
        self.assertEqual(problems[runner.model_slug(MODEL)][f"{self.exam}#1"]["max_points"], 3)
        self.assertIn("baseline variant", (ws.path / "notes.md").read_text(encoding="utf-8"))
        loop.loop(ws, 1, loop.datetime(2100, 1, 1, tzinfo=loop.timezone.utc), chat=chat)  # iteration 1 done: no-op

    def test_settle_waits_out_a_judge_outage(self):
        from meta_harness import loop
        outage = [RuntimeError("judge down")] * 3  # first evaluation + 2 retries fail (one exam per run)

        def flaky_grade(*args):
            if outage:
                raise outage.pop()
            return self.fake_grade(*args)
        ws = loop.Workspace(self.root / "ws", [self.exam], root=self.root, backend=stub([]),
                            grade_fn=flaky_grade, use_index=False)
        code = (Path(runner.__file__).with_name("seeds") / "baseline.py").read_text(encoding="utf-8")
        folder = ws.new_candidate("one", code, "x", "test")
        slept = []
        loop.settle(ws, loop.datetime(2100, 1, 1, tzinfo=loop.timezone.utc), sleep=slept.append,
                    exam_workers=1, workers=1)
        self.assertEqual(json.loads((folder / "candidate.json").read_text(encoding="utf-8"))["status"], "evaluated")
        self.assertTrue(slept and all(s == loop.SETTLE_WAIT for s in slept))

    def test_settle_waits_at_most_settle_max_per_candidate_over_the_run(self):
        from meta_harness import loop

        def broken_grade(*args):
            raise ValueError("invalid grades")
        ws = loop.Workspace(self.root / "ws", [self.exam], root=self.root, backend=stub([]),
                            grade_fn=broken_grade, use_index=False)
        code = (Path(runner.__file__).with_name("seeds") / "baseline.py").read_text(encoding="utf-8")
        folder = ws.new_candidate("one", code, "x", "test")
        slept = []
        far = loop.datetime(2100, 1, 1, tzinfo=loop.timezone.utc)
        loop.settle(ws, far, sleep=slept.append, exam_workers=1, workers=1)
        self.assertEqual(sum(slept), loop.SETTLE_MAX)
        loop.settle(ws, far, sleep=slept.append, exam_workers=1, workers=1)  # next iteration: retried, no waiting
        self.assertEqual(sum(slept), loop.SETTLE_MAX)
        self.assertEqual(json.loads((folder / "candidate.json").read_text(encoding="utf-8"))["status"], "incomplete")


if __name__ == "__main__":
    unittest.main()
