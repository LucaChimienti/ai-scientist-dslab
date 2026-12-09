"""Code-execution harness: sandbox limits, helpers, the conversation loop (fake client), off = baseline prompt."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from baseline_multimodal_harness import per_problem
from baseline_multimodal_harness.models import Settings
from code_exec_harness import answer, converse, sandbox

MODEL = "RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506"
PROBLEM = {"problem_id": "1", "title": "Pendel", "pages": [1, 2], "parts": [
    {"question_id": "1a", "type": "free_response", "max_points": 2, "question": "v?"},
    {"question_id": "1b", "type": "multiple_choice", "max_points": 1, "question": "which?", "options": {"a": "x"}}]}
ANSWERS = {"answers": [{"question_id": "1a", "type": "free_response", "answer": "v = 6.26 m/s"},
                       {"question_id": "1b", "type": "multiple_choice", "answer": "a"}]}


class FakeStream:
    def __init__(self, text):
        self.text = text

    def __enter__(self):
        delta = SimpleNamespace(content=self.text, reasoning_content=None)
        yield_ = [SimpleNamespace(model=MODEL, id="r", usage=None,
                                  choices=[SimpleNamespace(delta=delta, finish_reason="stop")]),
                  SimpleNamespace(model=MODEL, id="r", choices=[],
                                  usage=SimpleNamespace(model_dump=lambda: {"prompt_tokens": 10, "completion_tokens": 5}))]
        return iter(yield_)

    def __exit__(self, *exc):
        return False


class FakeClient:
    """Replies in order; records every request's messages."""
    def __init__(self, replies):
        self.replies, self.requests = list(replies), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def with_options(self, **_):
        return self

    def create(self, **request):
        self.requests.append(json.loads(json.dumps(request, default=str)))
        return FakeStream(self.replies.pop(0))

    def close(self):
        pass


def code(text):
    return f"```python\n{text}\n```"


class SandboxTests(unittest.TestCase):
    def run_code(self, text, timeout=10):
        return sandbox.run_code(text, timeout=timeout, backend="audit")

    def test_helpers_and_final_expression(self):
        r = self.run_code("x = sp.symbols('x')\nprint(sp.integrate(x**2, (x, 0, 3)))\n"
                          "round(to_unit(sp.sqrt(2*const.g*2*u.m), u.m/u.s), 2)")
        self.assertEqual(r.exit_code, 0, r.stderr)
        self.assertEqual(r.stdout.split(), ["9", "6.26"])

    def test_dims_and_wrong_units(self):
        r = self.run_code("print(dims(u.N*u.m))\nto_unit(u.N, u.m)")
        self.assertIn("length**2*mass/time**2", r.stdout)
        self.assertIn("dimensions differ", r.stderr)

    def test_repository_files_network_and_processes_are_refused(self):
        secret = Path(sandbox.HERE).parents[1] / "src" / "swissai.py"
        for text in (f"open({str(secret)!r}).read()", f"import os\nos.listdir({str(secret.parent)!r})",
                     "open('/work/x.txt', 'w')", "import socket\nsocket.socket().connect(('127.0.0.1', 9))",
                     "import os\nos.system('true')", "import subprocess\nsubprocess.run(['true'])",
                     "import ctypes", "import multiprocessing"):
            r = self.run_code(text)
            self.assertNotEqual(r.exit_code, 0, text)
            self.assertTrue("not allowed in the sandbox" in r.stderr or "PermissionError" in r.stderr, (text, r.stderr))

    def test_environment_has_no_credentials_and_work_folder_is_writable(self):
        r = self.run_code("import os\nopen('a.txt', 'w').write('ok')\nprint(open('a.txt').read(), sorted(os.environ))")
        self.assertEqual(r.exit_code, 0, r.stderr)
        self.assertIn("ok", r.stdout)
        self.assertNotIn("KEY", r.stdout)

    def test_time_memory_and_output_limits(self):
        r = self.run_code("while True: pass", timeout=2)
        self.assertTrue(r.timed_out)
        self.assertIn("time limit", r.feedback())
        r = self.run_code("a = bytearray(8 * 1024**3)")
        self.assertIn("MemoryError", r.stderr)
        r = self.run_code("print('x' * 100000)")
        self.assertLessEqual(len(r.feedback()), sandbox.MAX_OUTPUT_CHARS + 100)
        self.assertIn("truncated", r.feedback())

    def test_no_output_hint(self):
        self.assertIn("print()", self.run_code("x = 1").feedback())


class ConversationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name) / "items/PhysikI/abc"
        (self.folder / "pages").mkdir(parents=True)
        for n in (1, 2):
            (self.folder / f"pages/exam_p{n:02d}.png").write_bytes(b"png")
        self.pages = sorted((self.folder / "pages").glob("*.png"))

    def tearDown(self):
        self.tmp.cleanup()

    def run_converse(self, replies, rounds, name="a"):
        fake = FakeClient(replies)
        with patch.object(converse, "client", return_value=fake), patch.object(converse, "image_part", lambda b: {"type": "image"}), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            result = converse.converse(self.folder, self.pages, Path(self.tmp.name) / name, model=MODEL,
                                       prompt="P", settings=Settings(), validator=answer.problem_validator(PROBLEM),
                                       answer_schema={}, code_rounds=rounds, backend="audit")
        return fake, result

    def test_code_then_answers(self):
        fake, result = self.run_converse([code("print(2 + 3)"), json.dumps(ANSWERS)], rounds=2)
        self.assertEqual(json.loads(result.read_text())["answers"][0]["answer"], "v = 6.26 m/s")
        second = fake.requests[1]["messages"]
        self.assertEqual([m["role"] for m in second], ["user", "assistant", "user"])
        self.assertTrue(second[2]["content"].startswith("Output (run 1/2):\n5"))
        self.assertNotIn("response_format", fake.requests[0])
        prov = json.loads(result.with_name("provenance.json").read_text())
        self.assertEqual((prov["turns"], prov["code_run_count"], prov["usage"]["prompt_tokens"]), (2, 1, 20))
        self.assertTrue((result.parent / "turns/01/code.py").exists())
        self.assertEqual(json.loads((result.parent / "turns/01/exec.json").read_text())["stdout"].strip(), "5")

    def test_budget_exhausted_gets_one_final_turn(self):
        fake, result = self.run_converse([code("print(1)"), code("print(2)"), json.dumps(ANSWERS)], rounds=1)
        self.assertIn("last code run", fake.requests[1]["messages"][-1]["content"])
        self.assertEqual(fake.requests[2]["messages"][-1]["content"], converse.FINAL_TURN)
        self.assertEqual(json.loads(result.with_name("provenance.json").read_text())["code_run_count"], 1)

    def test_model_that_keeps_asking_for_code_fails_the_attempt(self):
        with self.assertRaises(ValueError):
            self.run_converse([code("1"), code("2"), code("3")], rounds=1)

    def test_off_is_one_turn_with_the_baseline_request(self):
        fake, _ = self.run_converse([json.dumps(ANSWERS)], rounds=0)
        self.assertEqual(len(fake.requests), 1)
        self.assertEqual(fake.requests[0]["response_format"], {"type": "json_object"})

    def test_invalid_final_answer_gets_one_json_repair_turn(self):
        bad = {"answers": [ANSWERS["answers"][0]]}
        fake, result = self.run_converse([code("print(1)"), json.dumps(bad), json.dumps(ANSWERS)], rounds=2)
        self.assertEqual(len(json.loads(result.read_text())["answers"]), 2)
        self.assertNotIn("response_format", fake.requests[1])
        self.assertEqual(fake.requests[2]["response_format"], {"type": "json_object"})
        self.assertIn("could not be used", fake.requests[2]["messages"][-1]["content"])
        prov = json.loads(result.with_name("provenance.json").read_text())
        self.assertEqual(prov["repair_turn"], {"turn": 3, "after": "ValueError"})

    def test_broken_json_is_repaired_and_a_second_failure_ends_the_attempt(self):
        broken = json.dumps(ANSWERS).replace('}, {', '}, S {')
        _, result = self.run_converse([broken, json.dumps(ANSWERS)], rounds=2, name="ok")
        self.assertTrue(result.exists())
        with self.assertRaises(json.JSONDecodeError):
            self.run_converse([broken, broken], rounds=2, name="twice")

    def test_code_off_has_no_repair_turn(self):
        bad = {"answers": [ANSWERS["answers"][0]]}
        with self.assertRaises(ValueError):
            self.run_converse([json.dumps(bad)], rounds=0, name="off")


    def test_raw_line_break_in_an_answer_is_tolerated_in_code_mode_only(self):
        raw = json.dumps(ANSWERS).replace("v = 6.26 m/s", "v = \\\\sqrt{2gh}\nv = 6.26 m/s")
        self.assertIn("\n", raw)
        _, result = self.run_converse([raw], rounds=2)
        self.assertIn("\n", json.loads(result.read_text())["answers"][0]["answer"])
        prov = json.loads(result.with_name("provenance.json").read_text())
        self.assertTrue(prov["json_repair"]["control_characters_allowed"])
        with self.assertRaises(json.JSONDecodeError):
            self.run_converse([raw], rounds=0, name="off")

    def test_tolerant_parse_does_not_accept_broken_json(self):
        with self.assertRaises(json.JSONDecodeError):
            converse.parse_answers('{"answers": [{"question_id": "1a"\n', tolerant=True)
        value, repair = converse.parse_answers('{"a": "\\alpha\nx"}', tolerant=True)
        self.assertEqual(value["a"], "\\alpha\nx")
        self.assertEqual(repair, {"invalid_escape_repairs": 1, "control_characters_allowed": True})


    def test_rate_limit_on_a_later_turn_resends_that_turn(self):
        class Limited(Exception):
            status_code = 429
        fake = FakeClient([code("print(5)"), json.dumps(ANSWERS)])
        create, calls = fake.create, []
        def flaky(**request):
            calls.append(1)
            if len(calls) == 2:
                raise Limited()
            return create(**request)
        fake.chat.completions.create = flaky
        with patch.object(converse, "client", return_value=fake), patch.object(converse, "image_part", lambda b: {"type": "image"}), \
                patch.object(converse.time, "sleep") as sleep, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            result = converse.converse(self.folder, self.pages, Path(self.tmp.name) / "r", model=MODEL, prompt="P",
                                       settings=Settings(), validator=answer.problem_validator(PROBLEM),
                                       answer_schema={}, code_rounds=2, backend="audit")
        self.assertEqual(len([c for c in sleep.call_args_list if c.args and c.args[0] >= 20]), 1)  # one rate-limit wait
        prov = json.loads(result.with_name("provenance.json").read_text())
        self.assertEqual((prov["turns"], prov["turn_retries"][0]["turn"], prov["code_run_count"]), (2, 2, 1))
        self.assertEqual(fake.requests[1]["messages"][-1]["content"][:16], "Output (run 1/2)")

    def test_rate_limit_on_the_first_turn_is_left_to_the_attempt_loop(self):
        class Limited(Exception):
            status_code = 429
        fake = FakeClient([])
        fake.chat.completions.create = lambda **r: (_ for _ in ()).throw(Limited())
        with patch.object(converse, "client", return_value=fake), patch.object(converse, "image_part", lambda b: {"type": "image"}), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(Limited):
                converse.converse(self.folder, self.pages, Path(self.tmp.name) / "f", model=MODEL, prompt="P",
                                  settings=Settings(), validator=answer.problem_validator(PROBLEM),
                                  answer_schema={}, code_rounds=2, backend="audit")


class PromptTests(unittest.TestCase):
    def test_off_prompt_is_the_baseline_prompt(self):
        for mode in ("pages",):
            self.assertEqual(answer.problem_prompt(PROBLEM, mode), per_problem.problem_prompt(PROBLEM, mode))
            self.assertEqual(answer.prompt_template(mode), per_problem.prompt_template(mode))

    def test_on_prompt_appends_the_code_note(self):
        text = answer.problem_prompt(PROBLEM, "pages", code_rounds=3, exec_timeout=15)
        self.assertTrue(text.startswith(per_problem.problem_prompt(PROBLEM, "pages")))
        self.assertIn("at most 3", text)
        self.assertIn("15 s limit", text)

    def test_prompt_lists_every_helper(self):
        for name in ("to_unit", "dims", "num", "nsolve", "const.g", "u.m"):
            self.assertIn(name, answer.CODE_NOTE)


if __name__ == "__main__":
    unittest.main()


class FallbackTests(unittest.TestCase):
    GEMMA, GLM = "CSCS-Inference/google/gemma-4-31B-it", "RCP-AIaaS/zai-org/GLM-5.3-Flash"
    DROP = ValueError("Incomplete response: finish_reason=None; raw output preserved")

    def test_thinking_off_fill_only_without_effort_control(self):
        self.assertEqual(answer.thinking_off_fill(self.GEMMA, Settings(thinking="on")).thinking, "off")
        self.assertIsNone(answer.thinking_off_fill(self.GEMMA, Settings()))
        self.assertIsNone(answer.thinking_off_fill(self.GLM, Settings()))
        self.assertEqual(answer.fallback_settings(self.GLM, Settings()).reasoning_effort, "low")

    def answer_with(self, outcomes):
        """answer_problem for Gemma (thinking on) with converse replaced: each call takes the next outcome."""
        calls, problem = [], {"problem_id": "P", "pages": [1], "question_ids": ["1a"]}
        def fake_converse(folder, pages, attempt, *, settings, **kw):
            calls.append(settings.thinking)
            attempt.mkdir(parents=True)
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            (attempt / "answers.json").write_text(json.dumps({"answers": []}))
            (attempt / "provenance.json").write_text(json.dumps({"status": "completed", "conversation_seconds": 1}))
            return attempt / "answers.json"
        with tempfile.TemporaryDirectory() as tmp, patch.object(answer, "converse", fake_converse), \
                patch.object(answer, "exam_pages", lambda folder: [Path("p1.png")]), \
                patch.object(answer, "problem_validator", lambda p: (lambda a: None)), \
                patch.object(answer, "problem_prompt", lambda *a, **k: "prompt"), contextlib.redirect_stdout(io.StringIO()):
            record = answer.answer_problem(Path(tmp), problem, Path(tmp) / "P", model=self.GEMMA,
                                           settings=Settings(thinking="on"), code_rounds=4)
        return record, calls

    def test_fill_comes_only_after_all_thinking_on_attempts(self):
        record, calls = self.answer_with([self.DROP, self.DROP, None])  # thinking-on answer on attempt 3
        self.assertEqual(calls, ["on", "on", "on"])
        self.assertEqual((record["status"], record["fallback"]), ("completed", None))
        record, calls = self.answer_with([self.DROP] * 3 + [ValueError("bad"), None])
        self.assertEqual(calls, ["on", "on", "on", "off", "off"])
        self.assertEqual((record["status"], record["fallback"]["to"]), ("completed", "thinking off"))
        record, calls = self.answer_with([self.DROP] * 6)
        self.assertEqual((record["status"], len(calls)), ("failed", 6))

    def test_cscs_stream_cutoff_is_a_time_limit(self):
        self.assertTrue(answer.time_limited(self.DROP, 301, Settings(), self.GEMMA))
        self.assertFalse(answer.time_limited(self.DROP, 100, Settings(), self.GEMMA))
        self.assertFalse(answer.time_limited(self.DROP, 301, Settings(), self.GLM))  # 450 s elsewhere
        self.assertTrue(answer.time_limited(self.DROP, 460, Settings(), self.GLM))
