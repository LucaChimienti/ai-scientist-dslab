"""Manual post-stage harnesses: tools checks, the verify/decide pipeline with canned replies, the wrapper's
merging, budget, lint exception, isolation and grade cache. No network."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from baseline_multimodal_harness.output_paths import model_slug
from meta_harness import api, lint, runner
from manual_harness import run, tools

TARGET = "CSCS-Inference/swiss-ai/Apertus-v1.5-70B"
PROBLEM = {"problem_id": "2", "title": "Fall", "pages": [1, 2], "figure_pages": [], "context": "",
           "figure_descriptions": [], "parts": [
               {"question_id": "2a", "type": "multiple_choice", "max_points": 1, "question": "?", "options": {}},
               {"question_id": "2b", "type": "free_response", "max_points": 2, "question": "?", "options": None},
               {"question_id": "2c", "type": "free_response", "max_points": 3, "question": "?", "options": None}]}
PRIOR = [{"question_id": "2a", "type": "multiple_choice", "answer": "a"},
         {"question_id": "2b", "type": "free_response", "answer": "v = 2 g h"},
         {"question_id": "2c", "type": "free_response", "answer": "t = sqrt(2 h / g)"}]
SHEETS = {"sheets": [
    {"question_id": "2a", "final": "a"},
    {"question_id": "2b", "final": "v = 2 g h", "expr": "2*g*h", "symbols": {"g": "m/s**2", "h": "m"},
     "expected_unit": "m/s"},
    {"question_id": "2c", "final": "t = sqrt(2h/g)", "expr": "sqrt(2*h/g)", "symbols": {"g": "m/s**2", "h": "m"},
     "expected_unit": "s"}]}


def load(cid: str):
    return run.load_candidate(cid)


def context(tmp: Path, prior_calls: int = 0) -> api.Context:
    pages = {}
    for n in (1, 2):
        pages[n] = tmp / f"exam_p{n:02d}.png"
        pages[n].write_bytes(b"\x89PNG fake " + bytes([n]))
    calls = [{"index": i + 1, "role": "target", "status": "completed", "prior": True} for i in range(prior_calls)]
    return api.Context(exam_id="PhysikI/abc", problem=PROBLEM, pages=pages, page_count=2, target=TARGET,
                       out=tmp / "problems" / "2", _calls=calls)


def scripted(replies: dict[str, str], seen: list[str]):
    """Fake api._stream: the reply is chosen by the call label (folder NNN_<label>)."""
    def fake(request, folder, model, settings):
        label = folder.name.split("_", 1)[1]
        seen.append(label)
        text = next((v for k, v in replies.items() if label.startswith(k)), "")
        if isinstance(text, Exception):
            raise text
        (folder / "response.txt").write_text(text, encoding="utf-8")
        return api.Reply(text=text, reasoning="", finish_reason="stop", model=model, seconds=0.1,
                         usage={"prompt_tokens": 10, "completion_tokens": 5}, folder=folder)
    return fake


class ToolsTest(unittest.TestCase):
    def status(self, sheet):
        return {k: v["status"] for k, v in tools.check_sheet(sheet).items()}

    def test_correct_formula_passes_every_check(self):
        s = self.status({"expr": "sqrt(2*g*h)", "symbols": {"g": "m/s**2", "h": "m"}, "expected_unit": "m/s",
                         "values": {"g": 9.81, "h": 2}, "claimed": 6.26})
        self.assertEqual(s, {"parse": "pass", "dimensions": "pass", "numeric": "pass", "finite": "pass"})

    def test_wrong_units_wrong_value_and_inconsistent_sum_fail(self):
        self.assertEqual(self.status({"expr": "2*g*h", "symbols": {"g": "m/s^2", "h": "m"},
                                      "expected_unit": "m/s"})["dimensions"], "fail")
        self.assertEqual(self.status({"expr": "g*h + h", "symbols": {"g": "m/s**2", "h": "m"},
                                      "expected_unit": "m"})["dimensions"], "fail")
        self.assertEqual(self.status({"expr": "sin(h)", "symbols": {"h": "m"}, "expected_unit": "1"})["dimensions"],
                         "fail")
        self.assertEqual(self.status({"expr": "sqrt(2*g*h)", "symbols": {"g": "m/s**2", "h": "m"},
                                      "expected_unit": "m/s", "values": {"g": 9.81, "h": 2},
                                      "claimed": 62.6})["numeric"], "fail")
        self.assertEqual(self.status({"expr": "sqrt(1-v**2)", "symbols": {"v": "1"}, "expected_unit": "1",
                                      "values": {"v": 2}})["finite"], "fail")

    def test_unit_prefixes_and_derived_units_convert(self):
        self.assertEqual(self.status({"expr": "v*t", "symbols": {"v": "km/h", "t": "min"}, "expected_unit": "m",
                                      "values": {"v": 36, "t": 1}, "claimed": 600})["numeric"], "pass")
        self.assertEqual(self.status({"expr": "m*c**2", "symbols": {"m": "kg", "c": "m/s"}, "expected_unit": "eV",
                                      "values": {"m": 9.109e-31, "c": 2.998e8}, "claimed": 511000})["numeric"], "pass")
        self.assertEqual(self.status({"expr": "lambda*f", "symbols": {"lambda": "m", "f": "Hz"},
                                      "expected_unit": "m/s"})["dimensions"], "pass")

    def test_unsupported_or_hostile_input_is_na_never_fail(self):
        for sheet in [None, {}, {"expr": ""}, {"expr": "().__class__"}, {"expr": "x.real", "symbols": {"x": "m"}},
                      {"expr": "y*2", "symbols": {"x": "m"}}, {"expr": "9**9**9", "expected_unit": "1"},
                      {"expr": "(10**10)**(10**10)"}, {"expr": "x", "symbols": {"x": "furlong"}, "expected_unit": "m"},
                      {"expr": "x", "symbols": {"x": "m"}, "expected_unit": "m", "values": {"x": "abc"}, "claimed": 1}]:
            self.assertNotIn("fail", self.status(sheet).values(), sheet)

    def test_regressions_and_completeness(self):
        before = {"dimensions": tools.result(tools.PASS), "numeric": tools.result(tools.NA)}
        after = {"dimensions": tools.result(tools.FAIL), "numeric": tools.result(tools.FAIL)}
        self.assertEqual(tools.regressions(before, after), ["dimensions"])
        done = tools.check_complete(PROBLEM["parts"], [{"question_id": "2a", "answer": "A)"}])
        self.assertEqual([v["status"] for v in done.values()], ["fail", "fail", "fail"])


class PipelineTest(unittest.TestCase):
    def run_candidate(self, cid, replies, prior_calls=0):
        module, seen = load(cid), []
        with tempfile.TemporaryDirectory() as tmp, patch.object(api, "_stream", scripted(replies, seen)):
            ctx = context(Path(tmp), prior_calls)
            ctx.out.mkdir(parents=True)
            result = module.revise_problem(ctx, [dict(a) for a in PRIOR])
        return result, seen

    def test_m001_flags_by_tool_and_verdict_and_applies_guarded_revisions(self):
        verify = 'Reasoning ... {"checks": [' \
                 '{"question_id": "2a", "verdict": "wrong", "issue": "option b is stated", "evidence": "reading"},' \
                 '{"question_id": "2b", "verdict": "ok", "issue": "", "evidence": ""},' \
                 '{"question_id": "2c", "verdict": "suspect", "issue": "", "evidence": "reading"}]}'
        decisions = {"decisions": [
            {"question_id": "2a", "decision": "revise", "answer": " B "},
            {"question_id": "2b", "decision": "revise", "answer": "v = sqrt(2 g h)", "expr": "sqrt(2*g*h)",
             "symbols": {"g": "m/s**2", "h": "m"}, "expected_unit": "m/s"}]}
        result, seen = self.run_candidate("m001_verify_decide", {
            "extract": json.dumps(SHEETS), "verify": verify, "decide": "[2a]\nDECISION: REVISE ...",
            "serialize": json.dumps(decisions)})
        self.assertEqual(seen, ["extract_sheets", "verify", "decide", "serialize_decisions"])
        answers = {a["question_id"]: a["answer"] for a in result["answers"]}
        self.assertEqual(answers, {"2a": "b", "2b": "v = sqrt(2 g h)", "2c": "t = sqrt(2 h / g)"})
        parts = result["verify"]["parts"]
        self.assertTrue(parts["2a"]["flagged"])                      # MC: "wrong" with evidence
        self.assertTrue(parts["2b"]["flagged"])                      # tool: units fail
        self.assertFalse(parts["2c"]["flagged"])                     # "suspect" without an issue counts as ok
        self.assertEqual(parts["2b"]["checks"]["dimensions"]["status"], "fail")
        self.assertEqual((parts["2a"]["outcome"], parts["2b"]["outcome"]), ("revise", "revise"))

    def test_guard_reverts_a_revision_that_breaks_a_passing_check(self):
        verify = '{"checks": [{"question_id": "2c", "verdict": "wrong", "issue": "factor 2", "evidence": "recomputation"}]}'
        decisions = {"decisions": [{"question_id": "2c", "decision": "revise", "answer": "t = 2 h g",
                                    "expr": "2*h*g", "symbols": {"g": "m/s**2", "h": "m"}, "expected_unit": "s"},
                                   {"question_id": "2b", "decision": "keep", "answer": ""}]}
        result, _ = self.run_candidate("m001_verify_decide", {
            "extract": json.dumps(SHEETS), "verify": verify, "decide": "...", "serialize": json.dumps(decisions)})
        self.assertEqual(result["answers"], PRIOR)
        self.assertTrue(result["verify"]["parts"]["2c"]["outcome"].startswith("revert"))
        self.assertEqual(result["verify"]["parts"]["2b"]["outcome"], "keep")

    def test_invalid_mc_revision_and_mc_suspect_are_not_applied(self):
        verify = '{"checks": [{"question_id": "2a", "verdict": "suspect", "issue": "maybe c", "evidence": "reading"}]}'
        result, seen = self.run_candidate("m003_verifier_only", {"extract": json.dumps(SHEETS), "verify": verify})
        self.assertEqual(seen, ["extract_sheets", "verify"])        # nothing flagged: no decide call
        self.assertEqual(result["answers"], PRIOR)
        verify = '{"checks": [{"question_id": "2a", "verdict": "wrong", "issue": "c", "evidence": "reading"}]}'
        decisions = {"decisions": [{"question_id": "2a", "decision": "revise", "answer": "option c is right"}]}
        result, _ = self.run_candidate("m003_verifier_only", {
            "extract": json.dumps(SHEETS), "verify": verify, "decide": "...", "serialize": json.dumps(decisions)})
        self.assertEqual(result["answers"], PRIOR)
        self.assertEqual(result["verify"]["parts"]["2a"]["outcome"], "revert: invalid option labels")

    def test_m002_has_no_verifier_and_m003_no_tools(self):
        result, seen = self.run_candidate("m002_tools_only", {"extract": json.dumps(SHEETS), "decide": "...",
                                                              "serialize": '{"decisions": []}'})
        self.assertEqual(seen, ["extract_sheets", "decide", "serialize_decisions"])
        self.assertEqual([q for q, p in result["verify"]["parts"].items() if p["flagged"]], ["2b"])
        result, seen = self.run_candidate("m003_verifier_only", {"extract": json.dumps(SHEETS),
                                                                 "verify": '{"checks": []}'})
        self.assertTrue(all(p["checks"] is None for p in result["verify"]["parts"].values()))

    def test_budget_skip_and_failed_calls_keep_the_saved_answers(self):
        result, seen = self.run_candidate("m001_verify_decide", {}, prior_calls=21)
        self.assertEqual(seen, [])
        self.assertIn("call budget", result["verify"]["skipped"])
        self.assertEqual(result["answers"], PRIOR)
        result, seen = self.run_candidate("m001_verify_decide", {"extract": "not json", "verify": "no json either"})
        self.assertEqual(result["answers"], PRIOR)
        self.assertEqual(len(result["verify"]["errors"]), 2)


class V2Test(PipelineTest):
    """m004_verify_decide_v2: bare lists, natural units, "wrong"-only flags, quoted errors, length floor."""
    def test_bare_list_verdicts_and_suspect_does_not_flag(self):
        verify = '```json\n[{"question_id": "2c", "verdict": "suspect", "issue": "maybe", "evidence": "reading"}]\n```'
        result, seen = self.run_candidate("m004_verify_decide_v2", {"extract": json.dumps(
            {"sheets": [s for s in SHEETS["sheets"] if s["question_id"] != "2b"]}), "verify": verify})
        self.assertEqual(seen, ["extract_sheets", "verify"])
        self.assertEqual(result["verify"]["parts"]["2c"]["verdict"]["verdict"], "suspect")
        self.assertEqual(result["verify"]["errors"], [])
        self.assertEqual(result["answers"], PRIOR)

    def test_natural_units_and_left_hand_side_do_not_fail_the_units_check(self):
        sheets = {"sheets": [{"question_id": "2b", "expr": "v = t/sqrt(t**2 + x0**2)", "units": "natural",
                              "symbols": {"t": "s", "x0": "m"}, "expected_unit": "m/s"}]}
        result, seen = self.run_candidate("m004_verify_decide_v2", {"extract": json.dumps(sheets),
                                                                    "verify": '{"checks": []}'})
        checks = result["verify"]["parts"]["2b"]["checks"]
        self.assertEqual((checks["parse"]["status"], checks["dimensions"]["status"]), ("pass", "n/a"))
        self.assertFalse(result["verify"]["parts"]["2b"]["flagged"])

    def test_revision_needs_a_quoted_error_and_enough_length(self):
        verify = '{"checks": [{"question_id": "2c", "verdict": "wrong", "issue": "factor 2", "evidence": "recomputation"}]}'
        long_fix = "t = sqrt(h / g), since the fall height is h/2 here"

        def decided(**decision):
            return self.run_candidate("m004_verify_decide_v2", {
                "extract": json.dumps(SHEETS), "verify": verify, "decide": "...",
                "serialize": json.dumps({"decisions": [{"question_id": "2c", "decision": "revise", **decision}]})})[0]

        result = decided(answer=long_fix)
        self.assertEqual(result["verify"]["parts"]["2c"]["outcome"], "revert: no quoted error")
        result = decided(answer="t = 1", error_quote="t = sqrt(2 h / g)")
        self.assertEqual(result["verify"]["parts"]["2c"]["outcome"], "revert: revision shorter than half of the original")
        result = decided(answer=long_fix, error_quote="t = sqrt(2 h / g)")
        self.assertEqual(result["verify"]["parts"]["2c"]["outcome"], "revise")
        self.assertEqual(result["answers"][2]["answer"], long_fix)


class WrapperTest(unittest.TestCase):
    def test_lint_exception_is_local_to_the_call(self):
        before = set(lint.ALLOWED_IMPORTS)
        for cid in ("m001_verify_decide", "m002_tools_only", "m003_verifier_only", "m004_verify_decide_v2"):
            self.assertEqual(run.lint_candidate(cid), [], cid)
        self.assertEqual(set(lint.ALLOWED_IMPORTS), before)
        self.assertTrue(lint.check_source("from manual_harness.tools import check_sheet\n"))  # loop still refuses

    def test_out_root_inside_the_loop_folder_is_refused(self):
        argv = ["run.py", "--summary", "--out-root", str(run.LOOP_DATA / "runs")]
        with patch.object(sys, "argv", argv), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                run.main()
        self.assertEqual(caught.exception.code, 2)

    def test_run_problem_merges_and_keeps_saved_answers(self):
        class Module:
            @staticmethod
            def revise_problem(ctx, prior):
                return {"answers": [{"question_id": "2a", "type": "multiple_choice", "answer": "Option B"},  # invalid
                                    {"question_id": "2b", "type": "free_response", "answer": "v = sqrt(2 g h)"}],
                        "verify": {"skipped": None, "parts": {}}}

        class Broken:
            @staticmethod
            def revise_problem(ctx, prior):
                raise RuntimeError("boom")

        prior = {"status": "completed", "answers": PRIOR, "missing_question_ids": []}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "a").mkdir()
            record = run.run_problem(Module, context(Path(tmp) / "a"), prior)
            got = {a["question_id"]: a["answer"] for a in record["answers"]}
            self.assertEqual(got, {"2a": "a", "2b": "v = sqrt(2 g h)", "2c": "t = sqrt(2 h / g)"})
            self.assertEqual(record["changed_question_ids"], ["2b"])
            (Path(tmp) / "b").mkdir()
            record = run.run_problem(Broken, context(Path(tmp) / "b"), prior)
            self.assertEqual(record["answers"], PRIOR)
            self.assertEqual(record["error"]["type"], "RuntimeError")
            (Path(tmp) / "c").mkdir()
            record = run.run_problem(Module, context(Path(tmp) / "c"), {"status": "failed", "answers": []})
            self.assertEqual((record["status"], record["skipped"]), ("failed", "no saved answers in the source run"))

    def test_grade_cache_reuses_only_identical_problem_requests(self):
        source = runner.RUNS / "c027_grounded_serializers" / model_slug(api.MISTRAL)
        exams = sorted(p.parent for p in source.glob("*/*/answers.json"))
        if not exams:
            self.skipTest("no saved c027 run")
        exam = exams[0]
        exam_id = str(exam.relative_to(source))
        snapshot = next(s for s in run.preflight(run.ROOT, [exam_id]))
        solution = Path(snapshot["solution_path"])
        with tempfile.TemporaryDirectory() as tmp:
            answers = Path(tmp) / "answers.json"
            answers.write_bytes((exam / "answers.json").read_bytes())
            counts = run.seed_grades(exam, answers, solution, Path(tmp) / "grades")
            self.assertEqual(counts["to_grade"], 0)
            self.assertGreater(counts["reused"], 0)
            value = json.loads(answers.read_text(encoding="utf-8"))
            value["answers"][0]["answer"] += " (revised)"
            answers.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            counts = run.seed_grades(exam, answers, solution, Path(tmp) / "grades2")
            self.assertGreaterEqual(counts["to_grade"], 1)


if __name__ == "__main__":
    unittest.main()
