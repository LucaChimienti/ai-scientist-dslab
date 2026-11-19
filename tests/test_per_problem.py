"""Per-problem answering: page map from the dataset build, one request per problem, merge, failures."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from baseline_multimodal_harness import per_problem
from baseline_multimodal_harness.prepare_from_dataset import problem_pages

MODEL = "RCP-AIaaS/zai-org/GLM-5.3-Flash"

EXAM = {"exam_id": "PhysikI/abc", "problems": [
    {"problem_id": "1", "title": "Pendel", "context": "Ein Pendel der Laenge l.", "figure_pages": [], "parts": [
        {"part_id": "1a", "type": "multiple_choice", "points": 1, "figure_pages": [], "question": "Welche Periode?",
         "options": {"A": "2 pi sqrt(l/g)", "B": "pi sqrt(l/g)"}, "reference_solution": "SECRET-SOLUTION"},
        {"part_id": "1b", "type": "free_response", "points": 2.5, "figure_pages": [6], "question": "Skizze deuten.",
         "options": None, "reference_solution": "SECRET-SOLUTION"}]},
    {"problem_id": "2", "title": "Feder", "context": "", "figure_pages": [], "parts": [
        {"part_id": "2a", "type": "free_response", "points": 3, "figure_pages": [], "question": "Federkonstante?",
         "options": None, "reference_solution": "SECRET-SOLUTION"}]}]}
TRANSCRIPT = ("<!-- page 1 -->\nDeckblatt\n[FIGURE: ETH logo]\n<!-- page 2 -->\n**Aufgabe 1: Pendel (3.5 Punkte)**\ntext\n"
              "[FIGURE: Pendulum of length $l$ at angle [phi] to the vertical]\n"
              "<!-- page 3 -->\nmore\n<!-- page 4 -->\nend of 1\n**Aufgabe 2: Feder (3 Punkte)**\ntext\n"
              "<!-- page 5 -->\nmore\n<!-- page 6 -->\nfigure\n[FIGURE: Spring with mass m.]\n[FIGURE: Spring with mass m.]\n")
TOC = {"problems": [{"problem_id": "1", "heading": "**Aufgabe 1: Pendel (3.5 Punkte)**", "points": 3.5},
                    {"problem_id": "2", "heading": "**Aufgabe 2: Feder (3 Punkte)**", "points": 3}]}
REFERENCES = [{"question_id": "1a", "type": "multiple_choice"}, {"question_id": "1b", "type": "free_response"},
              {"question_id": "2a", "type": "free_response"}]


class RateLimitError(Exception):
    status_code = 429


class BadRequestError(Exception):
    status_code = 400


class PerProblemTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.work, self.folder = root / "work", root / "items/PhysikI/abc"
        self.work.mkdir()
        (self.work / "exam.md").write_text(TRANSCRIPT, encoding="utf-8")
        (self.work / "toc_exam.json").write_text(json.dumps(TOC), encoding="utf-8")
        (self.folder / "pages").mkdir(parents=True)
        for n in range(1, 7):
            (self.folder / f"pages/exam_p{n:02d}.png").write_bytes(b"png")

    def tearDown(self):
        self.tmp.cleanup()

    def write_map(self):
        per_problem.map_path(self.folder).write_text(json.dumps(problem_pages(EXAM, self.work, 6)), encoding="utf-8")

    def test_page_map_spans_heading_to_next_problem_plus_cover_and_figures(self):
        data = problem_pages(EXAM, self.work, 6)
        self.assertEqual([p["pages"] for p in data["problems"]], [[1, 2, 3, 4, 6], [1, 4, 5, 6]])
        self.assertEqual([p["pages_source"] for p in data["problems"]], ["heading", "heading"])
        self.assertEqual(data["problems"][0]["parts"][1], {"question_id": "1b", "type": "free_response", "max_points": 2.5,
                                                            "question": "Skizze deuten.", "options": {}})
        self.assertEqual(data["problems"][0]["parts"][0]["options"], {"a": "2 pi sqrt(l/g)", "b": "pi sqrt(l/g)"})
        self.assertEqual(data["problems"][0]["figure_pages"], [6])
        self.assertNotIn("SECRET-SOLUTION", json.dumps(data))  # question side only
        self.assertEqual(data["map_version"], "m5")
        # descriptions from each problem's own transcript span, not the cover's; page 6, which 1b names,
        # lies in problem 2's span, so its figure stays with problem 2 (m5); duplicates once
        self.assertEqual([p["figure_descriptions"] for p in data["problems"]],
                         [["[FIGURE: Pendulum of length $l$ at angle [phi] to the vertical]"],
                          ["[FIGURE: Spring with mass m.]"]])
        missing = problem_pages(EXAM, self.work / "absent", 6)  # no transcript: every page
        self.assertEqual(missing["problems"][0]["pages"], [1, 2, 3, 4, 5, 6])
        with self.assertRaises(ValueError):
            problem_pages(EXAM, self.work, 7)  # transcript and rendering disagree

    def test_front_matter_before_the_first_problem_is_shown_with_every_problem(self):
        # Problem 1 starts on page 3: page 2 (instructions or a formula sheet) used to reach no request.
        late = TRANSCRIPT.replace("<!-- page 2 -->\n**Aufgabe 1", "<!-- page 2 -->\nFormeln\n<!-- page 3 -->\n**Aufgabe 1", 1)
        late = late.replace("<!-- page 3 -->\nmore\n", "", 1)
        (self.work / "exam.md").write_text(late, encoding="utf-8")
        self.write_map()
        data = json.loads(per_problem.map_path(self.folder).read_text(encoding="utf-8"))
        self.assertEqual([p["pages"] for p in data["problems"]], [[1, 3, 4, 6], [1, 4, 5, 6]])
        self.assertEqual(per_problem.front_pages(data), [1, 2])
        seen = {}
        def fake(folder, pages, out, *, model, settings, validator, prompt, page_labels, require_pages):
            ids = [line.split('"')[1] for line in prompt.splitlines() if line.startswith('- "') and line.endswith('points')]
            seen[ids[0][0]] = [p.name for p in pages]
            value = {"answers": [{"question_id": i, "type": "multiple_choice" if i == "1a" else "free_response",
                                  "answer": "b" if i == "1a" else "x"} for i in ids]}
            out.mkdir(parents=True)
            (out / "answers.json").write_text(json.dumps(value), encoding="utf-8")
            (out / "provenance.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
            return out / "answers.json"
        with patch.object(per_problem, "run_pngs", side_effect=fake), contextlib.redirect_stdout(io.StringIO()):
            per_problem.answer_exam(self.folder, REFERENCES, Path(self.tmp.name) / "run", model=MODEL,
                                    settings=per_problem.Settings())
        self.assertEqual(seen["1"], ["exam_p01.png", "exam_p02.png", "exam_p03.png", "exam_p04.png", "exam_p06.png"])
        self.assertEqual(seen["2"], ["exam_p01.png", "exam_p02.png", "exam_p04.png", "exam_p05.png", "exam_p06.png"])
        self.assertEqual(per_problem.front_pages({"problems": [{"pages": [1]}]}), [1])  # one-page exam
        seen.clear()  # an appendix page listed in APPENDIX_PAGES (page 5, before only problem 2's) goes to every problem
        with patch.dict(per_problem.APPENDIX_PAGES, {"PhysikI/abc": [5]}), \
                patch.object(per_problem, "run_pngs", side_effect=fake), contextlib.redirect_stdout(io.StringIO()):
            per_problem.answer_exam(self.folder, REFERENCES, Path(self.tmp.name) / "run2", model=MODEL,
                                    settings=per_problem.Settings())
        self.assertEqual(seen["1"], ["exam_p01.png", "exam_p02.png", "exam_p03.png", "exam_p04.png",
                                     "exam_p05.png", "exam_p06.png"])
        self.assertEqual(seen["2"], ["exam_p01.png", "exam_p02.png", "exam_p04.png", "exam_p05.png", "exam_p06.png"])
        seen.clear()  # solution pages in the exam PDF (pages 5-6 here) never reach the model
        with patch.dict(per_problem.EXCLUDED_PAGES, {"PhysikI/abc": frozenset({5, 6})}), \
                patch.object(per_problem, "run_pngs", side_effect=fake), contextlib.redirect_stdout(io.StringIO()):
            per_problem.answer_exam(self.folder, REFERENCES, Path(self.tmp.name) / "run3", model=MODEL,
                                    settings=per_problem.Settings())
            whole = per_problem.model_pages("PhysikI/abc", per_problem.exam_pages(self.folder))
        self.assertEqual(seen["1"], ["exam_p01.png", "exam_p02.png", "exam_p03.png", "exam_p04.png"])
        self.assertEqual(seen["2"], ["exam_p01.png", "exam_p02.png", "exam_p04.png"])
        self.assertEqual([p.name for p in whole], [f"exam_p0{n}.png" for n in range(1, 5)])

    def test_one_request_per_problem_merged_with_dataset_ids(self):
        self.write_map()
        calls = []
        def fake(folder, pages, out, *, model, settings, validator, prompt, page_labels, require_pages):
            calls.append((sorted(p.name for p in pages), prompt, page_labels))
            ids = [line.split('"')[1] for line in prompt.splitlines() if line.startswith('- "') and line.endswith('points')]
            types = {"1a": "multiple_choice"}
            value = {"answers": [{"question_id": i, "type": types.get(i, "free_response"), "answer": "b" if i == "1a" else "x"}
                                 for i in ids]}
            validator(value, exam_id="PhysikI/abc")
            out.mkdir(parents=True)
            (out / "answers.json").write_text(json.dumps(value), encoding="utf-8")
            (out / "provenance.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
            return out / "answers.json"
        run = Path(self.tmp.name) / "run"
        with patch.object(per_problem, "run_pngs", side_effect=fake), contextlib.redirect_stdout(io.StringIO()):
            result = per_problem.answer_exam(self.folder, REFERENCES, run, model=MODEL, settings=per_problem.Settings(), workers=2)
            self.assertEqual(len(calls), 2)
            self.assertEqual([a["question_id"] for a in json.loads(result.read_text())["answers"]], ["1a", "1b", "2a"])
            first = next(c for c in calls if "Problem 1 (Pendel)" in c[1])
            self.assertEqual(first[0], ["exam_p01.png", "exam_p02.png", "exam_p03.png", "exam_p04.png", "exam_p06.png"])
            self.assertEqual(first[2][0], "Exam page 1/6")
            self.assertIn('- "1b": free_response, 2.5 points', first[1])
            self.assertNotIn('"2a"', first[1])
            per_problem.answer_exam(self.folder, REFERENCES, run, model=MODEL, settings=per_problem.Settings())
            self.assertEqual(len(calls), 2)  # completed problems reused on resume

    def test_failed_problem_is_left_unanswered_and_rate_limits_wait(self):
        self.write_map()
        seen = {"1": 0, "2": 0}
        def fake(folder, pages, out, *, model, settings, validator, prompt, page_labels, require_pages):
            key = "1" if "Problem 1 " in prompt else "2"
            seen[key] += 1
            if key == "2":
                raise BadRequestError()  # e.g. too many images: not retried
            if seen[key] == 1:
                raise RateLimitError()
            if seen[key] == 2:
                with self.assertRaises(ValueError):  # wrong IDs are rejected and retried with the fixed note
                    validator({"answers": [{"question_id": "1.1a", "type": "multiple_choice", "answer": "b"}]})
                raise ValueError("Answers must cover exactly the listed question IDs")
            self.assertIn("Your previous reply could not be used", prompt)
            value = {"answers": [{"question_id": "1a", "type": "multiple_choice", "answer": "b"},
                                 {"question_id": "1b", "type": "free_response", "answer": "x"}]}
            out.mkdir(parents=True)
            (out / "answers.json").write_text(json.dumps(value), encoding="utf-8")
            return out / "answers.json"
        run = Path(self.tmp.name) / "run"
        with patch.object(per_problem, "run_pngs", side_effect=fake), patch.object(per_problem.time, "sleep") as sleep, \
                patch.object(per_problem.random, "uniform", return_value=1.0), \
                contextlib.redirect_stdout(io.StringIO()):
            result = per_problem.answer_exam(self.folder, REFERENCES, run, model=MODEL, settings=per_problem.Settings())
        sleep.assert_called_once_with(per_problem.TRANSIENT_WAITS[0])
        self.assertEqual(seen, {"1": 3, "2": 1})
        self.assertEqual([a["question_id"] for a in json.loads(result.read_text())["answers"]], ["1a", "1b"])
        provenance = json.loads((run / "provenance.json").read_text())
        self.assertEqual((provenance["status"], provenance["failed_problems"], provenance["unanswered_question_ids"]),
                         ("completed", ["2"], ["2a"]))

    def test_text_mode_sends_the_transcription_with_figure_descriptions_and_no_pages(self):
        self.write_map()
        page_map = json.loads(per_problem.map_path(self.folder).read_text())
        problem = page_map["problems"][0]
        seen = {}
        def fake(folder, pages, out, *, model, settings, validator, prompt, page_labels, require_pages):
            seen[mode] = ([p.name for p in pages], prompt, require_pages)
            raise ValueError("stop")  # one call is enough to inspect the request
        for mode in ("text",):
            with patch.object(per_problem, "run_pngs", side_effect=fake), contextlib.redirect_stdout(io.StringIO()):
                per_problem.answer_problem(self.folder, problem, Path(self.tmp.name) / mode, model=MODEL,
                                           settings=per_problem.Settings(), mode=mode)
        self.assertEqual(seen["text"][0], [])
        self.assertFalse(seen["text"][2])
        prompt = seen["text"][1]
        for text in ("Problem 1: Pendel (3.5 points)", "Ein Pendel der Laenge l.", "Part [1a] (1 points):",
                     "(a) 2 pi sqrt(l/g)", "Skizze deuten.", '- "1b": free_response, 2.5 points', "Figures are not shown",
                     "Figures of this problem (described in words):\n[FIGURE: Pendulum of length $l$ at angle [phi] to the vertical]"):
            self.assertIn(text, prompt)
        self.assertNotIn("Federkonstante", prompt)  # other problems' text stays out
        self.assertNotIn("[FIGURE: Spring with mass m.]", prompt)  # problem 2's figure, although 1b names page 6 (m5)
        self.assertNotIn("{", prompt.split("Return one JSON")[0].replace("{problem", ""))  # placeholders filled

    def test_figure_description_already_in_the_text_is_not_repeated(self):
        exam = json.loads(json.dumps(EXAM))
        exam["problems"][0]["context"] = "Ein Pendel.  [FIGURE: Pendulum of length $l$ at angle [phi] to the   vertical]"
        exam["problems"][0]["parts"][1]["figure_pages"] = []
        self.assertEqual(problem_pages(exam, self.work, 6)["problems"][0]["figure_descriptions"], [])

    def test_figure_pages_add_only_lines_outside_other_problems_spans(self):
        exam = json.loads(json.dumps(EXAM))
        exam["problems"][0]["figure_pages"] = [2]  # both problems name pages 2 and 6 (m4 gave each both figures)
        exam["problems"][1]["figure_pages"] = [2, 6]
        problems = problem_pages(exam, self.work, 6)["problems"]
        self.assertEqual(problems[0]["figure_descriptions"],
                         ["[FIGURE: Pendulum of length $l$ at angle [phi] to the vertical]"])
        self.assertEqual(problems[1]["figure_descriptions"], ["[FIGURE: Spring with mass m.]"])
        exam["problems"][1]["figure_pages"] = [1]  # a line before the first heading belongs to no problem
        self.assertEqual(problem_pages(exam, self.work, 6)["problems"][1]["figure_descriptions"],
                         ["[FIGURE: Spring with mass m.]", "[FIGURE: ETH logo]"])

    def test_text_mode_rejects_a_page_map_without_figure_descriptions(self):
        self.write_map()
        data = json.loads(per_problem.map_path(self.folder).read_text())
        for problem in data["problems"]:
            del problem["figure_descriptions"]
        per_problem.map_path(self.folder).write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            per_problem.load_map(self.folder, REFERENCES, "text")
        per_problem.load_map(self.folder, REFERENCES, "pages")  # page images do not need them

    def test_text_figures_mode_is_gone(self):
        self.assertEqual(per_problem.INPUT_MODES, ("pages", "text"))

    def test_time_limit_retries_once_at_low_effort_then_scores_zero(self):
        self.write_map()
        calls = {"1": [], "2": []}
        def fake(folder, pages, out, *, model, settings, validator, prompt, page_labels, require_pages):
            key = "1" if "Problem 1 " in prompt else "2"
            calls[key].append(settings.record(model)["effective_reasoning"])
            out.mkdir(parents=True)
            (out / "provenance.json").write_text(json.dumps({"status": "running", "elapsed_seconds": 12.5}))
            if len(calls[key]) == 1 or key == "2":
                raise TimeoutError("Overall streaming time budget exceeded")
            value = {"answers": [{"question_id": "1a", "type": "multiple_choice", "answer": "b"},
                                 {"question_id": "1b", "type": "free_response", "answer": "x"}]}
            (out / "answers.json").write_text(json.dumps(value))
            (out / "provenance.json").write_text(json.dumps({"status": "completed", "elapsed_seconds": 40.0}))
            return out / "answers.json"
        run = Path(self.tmp.name) / "run"
        with patch.object(per_problem, "run_pngs", side_effect=fake), contextlib.redirect_stdout(io.StringIO()):
            per_problem.answer_exam(self.folder, REFERENCES, run, model=MODEL, settings=per_problem.Settings())
        self.assertEqual(calls, {"1": ["high", "low"], "2": ["high", "low"]})  # one fallback each, no more
        provenance = json.loads((run / "provenance.json").read_text())
        first, second = provenance["problems"]
        self.assertEqual((first["status"], first["effort"], first["fallback"]["from_effort"], first["answer_seconds"]),
                         ("completed", "low", "high", 40.0))
        self.assertEqual((second["status"], second["error_type"]), ("failed", "TimeoutError"))
        self.assertEqual(provenance["fallback_question_ids"], ["1a", "1b"])  # answered at fallback effort
        self.assertEqual(provenance["fallback_problems"], ["1", "2"])
        timing = provenance["timing"]
        self.assertEqual((timing["answered"], timing["unanswered"], timing["fallback"], timing["fallback_answered"],
                          timing["answer_seconds_median"]), (1, 1, 2, 1, 40.0))
        with patch.object(per_problem, "run_pngs", side_effect=fake), contextlib.redirect_stdout(io.StringIO()):
            per_problem.answer_exam(self.folder, REFERENCES, run, model=MODEL, settings=per_problem.Settings())
        again = json.loads((run / "provenance.json").read_text())["problems"][0]
        self.assertEqual((again["reused"], again["effort"], again["answer_seconds"]), (True, "low", 40.0))  # record kept

    def test_quick_connection_failures_wait_instead_of_using_attempts(self):
        self.write_map()
        problem = json.loads(per_problem.map_path(self.folder).read_text())["problems"][1]
        class APIConnectionError(Exception):
            pass
        calls = []
        def fake(folder, pages, out, *, model, settings, validator, prompt, page_labels, require_pages):
            calls.append(prompt)
            if len(calls) <= 4:  # an outage: four instant failures
                raise APIConnectionError()
            value = {"answers": [{"question_id": "2a", "type": "free_response", "answer": "x"}]}
            out.mkdir(parents=True)
            (out / "answers.json").write_text(json.dumps(value))
            return out / "answers.json"
        with patch.object(per_problem, "run_pngs", side_effect=fake), patch.object(per_problem.time, "sleep") as sleep, \
                contextlib.redirect_stdout(io.StringIO()):
            result = per_problem.answer_problem(self.folder, problem, Path(self.tmp.name) / "o", model=MODEL,
                                                settings=per_problem.Settings())
        self.assertEqual((result["status"], result["fallback"], sleep.call_count), ("completed", None, 4))
        self.assertNotIn("previous reply", calls[-1])  # no attempt was used up

    def test_without_effort_control_a_time_limit_uses_the_normal_attempts(self):
        self.write_map()
        problem = json.loads(per_problem.map_path(self.folder).read_text())["problems"][1]
        calls = []
        def fake(folder, pages, out, *, model, settings, validator, prompt, page_labels, require_pages):
            calls.append(settings.reasoning_effort)
            raise TimeoutError("Overall streaming time budget exceeded")
        with patch.object(per_problem, "run_pngs", side_effect=fake), contextlib.redirect_stdout(io.StringIO()):
            result = per_problem.answer_problem(self.folder, problem, Path(self.tmp.name) / "m",
                                                model="RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506",
                                                settings=per_problem.Settings())
        self.assertEqual((result["status"], result["fallback"], len(calls)), ("failed", None, per_problem.MAX_ATTEMPTS))
        self.assertEqual(set(calls), {"default"})

    def test_extra_entry_fields_are_dropped_not_rejected(self):
        self.write_map()
        problem = json.loads(per_problem.map_path(self.folder).read_text())["problems"][1]
        value = {"answers": [{"question_id": "2a", "type": "free_response", "answer": "k = 3 N/m", "points": 3}]}
        per_problem.problem_validator(problem)(value)
        self.assertEqual(value, {"answers": [{"question_id": "2a", "type": "free_response", "answer": "k = 3 N/m"}]})
        keyed = {"2a": {"question_id": "2a", "type": "free_response", "answer": "k = 3 N/m"}}
        per_problem.problem_validator(problem)(keyed)  # entries keyed by ID become the array
        self.assertEqual(keyed, value)
        with self.assertRaises(Exception):
            per_problem.problem_validator(problem)({"2a": "k = 3 N/m"})  # not a complete entry: rejected

    def test_map_must_match_reference_ids(self):
        self.write_map()
        with self.assertRaises(ValueError):
            per_problem.load_map(self.folder, REFERENCES[:2])


if __name__ == "__main__":
    unittest.main()
