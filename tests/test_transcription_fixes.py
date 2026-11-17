"""Dataset v2 transcription fixes: AMC answer keys from solution boxes, AMC split, loop check, point rescaling."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from item_schema import ExamItems, Problem  # noqa: E402
from build_dataset import exam_language  # noqa: E402
from transcribe_exam import amc_hint, amc_toc, apply_amc_answers, looks_degenerate, rescale_points  # noqa: E402

AMC = {"3": [("The weak interaction couples to leptons", False), ("Gluons carry colour charge", True),
             ("Photons carry electric charge", False), ("Neutrinos are massless in the SM", True)]}


def exam(options, gold="A"):
    return ExamItems.model_validate({
        "exam_id": "X/y", "course": "X", "language": "en", "total_points": 2, "problems": [{
            "problem_id": "Q3", "title": "t", "points": 2, "context": "", "parts": [{
                "part_id": "3a", "type": "multiple_choice", "points": 2,
                "question": "Which statements about the interactions are correct?", "options": options,
                "gold_answer": {"kind": "choice", "value": gold},
                "reference_solution": "See the marked boxes of the official answer sheet.",
                "rubric": [{"step_id": "3a.1", "description": "correct selection", "points": 2, "kind": "result",
                            "source": "given"}]}]}]})


class AmcAnswerKeyTests(unittest.TestCase):
    def test_key_from_filled_boxes_and_ambiguous_box_removed(self):
        e = exam({"A": "The weak interaction couples to leptons", "B": "Gluons carry colour charge",
                  "C": "Photons carry electric charge", "D": "Neutrinos are massless in the SM",
                  "E": "The question and/or one or many answers seem to be ambiguous. Reason:"})
        stats = apply_amc_answers(e, AMC)
        part = e.problems[0].parts[0]
        self.assertEqual(part.gold_answer.value, "B,D")
        self.assertEqual(list(part.options), ["A", "B", "C", "D"])
        self.assertEqual(stats["amc_applied"], 1)

    def test_options_in_another_order_are_matched_by_text(self):
        e = exam({"A": "Neutrinos are massless in the SM", "B": "Photons carry electric charge",
                  "C": "Gluons carry colour charge", "D": "The weak interaction couples to leptons"})
        apply_amc_answers(e, AMC)
        self.assertEqual(e.problems[0].parts[0].gold_answer.value, "A,C")

    def test_math_options_fall_back_to_printed_order(self):
        e = exam({"A": "$1$", "B": "$2$", "C": "$x$", "D": "$y$"})
        apply_amc_answers(e, {"3": [("1", False), ("2", True), ("α", False), ("β", True)]})
        self.assertEqual(e.problems[0].parts[0].gold_answer.value, "B,D")

    def test_option_count_mismatch_leaves_the_gold_alone(self):
        e = exam({"A": "first option", "B": "second option"}, gold="A")
        self.assertEqual(apply_amc_answers(e, AMC)["amc_skipped"], 1)
        self.assertEqual(e.problems[0].parts[0].gold_answer.value, "A")

    def test_hint_gives_positions_only_for_keyed_questions(self):
        self.assertIn("number 2, 4", amc_hint(AMC, "Q3"))
        self.assertEqual(amc_hint(AMC, "Q4"), "")


class AmcSplitTests(unittest.TestCase):
    def test_first_question_line_per_number_in_order(self):
        md = "".join(f"**Question {n}** (2 Points) text\n- [ ] a\n- [ ] The question and/or one or many answers "
                     f"seem to be ambiguous.\n" for n in range(1, 7)) + "Question 3 again in a footer\n"
        toc = amc_toc(md)
        self.assertEqual([e.problem_id for e in toc.problems], ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6"])

    def test_not_used_without_the_ambiguous_box(self):
        self.assertIsNone(amc_toc("".join(f"Question {n}\ntext\n" for n in range(1, 7))))


class LoopAndPointTests(unittest.TestCase):
    def test_dot_run_counts_as_a_loop(self):
        self.assertTrue(looks_degenerate("Question 9 " + "." * 300))
        self.assertFalse(looks_degenerate("a normal sentence " * 20))

    def test_solution_points_rescaled_to_the_printed_total(self):
        data = {"problem_id": "6", "title": "t", "points": 33, "context": "", "parts": [
            {"part_id": f"6{c}", "type": "free_response", "points": p, "question": "Compute the quantity.",
             "gold_answer": {"kind": "none"}, "reference_solution": "The official derivation.",
             "rubric": [{"step_id": f"6{c}.1", "description": "method step", "points": p - 1, "kind": "method",
                         "source": "given"},
                        {"step_id": f"6{c}.2", "description": "result step", "points": 1, "kind": "result",
                         "source": "given"}]}
            for c, p in (("a", 10), ("b", 12), ("c", 11))]}
        fixed, note = rescale_points(data, 25.0)
        prob = Problem.model_validate(fixed)
        self.assertAlmostEqual(prob.points, 25.0)
        self.assertIn("0.758", note)
        self.assertIsNone(rescale_points(data, 100.0))  # factor outside 0.5-2: no repair


class LanguageTests(unittest.TestCase):
    @staticmethod
    def exam(*texts):
        return {"problems": [{"context": t, "parts": [{"question": "", "options": None}]} for t in texts]}

    def test_language_from_the_question_text(self):
        en = "Consider the motion of a particle in a box that is with the walls of the box. " * 2
        de = "Betrachten Sie die Bewegung eines Teilchens in der Box, das mit den Wänden und der Box wechselwirkt. " * 2
        self.assertEqual(exam_language(self.exam(en, en)), "en")
        self.assertEqual(exam_language(self.exam(de, de)), "de")
        self.assertEqual(exam_language(self.exam(en, de)), "mixed")
        self.assertEqual(exam_language(self.exam(en, "$x^2$")), "en")  # too few words: not counted
        self.assertIsNone(exam_language(self.exam("$x^2$")))


if __name__ == '__main__':
    unittest.main()
