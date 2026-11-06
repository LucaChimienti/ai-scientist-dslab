"""The user-approved binary default must not replace printed fractional marks."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from baseline_multimodal_harness.parse_solution_from_png import validate_solutions
from baseline_multimodal_harness.eval_helpers.evaluate_free_response import validate_grades, apply_reference_review_flags

class BinaryScoringTests(unittest.TestCase):
    def setUp(self):
        self.reference = dict(question_id='2b', type='free_response', question='Question',
                              answer='Official answer', max_points=1, partial_credit=[], grading_notes='')
        self.grade = dict(question_id='2b', max_points=1, awarded_points=1, explanation='Correct',
                          partial_credit=[], human_review_reason='')
        self.answers = {'2b': {'answer': 'Candidate'}}

    def test_binary_preparation_and_grading(self):
        validate_solutions({'answers': [self.reference]})
        for points in (0, 1):
            self.grade['awarded_points'] = points
            value = {'grades': [self.grade]}
            validate_grades(value, [self.reference], self.answers)
            self.assertEqual(apply_reference_review_flags(value, [self.reference]), [])
        self.grade['awarded_points'] = 0.5
        with self.assertRaises(ValueError):
            validate_grades({'grades': [self.grade]}, [self.reference], self.answers)

    def test_multi_point_grading_is_all_or_nothing(self):
        self.reference['max_points'] = 2
        self.grade['max_points'] = 2
        for points in (0, 2):
            self.grade['awarded_points'] = points
            value = {'grades': [self.grade]}
            validate_grades(value, [self.reference], self.answers)
            self.assertEqual(apply_reference_review_flags(value, [self.reference]), [])
        for points in (0.5, 1, 1.5):
            self.grade['awarded_points'] = points
            with self.subTest(points=points), self.assertRaises(ValueError):
                validate_grades({'grades': [self.grade]}, [self.reference], self.answers)

    def test_explicit_fractional_credit_is_preserved(self):
        self.reference['partial_credit'] = [dict(description='Setup', points=0.5), dict(description='Result', points=0.5)]
        self.grade['partial_credit'] = [dict(step_index=0, awarded_points=0.5, explanation='Correct'), dict(step_index=1, awarded_points=0, explanation='Wrong')]
        self.grade['awarded_points'] = 0.5
        validate_solutions({'answers': [self.reference]})
        validate_grades({'grades': [self.grade]}, [self.reference], self.answers)

    def test_missing_multi_point_breakdown_still_requires_note(self):
        self.reference['max_points'] = 2
        with self.assertRaises(ValueError):
            validate_solutions({'answers': [self.reference]})

    def test_notes_still_trigger_review(self):
        self.reference['grading_notes'] = 'Explicit exception: partial credit may be awarded.'
        self.grade['awarded_points'] = 0.5
        self.grade['human_review_reason'] = 'Review explicit exception.'
        validate_grades({'grades': [self.grade]}, [self.reference], self.answers)
