"""Whole-exam judge contract: external result format, 0/max default, printed fractional marks kept."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from baseline_multimodal_harness.parse_solution_from_png import validate_solutions
from baseline_multimodal_harness.eval_helpers.evaluate_exam import (
    apply_reference_review_flags, manifest_items, validate_result)


def grade(qid, kind, maximum, awarded):
    return dict(rubric_item=qid, rubric_name=f'{kind} {qid}', max_points=maximum,
                awarded_points=awarded, explanation='Reason')


class BinaryScoringTests(unittest.TestCase):
    def setUp(self):
        self.mc = dict(question_id='1a', type='multiple_choice', question='Q', answer='b',
                       max_points=1, partial_credit=[], grading_notes='')
        self.free = dict(question_id='2b', type='free_response', question='Q', answer='Gold',
                         max_points=2, partial_credit=[], grading_notes='')
        self.refs = [self.mc, self.free]

    def result(self, mc_points, free_points, reason=''):
        return {'grades': [grade('1a', 'Multiple choice', 1, mc_points), grade('2b', 'Free response', 2, free_points)],
                'human_review_recommended': bool(reason), 'human_review_reason': reason}

    def test_all_or_nothing_mc_and_free_response(self):
        self.assertEqual([i['allowed_points'] for i in manifest_items(self.refs)], [[0, 1], [0, 2]])
        for mc, free in ((0, 0), (1, 2)):
            validate_result(self.result(mc, free), self.refs)
        for mc, free in ((0.5, 0), (0, 1), (0, 1.5), (0, 3)):
            with self.subTest(mc=mc, free=free), self.assertRaises(ValueError):
                validate_result(self.result(mc, free), self.refs)

    def test_explicit_fractional_credit_is_continuous(self):
        self.free['partial_credit'] = [dict(description='Setup', points=0.5), dict(description='Result', points=1.5)]
        validate_solutions({'answers': self.refs})
        self.assertEqual(manifest_items(self.refs)[1]['score_mode'], 'continuous')
        value = self.result(1, 0.5)
        validate_result(value, self.refs)
        self.assertEqual(apply_reference_review_flags(value, self.refs), [])
        self.assertFalse(value['human_review_recommended'])

    def test_external_contract_is_strict(self):
        bad = self.result(1, 2)
        bad['grades'].reverse()
        with self.assertRaises(ValueError):
            validate_result(bad, self.refs)
        bad = self.result(1, 2)
        bad['grades'].pop()
        with self.assertRaises(ValueError):
            validate_result(bad, self.refs)
        bad = self.result(1, 2)
        bad['human_review_recommended'] = True
        with self.assertRaises(ValueError):
            validate_result(bad, self.refs)
        bad = self.result(1, 2)
        bad['grades'][0]['partial_credit'] = []
        with self.assertRaises(ValueError):
            validate_result(bad, self.refs)

    def test_missing_multi_point_breakdown_still_requires_note(self):
        with self.assertRaises(ValueError):
            validate_solutions({'answers': self.refs})

    def test_free_response_notes_add_exam_level_flag_without_changing_marks(self):
        self.free['grading_notes'] = 'Explicit exception: partial credit may be awarded.'
        self.mc['grading_notes'] = 'Options unlabeled; letters assigned in printed order.'
        value = self.result(1, 1, reason='2b: unclear sign convention.')
        validate_result(value, self.refs)
        self.assertEqual(apply_reference_review_flags(value, self.refs), ['2b'])
        self.assertTrue(value['human_review_recommended'])
        self.assertIn('2b: unclear sign convention.', value['human_review_reason'])
        self.assertIn('Harness flag: 2b: Explicit exception', value['human_review_reason'])
        self.assertEqual([g['awarded_points'] for g in value['grades']], [1, 1])
