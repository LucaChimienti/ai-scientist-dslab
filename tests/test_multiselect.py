import sys
from pathlib import Path
import unittest
from jsonschema import ValidationError
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from baseline_multimodal_harness.baseline_png_harness import validate_answers
from baseline_multimodal_harness.eval_helpers.check_mc import compare
from baseline_multimodal_harness.mc_policy import MULTI_SELECT_EXAM

class MultiSelectTests(unittest.TestCase):
    def test_validation_exception_is_exam_scoped(self):
        data={'answers':[dict(question_id='1e',type='multiple_choice',answer='a,b')]}
        validate_answers(data,exam_id=MULTI_SELECT_EXAM)
        for exam in ('','PhysikIII/dsfy5aoz','PhysikII/uzmja5q9'):
            with self.subTest(exam=exam),self.assertRaises(ValidationError):
                validate_answers(data,exam_id=exam)

    def test_complete_set_is_required(self):
        gold={'1e':dict(type='multiple_choice',answer='a,b',max_points=1)}
        for answer,points in [('a,b',1),('b,a',1),('a',0),('b',0),('a,b,c',0),('a,a,b',0)]:
            with self.subTest(answer=answer):
                candidate={'1e':dict(type='multiple_choice',answer=answer)}
                self.assertEqual(compare(candidate,gold,exam_id=MULTI_SELECT_EXAM)['awarded_points'],points)
        with self.assertRaises(ValueError):
            compare({},gold)
