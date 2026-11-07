"""Multiple choice: lowercase option labels, comma-separated multi-select, exact-set scoring."""
import sys
from pathlib import Path
import unittest
from jsonschema import ValidationError
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from baseline_multimodal_harness.baseline_png_harness import validate_answers
from baseline_multimodal_harness.eval_helpers.check_mc import compare
from baseline_multimodal_harness.mc_policy import is_multi_select, mc_labels

class MultiSelectTests(unittest.TestCase):
    def test_labels_and_multi_select_are_valid_everywhere(self):
        for answer in ('a','iii','a,b','i,iv'):
            with self.subTest(answer=answer):
                validate_answers({'answers':[dict(question_id='1e',type='multiple_choice',answer=answer)]})
        for answer in ('A)','a, b,','a b'):
            with self.subTest(answer=answer),self.assertRaises(ValidationError):
                validate_answers({'answers':[dict(question_id='1e',type='multiple_choice',answer=answer)]})

    def test_canonical_labels(self):
        self.assertEqual(mc_labels(' B, a '),'a,b')
        self.assertIsNone(mc_labels('a,a'))
        self.assertTrue(is_multi_select(dict(type='multiple_choice',answer='a,c')))
        self.assertFalse(is_multi_select(dict(type='multiple_choice',answer='iii')))

    def test_complete_set_is_required(self):
        gold={'1e':dict(type='multiple_choice',answer='a,b',max_points=1)}
        for answer,points in [('a,b',1),('b,a',1),('a',0),('b',0),('a,b,c',0),('a,a,b',0)]:
            with self.subTest(answer=answer):
                candidate={'1e':dict(type='multiple_choice',answer=answer)}
                self.assertEqual(compare(candidate,gold)['awarded_points'],points)
        single={'2':dict(type='multiple_choice',answer='iii',max_points=2)}
        self.assertEqual(compare({'2':dict(type='multiple_choice',answer='iii')},single)['awarded_points'],2)
        self.assertEqual(compare({'2':dict(type='multiple_choice',answer='ii,iii')},single)['awarded_points'],0)
