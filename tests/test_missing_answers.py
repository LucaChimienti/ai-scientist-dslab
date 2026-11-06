import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from baseline_multimodal_harness.eval import evaluate_questions
from baseline_multimodal_harness.eval_helpers.check_mc import compare

class MissingAnswersTests(unittest.TestCase):
    def test_missing_free_answer_is_zero_without_api(self):
        reference=dict(question_id='2a',type='free_response',question='Task',answer='Gold',max_points=3,
                       partial_credit=[dict(description='Step',points=3)],grading_notes='')
        mc=dict(max_points=0,awarded_points=0)
        with tempfile.TemporaryDirectory() as tmp, patch('baseline_multimodal_harness.eval.evaluate') as api, contextlib.redirect_stdout(io.StringIO()):
            result=evaluate_questions([{}],Path(tmp),[reference],{'unmatched':{'answer':'Other'}},mc,10,10)
            self.assertEqual(result['grades'][0]['awarded_points'],0)
            self.assertEqual(result['grades'][0]['max_points'],3)
            api.assert_not_called()

    def test_missing_mc_is_zero_and_extras_are_ignored(self):
        result=compare({'extra':dict(type='multiple_choice',answer='a')},
                       {'1':dict(type='multiple_choice',answer='b',max_points=2)})
        self.assertEqual(result['awarded_points'],0)
        self.assertEqual(result['max_points'],2)
        self.assertEqual(result['unexpected_mc_ids'],['extra'])
