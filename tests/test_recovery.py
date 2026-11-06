import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock,patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from baseline_multimodal_harness.recovery import parse_json_response,run_with_recovery,retryable_api_error

class RecoveryTests(unittest.TestCase):
    def test_latex_invalid_escape_repair(self):
        data,meta=parse_json_response(r'{"answer":"\sqrt{x} + \omega"}')
        self.assertEqual(data['answer'],r'\sqrt{x} + \omega')
        self.assertEqual(meta['invalid_escape_repairs'],2)

    def test_valid_escapes_are_unchanged(self):
        value={'answer':'Line one\nLine two '+r'\sqrt{x}'}
        data,meta=parse_json_response(json.dumps(value))
        self.assertEqual(data,value)
        self.assertEqual(meta['invalid_escape_repairs'],0)

    def test_truncation_is_not_guessed(self):
        with self.assertRaises(json.JSONDecodeError):
            parse_json_response('{"answers": [')

    def test_nontransient_api_errors_are_not_retried(self):
        exc=RuntimeError('bad request');exc.status_code=400
        self.assertFalse(retryable_api_error(exc))
        exc.status_code=429
        self.assertTrue(retryable_api_error(exc))

    def invoke(self,run,read):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            counter=iter(range(10));record=Mock()
            result=run_with_recovery(run,lambda:Path(tmp)/str(next(counter)),references=[{'question_id':'GOLD_ID','type':'free_response','answer':'SECRET_GOLD'}],record_attempt=record,read_json=read,write_json=Mock(),base_prompt='Answer the images.')
            return result,record

    def test_coverage_retry_never_sends_reference_ids_or_answers(self):
        run=Mock(side_effect=[Path('bad'),Path('good')])
        read=lambda p: {'answers':[{'question_id':'wrong' if p.name=='bad' else 'GOLD_ID','type':'free_response'}]}
        result,record=self.invoke(run,read)
        self.assertEqual(result,Path('good'))
        self.assertEqual(record.call_count,2)
        for call in run.call_args_list:
            self.assertNotIn('GOLD_ID',call.args[1]);self.assertNotIn('SECRET_GOLD',call.args[1])

    def test_retries_are_bounded_and_keep_final_zero_coverage(self):
        run=Mock(return_value=Path('bad'))
        result,record=self.invoke(run,lambda p:{'answers':[{'question_id':'wrong','type':'multiple_choice'}]})
        self.assertEqual(run.call_count,3)
        self.assertEqual(record.call_count,3)

    def test_format_failure_retried_but_good_answers_not_repeated(self):
        run=Mock(side_effect=[ValueError('format'),Path('good')])
        result,record=self.invoke(run,lambda p:{'answers':[{'question_id':'GOLD_ID','type':'free_response'}]})
        self.assertEqual(run.call_count,2)

    def test_api_backoff(self):
        exc=RuntimeError();exc.status_code=503
        run=Mock(side_effect=[exc,Path('good')])
        with patch('baseline_multimodal_harness.recovery.time.sleep') as sleep:
            self.invoke(run,lambda p:{'answers':[{'question_id':'GOLD_ID','type':'free_response'}]})
            sleep.assert_called_once_with(2)
