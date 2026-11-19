"""Derived partial credit: only targets change, increments follow the exam (else 25%), failures are flagged."""
import contextlib
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from baseline_multimodal_harness import derive_rubrics, rubrics
from baseline_multimodal_harness.models import DEEPSEEK, Settings
from baseline_multimodal_harness.parse_solution_from_png import validate_solutions
from baseline_multimodal_harness.prepare_solutions import flag_for_review


def free(qid, maximum, steps=(), notes=''):
    return dict(question_id=qid, type='free_response', question='Q', answer='Official derivation', max_points=maximum,
                partial_credit=[dict(description=d, points=p) for d, p in steps], grading_notes=notes)


class RubricTests(unittest.TestCase):
    def setUp(self):
        self.transcription = {'answers': [
            dict(question_id='1a', type='multiple_choice', question='Q', answer='a', max_points=1, partial_credit=[], grading_notes=''),
            free('2a', 2, [('Setup', 0.5), ('Result', 1.5)]),
            free('2b', 3, notes='Keine Aufschlüsselung angegeben.'),
            free('2c', 1),
            free('3', 2, [('Ansatz', None), ('Ergebnis', None)], notes='Punkte unleserlich.'),
            free('4', 2, [('Ansatz', 0.5), ('Ergebnis', 1)], notes='Schrittpunkte summieren zu 1.5, Maximum 2.')]}

    def test_targets_and_increments(self):
        found = rubrics.targets(self.transcription)
        self.assertEqual([(t['question_id'], t['kind']) for t in found],
                         [('2b', 'missing'), ('3', 'unscored_steps'), ('4', 'inconsistent_steps')])
        self.assertEqual(found[2]['official_steps'], self.transcription['answers'][5]['partial_credit'])
        self.assertEqual(found[0]['point_increment'], 0.5)          # finest unit of this exam's official steps
        self.assertEqual(found[1]['official_step_descriptions'], ['Ansatz', 'Ergebnis'])
        no_official = {'answers': [free('1', 4, notes='none')]}
        self.assertEqual(rubrics.targets(no_official)[0]['point_increment'], 1.0)  # 25% of 4

    def derived(self, steps_2b=(('Ansatz', 1), ('Rechnung', 1.5), ('Ergebnis', 0.5)), steps_3=(('Ansatz', 1), ('Ergebnis', 1)),
                steps_4=(('Ansatz', 0.5), ('Ergebnis', 1), ('Einheiten', 0.5))):
        def item(qid, steps, note):
            return {'question_id': qid, 'partial_credit': [dict(description=d, points=p) for d, p in steps], 'derivation_note': note}
        return {'items': [item('2b', steps_2b, 'From the official solution.'),
                          item('3', steps_3, 'Points assigned to official steps.'),
                          item('4', steps_4, 'Added the omitted unit check to reach the maximum.')]}

    def test_valid_merge_keeps_official_content(self):
        rubric = rubrics.validate_rubric(rubrics.merge(self.transcription, self.derived()), self.transcription)
        sources = {a['question_id']: a['partial_credit_source'] for a in rubric['answers']}
        self.assertEqual(sources, {'1a': 'official', '2a': 'official', '2b': 'derived', '2c': 'official',
                                   '3': 'derived', '4': 'derived'})
        self.assertEqual(rubric['answers'][1], {**self.transcription['answers'][1], 'partial_credit_source': 'official'})
        self.assertEqual(rubric['answers'][5]['official_partial_credit'], self.transcription['answers'][5]['partial_credit'])
        self.assertNotIn('official_partial_credit', rubric['answers'][2])

    def test_invalid_derivations_are_rejected(self):
        bad = [self.derived(steps_2b=(('A', 1), ('B', 1))),                    # sum 2 != 3
               self.derived(steps_2b=(('A', 1.25), ('B', 1.75))),              # off the 0.5 grid
               self.derived(steps_2b=(('A', 3), ('B', 0))),                    # zero-point step
               self.derived(steps_3=(('Other', 1), ('Ergebnis', 1))),          # official description changed
               self.derived(steps_4=(('Ansatz', 0.5), ('Ergebnis', 1)))]       # still sums to 1.5, not 2
        for value in bad:
            with self.subTest(value=value), self.assertRaises(ValueError):
                rubrics.validate_rubric(rubrics.merge(self.transcription, value), self.transcription)
        extra = self.derived()  # an extra item for a real non-target part is dropped; 2a keeps its official steps
        extra['items'].insert(1, {'question_id': '2c', 'partial_credit': [], 'derivation_note': 'x'})
        extra['items'].append({'question_id': '2a', 'partial_credit': [], 'derivation_note': 'x'})
        merged = rubrics.validate_rubric(rubrics.merge(self.transcription, extra), self.transcription)
        self.assertEqual(merged['answers'][1], {**self.transcription['answers'][1], 'partial_credit_source': 'official'})
        self.assertEqual(merged['answers'][3]['partial_credit_source'], 'official')
        unknown = self.derived()
        unknown['items'].append({'question_id': '9z', 'partial_credit': [], 'derivation_note': 'x'})
        with self.assertRaises(ValueError):
            rubrics.merge(self.transcription, unknown)
        missing = self.derived()
        del missing['items'][1]  # a target left out still fails
        with self.assertRaises(ValueError):
            rubrics.merge(self.transcription, missing)
        tampered = rubrics.merge(self.transcription, self.derived())
        tampered['answers'][1]['answer'] = 'Edited'
        with self.assertRaises(ValueError):
            rubrics.validate_rubric(tampered, self.transcription)
        dropped = rubrics.merge(self.transcription, self.derived())
        del dropped['answers'][5]['official_partial_credit']
        with self.assertRaises(ValueError):
            rubrics.validate_rubric(dropped, self.transcription)

    def test_derive_publishes_or_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / 'data/prepared_solutions/PhysikI/abc/answers.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(self.transcription), encoding='utf-8')
            folder = rubrics.rubric_dir(path, DEEPSEEK)
            with patch.object(derive_rubrics, 'stream_json', side_effect=ValueError('Invalid JSON')), \
                    contextlib.redirect_stdout(io.StringIO()):
                result = derive_rubrics.derive('PhysikI/abc', DEEPSEEK, Settings(), root=root)
            self.assertEqual(result['status'], 'failed')
            self.assertEqual(json.loads((folder / 'human_review.json').read_text())['stage'], 'rubric_derivation')
            self.assertFalse((folder / 'answers.json').exists())
            def ok(request, out, validate, **kw):
                return validate(deepcopy(self.derived()))
            with patch.object(derive_rubrics, 'stream_json', side_effect=ok) as api, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(derive_rubrics.derive('PhysikI/abc', DEEPSEEK, Settings(), root=root)['status'], 'derived')
                self.assertEqual(derive_rubrics.derive('PhysikI/abc', DEEPSEEK, Settings(), root=root)['status'], 'cached')
                self.assertEqual(api.call_count, 1)
            self.assertFalse((folder / 'human_review.json').exists())
            rubrics.load_rubric(folder / 'answers.json', path)


class TranscriptionContractTests(unittest.TestCase):
    def test_dependencies_must_point_backwards(self):
        a, b = free('2a', 1), free('2b', 1)
        b['dependencies'] = ['2a']
        validate_solutions({'answers': [a, b]})
        a['dependencies'] = ['2b']
        b['dependencies'] = []
        with self.assertRaises(ValueError):
            validate_solutions({'answers': [a, b]})

    def test_printed_total_mismatch_needs_explanation(self):
        value = {'printed_total_points': 3, 'exam_grading_rules': '', 'answers': [free('1', 1)]}
        with self.assertRaises(ValueError):
            validate_solutions(value)
        validate_solutions({**value, 'grading_notes': 'Exam prints 3 points; sub-questions sum to 1.'})

    def test_failed_transcription_is_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            flag_for_review(Path(tmp), 'PhysikI/abc', {'error_type': 'JSONDecodeError', 'error': 'Expecting value'})
            flag = json.loads((Path(tmp) / 'data/prepared_solutions/PhysikI/abc/human_review.json').read_text())
            self.assertEqual((flag['stage'], flag['reason']), ('transcription', 'Expecting value'))


class FallbackTests(unittest.TestCase):
    def test_deepseek_falls_back_only_on_time_limits(self):
        transcription = {'answers': [free('2a', 2, [('Setup', 0.5), ('Result', 1.5)]), free('2b', 3, notes='none')]}
        good = {'items': [{'question_id': '2b', 'partial_credit': [dict(description='A', points=1.5), dict(description='B', points=1.5)],
                           'derivation_note': 'From the official solution.'}]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / 'data/prepared_solutions/PhysikI/abc/answers.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(transcription), encoding='utf-8')
            efforts = []
            def fake(request, out, validate, **kw):
                efforts.append(request['extra_body']['chat_template_kwargs']['reasoning_effort'])
                if efforts[-1] == 50:
                    raise TimeoutError('Time budget exceeded')
                return validate(deepcopy(good))
            high = Settings(reasoning_effort='50', temperature=1.0, top_p=0.95)
            with patch.object(derive_rubrics, 'stream_json', side_effect=fake), contextlib.redirect_stdout(io.StringIO()):
                result = derive_rubrics.derive('PhysikI/abc', DEEPSEEK, high, root=root, fallback_effort='5')
                self.assertEqual((result['status'], efforts), ('derived_after_fallback', [50, 5]))
                prov = json.loads((rubrics.rubric_dir(path, DEEPSEEK) / 'provenance.json').read_text())
                self.assertEqual(prov['settings']['effective_reasoning'], '5 (5)')
                self.assertEqual(prov['requested_settings']['effective_reasoning'], '50 (50)')
                self.assertEqual(derive_rubrics.derive('PhysikI/abc', DEEPSEEK, high, root=root, fallback_effort='5')['status'], 'cached')
                self.assertEqual(len(efforts), 2)
            efforts.clear()
            def invalid(request, out, validate, **kw):
                efforts.append(1); raise ValueError('2b: derived steps must sum to max_points 3')
            with patch.object(derive_rubrics, 'stream_json', side_effect=invalid), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(derive_rubrics.derive('PhysikI/abc', DEEPSEEK, high, root=root, force=True,
                                                       fallback_effort='5')['status'], 'failed')
                self.assertEqual(len(efforts), 1 + derive_rubrics.CORRECTIONS)  # corrections only, no effort fallback
            requests = []
            def corrected(request, out, validate, **kw):
                requests.append(request['messages'])
                if len(requests) == 1:
                    out.mkdir(parents=True)
                    (out / 'response.txt').write_text('{"items": []}', encoding='utf-8')
                    raise ValueError('2b: derived steps must sum to max_points 3')
                return validate(deepcopy(good))
            with patch.object(derive_rubrics, 'stream_json', side_effect=corrected), contextlib.redirect_stdout(io.StringIO()):
                result = derive_rubrics.derive('PhysikI/abc', DEEPSEEK, high, root=root, force=True, fallback_effort='5')
            self.assertEqual((result['status'], result['corrections']), ('derived', 1))
            self.assertEqual([m['role'] for m in requests[1][-2:]], ['assistant', 'user'])
            self.assertEqual(requests[1][-2]['content'], '{"items": []}')
            self.assertIn('must sum to max_points 3', requests[1][-1]['content'])
            prov = json.loads((rubrics.rubric_dir(path, DEEPSEEK) / 'provenance.json').read_text())
            self.assertEqual(prov['corrections'], 1)

    def test_glm_retries_once_at_low(self):
        from baseline_multimodal_harness.models import GLM53
        transcription = {'answers': [free('2a', 2, [('Setup', 0.5), ('Result', 1.5)]), free('2b', 3, notes='none')]}
        good = {'items': [{'question_id': '2b', 'partial_credit': [dict(description='A', points=1.5), dict(description='B', points=1.5)],
                           'derivation_note': 'From the official solution.'}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'data/prepared_solutions/PhysikI/abc/answers.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(transcription), encoding='utf-8')
            calls = []
            def flaky(request, out, validate, **kw):
                calls.append(request['extra_body']['chat_template_kwargs']['reasoning_effort'])
                if len(calls) == 1:
                    raise ValueError('Incomplete response: finish_reason=None')
                return validate(deepcopy(good))
            with patch.object(derive_rubrics, 'stream_json', side_effect=flaky), contextlib.redirect_stdout(io.StringIO()):
                result = derive_rubrics.derive('PhysikI/abc', GLM53, Settings(reasoning_effort='low'), root=Path(tmp),
                                               fallback_effort='low')
            self.assertEqual((result['status'], calls), ('derived_after_fallback', ['low', 'low']))
            calls.clear()
            def always_cut(request, out, validate, **kw):
                calls.append(1); raise TimeoutError('Time budget exceeded')
            with patch.object(derive_rubrics, 'stream_json', side_effect=always_cut), contextlib.redirect_stdout(io.StringIO()):
                result = derive_rubrics.derive('PhysikI/abc', GLM53, Settings(reasoning_effort='low'), root=Path(tmp),
                                               force=True, fallback_effort='low')
            self.assertEqual((result['status'], len(calls)), ('failed', 2))  # exactly one retry, then human review
