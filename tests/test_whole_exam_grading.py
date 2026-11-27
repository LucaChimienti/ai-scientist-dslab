"""Three judges, each with its own rubric; per-problem (default) or whole-exam requests; local MC check is a diagnostic only."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from baseline_multimodal_harness import eval as evaluation
from baseline_multimodal_harness.derive_rubrics import derive
from baseline_multimodal_harness.eval_helpers.check_mc import compare
from baseline_multimodal_harness.eval_helpers.evaluate_exam import JUDGES, build_request, judge_settings, manifest_items, problem_groups
from baseline_multimodal_harness.models import DEEPSEEK, GLM53, KIMI, Settings
from baseline_multimodal_harness.rubrics import rubric_path

TRANSCRIPTION = {'exam_grading_rules': 'Folgefehler werden nicht bestraft.', 'answers': [
    dict(question_id='1a', type='multiple_choice', question='Pick one', answer='b', max_points=1, partial_credit=[], grading_notes=''),
    dict(question_id='2', type='free_response', question='Derive', answer='Gold', max_points=1, partial_credit=[], grading_notes='')]}
# Candidate used a different ID spelling for 1a; the judges (mocked) matched it by content.
ANSWERS = {'answers': [dict(question_id='1_a', type='multiple_choice', answer='b'),
                       dict(question_id='2', type='free_response', answer='Candidate')]}


def judged(free_points):
    return {'grades': [dict(rubric_item='1a', rubric_name='Multiple choice 1a', max_points=1, awarded_points=1, explanation='b selected'),
                       dict(rubric_item='2', rubric_name='Free response 2', max_points=1, awarded_points=free_points, explanation='x')],
            'human_review_recommended': False, 'human_review_reason': ''}


class WholeExamGradingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.solution = self.root / 'data/prepared_solutions/PhysikI/abc123/answers.json'
        self.answer = self.root / 'run/answers.json'
        for path, value in ((self.solution, TRANSCRIPTION), (self.answer, ANSWERS)):
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(value), encoding='utf-8')
        with contextlib.redirect_stdout(io.StringIO()):
            for model in JUDGES:  # no derivation targets: official rubric copied without an API call
                self.assertEqual(derive('PhysikI/abc123', model, Settings(), root=self.root)['status'], 'no_derivation_needed')
        self.out = self.root / 'run/grades'

    def tearDown(self):
        self.tmp.cleanup()

    def test_request_contains_both_documents_manifest_and_exam_rules(self):
        rubric = rubric_path(self.solution, GLM53)
        request = build_request('PhysikI/abc123', rubric.read_bytes(), self.answer.read_bytes(), GLM53, judge_settings(GLM53))
        system, user = (m['content'] for m in request['messages'])
        self.assertIn('EXAM-SPECIFIC MANIFEST AND POLICIES', system)
        self.assertIn('Folgefehler werden nicht bestraft.', system)
        self.assertIn('"rubric_item": "1a"', system)
        self.assertIn('"Gold"', user)
        self.assertIn('"1_a"', user)
        self.assertEqual(request['extra_body'], {'chat_template_kwargs': {'reasoning_effort': 'low'}})  # standard: GLM low
        self.assertEqual(build_request('PhysikI/abc123', rubric.read_bytes(), self.answer.read_bytes(),
                                       DEEPSEEK, judge_settings(DEEPSEEK))['extra_body'],
                         {'chat_template_kwargs': {'reasoning_effort': 100}})
        kimi = build_request('PhysikI/abc123', rubric_path(self.solution, KIMI).read_bytes(), self.answer.read_bytes(),
                             KIMI, judge_settings(KIMI))
        self.assertEqual(('reasoning_effort' in kimi, kimi['temperature']), (False, 0.0))  # third judge: deployment default

    def test_mean_of_judges_agreement_and_disagreement_flag(self):
        results = {DEEPSEEK: judged(1), GLM53: judged(0), KIMI: judged(1)}
        def fake(request, out, references, timeout, max_seconds):
            return json.loads(json.dumps(results[request['model']]))
        with patch.object(evaluation, 'evaluate', side_effect=fake) as api, contextlib.redirect_stdout(io.StringIO()):
            report = evaluation.grade_exam(self.answer, self.solution, self.out, split=False)  # one request per exam
            self.assertEqual(api.call_count, 3)
            self.assertAlmostEqual(report['percentage'], 250 / 3)
            self.assertEqual({m: j['percentage'] for m, j in report['per_judge'].items()}, {DEEPSEEK: 100.0, GLM53: 50.0, KIMI: 100.0})
            self.assertEqual(report['agreement']['exam_percentage_difference'], 50.0)
            self.assertEqual(report['agreement']['large_disagreement_item_ids'], ['2'])
            self.assertEqual(report['agreement']['exact_agreement_rate'], 0.5)
            self.assertTrue(report['judge_disagreement_flag'] and report['provisional'])
            per_judge = json.loads((self.out / 'RCP-AIaaS__deepseek-ai__DeepSeek-V4.1-Flash-1017/evaluation.json').read_text())
            self.assertEqual(per_judge['local_mc_check']['awarded_points'], 0)  # 1_a unmatched locally
            self.assertEqual(per_judge['mc_awarded_points'], 1)               # judge matched it by content
            self.assertEqual(per_judge['unmatched_candidate_ids'], ['1_a'])
            # Judge-free MC baseline: 1_a does not match 1a exactly, so exact match awards 0 while both
            # judges award 1; the mixed score takes MC from exact match and FR from the judges' mean.
            exact = report['mc_exact_match']
            self.assertEqual((exact['awarded_points'], exact['max_points'], exact['items']), (0, 1, 1))
            self.assertEqual(exact['per_judge'][GLM53], {'mc_awarded_points': 1.0, 'agreeing_items': 0,
                                                         'agreement_rate': 0.0, 'disagreeing_item_ids': ['1a']})
            self.assertAlmostEqual(report['percentage_mc_exact'], 100 / 3)  # (0 + mean(1, 0, 1)) / 2
            again = evaluation.grade_exam(self.answer, self.solution, self.out, split=False)
            self.assertEqual(api.call_count, 3)  # identical saved grades reused
            self.assertAlmostEqual(again['percentage'], 250 / 3)

    def test_per_problem_requests_are_merged_into_one_exam_grade(self):
        def fake(request, out, references, timeout, max_seconds):
            wanted = {r['question_id'] for r in references}
            self.assertIn('"scope"', request['messages'][0]['content'])
            full = judged(1)
            graded = [g for g in full['grades'] if g['rubric_item'] in wanted]
            reason = 'check 2' if wanted == {'2'} and request['model'] == GLM53 else ''
            return {'grades': graded, 'human_review_recommended': bool(reason), 'human_review_reason': reason}
        with patch.object(evaluation, 'evaluate', side_effect=fake) as api, contextlib.redirect_stdout(io.StringIO()):
            report = evaluation.grade_exam(self.answer, self.solution, self.out)  # default: one request per problem
            self.assertEqual(api.call_count, 6)  # 2 problems x 3 judges
            self.assertEqual(report['percentage'], 100.0)
            glm = json.loads((self.out / 'CSCS-Inference__zai-org__GLM-5.3/evaluation.json').read_text())
            self.assertEqual([g['rubric_item'] for g in glm['grades']], ['1a', '2'])
            self.assertEqual(glm['human_review_reason'], '[Problem 2] check 2')
            self.assertTrue(report['provisional'])
            evaluation.grade_exam(self.answer, self.solution, self.out)
            self.assertEqual(api.call_count, 6)  # saved per-problem grades reused

    def test_rate_limits_are_retried_and_invalid_grades_corrected(self):
        class RateLimitError(Exception):
            pass
        calls = {DEEPSEEK: [], GLM53: [], KIMI: []}
        def fake(request, out, references, timeout, max_seconds):
            sent = calls[request['model']]
            sent.append(request['messages'])
            if request['model'] == DEEPSEEK and len(sent) == 1:
                raise RateLimitError()
            if request['model'] == DEEPSEEK and len(sent) == 2:  # stream closed by the server: retried
                raise ValueError('Incomplete response: finish_reason=None')
            if request['model'] == GLM53 and len(sent) == 1:
                out.mkdir(parents=True)
                (out / 'response.txt').write_text('{"grades": []}', encoding='utf-8')
                raise ValueError('Grade 1: wrong fields')
            return judged(1)
        with patch.object(evaluation, 'evaluate', side_effect=fake), patch.object(evaluation.time, 'sleep') as sleep, patch.object(evaluation.random, 'uniform', return_value=1.0),                 contextlib.redirect_stdout(io.StringIO()):
            report = evaluation.grade_exam(self.answer, self.solution, self.out, split=False)
        self.assertEqual(report['percentage'], 100.0)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], list(evaluation.TRANSIENT_WAITS[:2]))
        self.assertEqual(calls[DEEPSEEK][0], calls[DEEPSEEK][2])  # retried unchanged
        self.assertFalse(evaluation.transient(ValueError('Incomplete response: finish_reason=length')))
        self.assertEqual([m['role'] for m in calls[GLM53][1][-2:]], ['assistant', 'user'])
        self.assertEqual(calls[GLM53][1][-2]['content'], '{"grades": []}')
        self.assertIn('Grade 1: wrong fields', calls[GLM53][1][-1]['content'])
        saved = json.loads((self.out / 'CSCS-Inference__zai-org__GLM-5.3/request.json').read_text())
        self.assertEqual(saved['messages'], calls[GLM53][0])  # cache key stays the uncorrected request

    def test_judge_time_limit_is_retried_once(self):
        calls = []
        def fake(request, out, references, timeout, max_seconds):
            calls.append(request['model'])
            if request['model'] == DEEPSEEK and calls.count(DEEPSEEK) == 1:
                raise TimeoutError('Time budget exceeded')
            return judged(1)
        with patch.object(evaluation, 'evaluate', side_effect=fake), contextlib.redirect_stdout(io.StringIO()):
            report = evaluation.grade_exam(self.answer, self.solution, self.out, split=False)
        self.assertEqual((calls.count(DEEPSEEK), report['percentage']), (2, 100.0))
        def always(request, out, references, timeout, max_seconds):
            raise TimeoutError('Time budget exceeded')
        with patch.object(evaluation, 'evaluate', side_effect=always), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(TimeoutError):
                evaluation.grade_exam(self.answer, self.solution, self.root / 'other', split=False)

    def test_per_problem_request_is_trimmed_to_problem_and_dependencies(self):
        rubric = {'exam_grading_rules': '', 'answers': [
            dict(question_id='a', problem_id='P1', type='free_response', question='Q', answer='A1', max_points=1,
                 partial_credit=[], grading_notes='', dependencies=[]),
            dict(question_id='b', problem_id='P1', type='free_response', question='Q', answer='B1', max_points=1,
                 partial_credit=[], grading_notes='', dependencies=['a']),
            dict(question_id='c', problem_id='P2', type='free_response', question='Q', answer='C1', max_points=1,
                 partial_credit=[], grading_notes='', dependencies=['b']),
            dict(question_id='d', problem_id='P3', type='multiple_choice', question='Q', answer='a,c', max_points=1,
                 partial_credit=[], grading_notes='', dependencies=[])]}
        self.assertEqual(problem_groups(rubric['answers']), [('P1', ['a', 'b']), ('P2', ['c']), ('P3', ['d'])])
        self.assertIn('Several options are correct', manifest_items(rubric['answers'])[3]['notes'])
        self.assertEqual(manifest_items(rubric['answers'])[0]['notes'], '')
        answers = {'answers': [dict(question_id=q, type='free_response', answer=f'cand-{q}') for q in 'abc'] +
                              [dict(question_id='D', type='multiple_choice', answer='a,c')]}
        request = build_request('PhysikI/abc123', json.dumps(rubric).encode(), json.dumps(answers).encode(),
                                GLM53, judge_settings(GLM53), only=['c'])
        user = request['messages'][1]['content']
        for present in ('A1', 'B1', 'C1', 'cand-a', 'cand-b', 'cand-c'):  # c depends on b, b on a
            self.assertIn(present, user)
        self.assertNotIn('cand-D', user.replace('"D"', ''))  # other problems are left out
        self.assertNotIn('"a,c"', user)
        mismatched = {'answers': [dict(question_id='Problem 3', type='multiple_choice', answer='c')] + answers['answers'][:3]}
        user = build_request('PhysikI/abc123', json.dumps(rubric).encode(), json.dumps(mismatched).encode(),
                             GLM53, judge_settings(GLM53), only=['d'])['messages'][1]['content']
        self.assertIn('cand-a', user)  # graded ID not found: complete candidate document kept

    def test_batch_summary_reports_exact_match_mc_beside_the_judges(self):
        from baseline_multimodal_harness.run_benchmark import update_score
        def exam(awarded, agree):
            return {'status': 'completed', 'percentage': 50.0, 'percentage_mc_exact': 40.0,
                    'per_judge_percentage': {m: 50.0 for m in JUDGES},
                    'mc_exact_match': {'awarded_points': awarded, 'max_points': 4, 'items': 4,
                                       'per_judge': {m: {'mc_awarded_points': 3, 'agreeing_items': agree} for m in JUDGES}}}
        summary = {'exams': [exam(2, 3), exam(4, 4), {'status': 'completed', 'percentage': 80.0,
                                                      'percentage_mc_exact': 80.0, 'mc_exact_match': None,
                                                      'per_judge_percentage': {m: 80.0 for m in JUDGES}}]}
        update_score(summary)
        exact = summary['mc_exact_match']
        self.assertEqual((exact['exams'], exact['items'], exact['awarded_points'], exact['percentage']), (2, 8, 6.0, 75.0))
        self.assertEqual(exact['per_judge'][GLM53], {'mc_awarded_points': 6, 'item_agreement_rate': 7 / 8})
        self.assertAlmostEqual(summary['benchmark_score_mc_exact_percent'], 160 / 3)

    def test_strict_score_and_batch_answering_metrics(self):
        from decimal import Decimal
        from baseline_multimodal_harness.run_benchmark import strict_percentage, update_score
        results = {DEEPSEEK: judged(1), GLM53: judged(0), KIMI: judged(1)}
        def fake(request, out, references, timeout, max_seconds):
            return json.loads(json.dumps(results[request['model']]))
        with patch.object(evaluation, 'evaluate', side_effect=fake), contextlib.redirect_stdout(io.StringIO()):
            report = evaluation.grade_exam(self.answer, self.solution, self.out, split=False)
        # Item 2 answered at fallback effort: judges gave 1, 0 and 1, so the strict score drops by (2/3) / 2 points.
        self.assertAlmostEqual(strict_percentage(report, ['2'], Decimal(2)), 50.0)
        self.assertAlmostEqual(strict_percentage(report, [], Decimal(2)), 250 / 3)
        record = lambda status, fallback, seconds: {'status': status, 'fallback': fallback, 'answer_seconds': seconds,
                                                    'total_seconds': seconds or 900}
        summary = {'exams': [
            {'status': 'completed', 'percentage': 75.0, 'percentage_strict': 50.0,
             'per_judge_percentage': {m: 75.0 for m in JUDGES},
             'problem_records': [record('completed', False, 10), record('completed', True, 30)]},
            {'status': 'completed', 'percentage': 25.0, 'percentage_strict': 25.0,
             'per_judge_percentage': {m: 25.0 for m in JUDGES},
             'problem_records': [record('completed', False, 20), record('failed', True, None)]}]}
        update_score(summary)
        answering = summary['answering']
        self.assertEqual((answering['problems'], answering['answered'], answering['unanswered'], answering['fallback'],
                          answering['fallback_answered'], answering['fallback_rate'], answering['answer_seconds_median'],
                          answering['answer_seconds_max']), (4, 3, 1, 2, 1, 0.5, 20, 30))
        self.assertEqual((summary['benchmark_score_percent'], summary['benchmark_score_strict_percent']), (50.0, 37.5))

    def test_changed_transcription_invalidates_rubrics(self):
        data = json.loads(self.solution.read_text())
        data['answers'][1]['answer'] = 'Changed'
        self.solution.write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaises(ValueError), contextlib.redirect_stdout(io.StringIO()):
            evaluation.grade_exam(self.answer, self.solution, self.out, dry_run=True)

    def test_rubric_name_ignores_case_and_spacing_but_not_wording(self):
        from baseline_multimodal_harness.eval_helpers.evaluate_exam import validate_result
        solutions = TRANSCRIPTION['answers']
        recased = judged(1)
        recased['grades'][0]['rubric_name'] = 'Multiple  Choice 1a'  # GLM 5.3, pr2mjqw0
        validate_result(recased, solutions)
        renamed = judged(1)
        renamed['grades'][0]['rubric_name'] = 'Free response 1a'
        with self.assertRaisesRegex(ValueError, 'name or maximum differs'):
            validate_result(renamed, solutions)

    def test_local_mc_check_unchanged(self):
        result = compare({'extra': dict(type='multiple_choice', answer='a')},
                         {'1': dict(type='multiple_choice', answer='b', max_points=2)})
        self.assertEqual((result['awarded_points'], result['max_points'], result['unexpected_mc_ids']), (0, 2, ['extra']))


class PointsToleranceTests(unittest.TestCase):
    def test_float_sum_of_sixths_matches_judge_total(self):
        from decimal import Decimal
        from baseline_multimodal_harness.eval_helpers.evaluate_exam import number, same_points
        # EinfhrungindieFestkrperphysik/gdcrhffv: 18 items of 1/6 point plus whole and half points.
        maxima = [1 / 6] * 18 + [1, 1, 1, 0.75, 0.75] + [0.5] * 15
        official = sum((number(v) for v in maxima), Decimal(0))
        self.assertNotEqual(official, number(15.0))
        self.assertTrue(same_points(official, number(15.0)))
        self.assertFalse(same_points(official, number(14.5)))
