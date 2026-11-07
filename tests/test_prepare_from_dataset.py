"""Dataset release -> prepared solution: given steps only, derivation targets, MC labels, skipped choice exams."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from baseline_multimodal_harness import batch_common as common
from baseline_multimodal_harness.prepare_from_dataset import NOTE_GENERATED, NOTE_MIXED, publish
from baseline_multimodal_harness.rubrics import targets


def step(points, source):
    return dict(step_id='s', description=f'{source} step', points=points, kind='method', source=source)


def part(part_id, points, rubric, *, kind='free_response', gold=None, options=None, depends_on=()):
    return dict(part_id=part_id, type=kind, points=points, question=f'Question {part_id}', options=options,
                depends_on=list(depends_on), figure_pages=[], reference_solution=f'Solution {part_id}',
                gold_answer=gold or dict(kind='none'), rubric=rubric, labels={})


def exam(pdf_sha, selection_rule=None):
    return dict(exam_id='PhysikI/abc123', course='Physik I', language='de', total_points=13.5,
                selection_rule=selection_rule, transcription_notes=None,
                release=dict(dataset_version='v1', source_pdf_sha256=dict(exam_pdf=pdf_sha, solution_pdf='x')),
                problems=[
                    dict(problem_id='MC', title='Multiple Choice', points=2, context='', parts=[
                        part('1.1', 1, [step(1, 'given')], kind='multiple_choice', gold=dict(kind='choice', value='A,C'),
                             options={'A': 'x', 'B': 'y', 'C': 'z'}),
                        part('1.2', 1, [step(1, 'given')], kind='multiple_choice', gold=dict(kind='choice', value='III'),
                             options={'I': 'x', 'II': 'y', 'III': 'z'})]),
                    dict(problem_id='2', title='Pendel', points=11.5, context='Ein Pendel.', parts=[
                        part('2a', 3, [step(2, 'given'), step(1, 'given')]),
                        part('2b', 4, [step(1, 'generated'), step(3, 'generated')], depends_on=['2a', '2c']),
                        part('2c', 3, [step(1, 'given'), step(2, 'generated')]),
                        part('2d', 1, [step(0.5, 'generated'), step(0.5, 'generated')]),
                        part('2e', 0.5, [step(0.5, 'generated')])])])


class PrepareFromDatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        pdf = self.root / 'data/raw/vmp/PhysikI/abc123.pdf'
        pdf.parent.mkdir(parents=True)
        with pymupdf.open() as doc:
            doc.new_page().insert_text((72, 72), 'Exam page')
            doc.save(pdf)
        (self.root / 'data/raw/vmp/PhysikI/abc123.solution.pdf').write_bytes(pdf.read_bytes())
        self.dataset = self.root / 'dataset'
        self.source = self.dataset / 'exams/PhysikI/abc123.json'
        self.source.parent.mkdir(parents=True)
        self.sha = common.digest(pdf)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, value):
        self.source.write_text(json.dumps(value), encoding='utf-8')

    def test_reference_keeps_given_steps_and_marks_targets(self):
        self.write(exam(self.sha))
        self.assertEqual(publish('PhysikI/abc123', self.dataset, root=self.root)['status'], 'published')
        path = common.prepared_path(self.root, 'PhysikI/abc123')
        data = json.loads(path.read_text(encoding='utf-8'))
        common.validate_prepared(data, exam_id='PhysikI/abc123')
        entries = {a['question_id']: a for a in data['answers']}
        self.assertEqual((entries['1.1']['answer'], entries['1.2']['answer']), ('a,c', 'iii'))
        self.assertIn('(c) z', entries['1.1']['question'])
        self.assertEqual([s['points'] for s in entries['2a']['partial_credit']], [2, 1])
        self.assertEqual(entries['2a']['grading_notes'], '')
        self.assertEqual((entries['2b']['partial_credit'], entries['2b']['grading_notes']), ([], NOTE_GENERATED))
        self.assertEqual(entries['2b']['dependencies'], ['2a'])  # 2c is not earlier
        self.assertEqual(entries['2c']['grading_notes'], NOTE_MIXED)
        self.assertEqual((entries['2d']['grading_notes'], entries['2e']['grading_notes']), ('', ''))  # 0 or full marks
        self.assertEqual(entries['2a']['problem_id'], '2')
        self.assertTrue(entries['2a']['question'].startswith('Problem 2: Pendel\n\nEin Pendel.'))
        self.assertEqual([t['question_id'] for t in targets(data)], ['2b', '2c'])
        provenance = json.loads(path.with_name('provenance.json').read_text(encoding='utf-8'))
        self.assertEqual(provenance['renders']['exam'], common.verify_render(self.root / 'data/items/PhysikI/abc123', 'exam'))
        self.assertEqual(provenance['answers_sha256'], common.digest(path))
        self.assertEqual(common.read_manifest(self.root / 'data/prepared_solutions/benchmark_exams.txt'), ['PhysikI/abc123'])
        self.assertEqual(publish('PhysikI/abc123', self.dataset, root=self.root)['status'], 'unchanged')

    def test_choice_exams_are_skipped_and_pdf_must_match(self):
        self.write(exam(self.sha, selection_rule='two of three'))
        self.assertEqual(publish('PhysikI/abc123', self.dataset, root=self.root)['status'], 'skipped')
        self.write(exam('0' * 64))
        with self.assertRaises(ValueError):
            publish('PhysikI/abc123', self.dataset, root=self.root)


if __name__ == '__main__':
    unittest.main()
