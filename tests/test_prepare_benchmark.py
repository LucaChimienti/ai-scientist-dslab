"""prepare_benchmark: only successful transcriptions get rubrics; the summary marks readiness."""
import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from baseline_multimodal_harness import prepare_benchmark as pb
from baseline_multimodal_harness.models import RUBRIC_MODELS


class PrepareBenchmarkTests(unittest.TestCase):
    def test_only_transcribed_exams_get_rubrics(self):
        batch = {'batch_id': 'b', 'exams': [{'exam_id': 'A/ok', 'status': 'prepared'},
                                            {'exam_id': 'A/bad', 'status': 'failed', 'error_type': 'ValueError',
                                             'human_review_required': True}]}
        derived = []
        def fake_derive(exam, model, settings, **kw):
            derived.append((exam, model, settings.reasoning_effort, kw['fallback_effort']))
            return {'status': 'derived', 'effective_reasoning': settings.reasoning_effort}
        with patch.object(pb, 'prepare_batch', return_value=batch), patch.object(pb, 'derive', side_effect=fake_derive), \
                patch.object(pb, 'available_models', return_value=list(RUBRIC_MODELS)), \
                patch.object(pb.common, 'save_json'), contextlib.redirect_stdout(io.StringIO()):
            summary = pb.run(['A/ok', 'A/bad'])
        self.assertEqual({d[0] for d in derived}, {'A/ok'})
        self.assertEqual({(d[2], d[3]) for d in derived}, {('50', '5'), ('high', 'low'), ('default', None)})  # DeepSeek, GLM 5.3, Kimi
        self.assertEqual(summary['ready'], ['A/ok'])
        self.assertEqual(summary['needs_human_review'], ['A/bad'])
        self.assertEqual(summary['exams'][1]['rubrics'], {})
