"""Offline checks for model-specific API controls and reproducibility metadata."""
import argparse
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from baseline_multimodal_harness.models import Settings, add_generation_args, settings_from_args
from baseline_multimodal_harness.baseline_png_harness import split_answer_content, use_json_response_format

GLM = 'RCP-AIaaS/zai-org/GLM-5.3-Flash'
QWEN = 'SwissAI-Research/Qwen/Qwen3.8-27B'
KIMI = 'CSCS-Inference/moonshotai/Kimi-K2.7-Code'
GEMMA = 'CSCS-Inference/google/gemma-4-31B-it'
APERTUS = 'CSCS-Inference/swiss-ai/Apertus-v1.5-70B'


class ThinkingModesTests(unittest.TestCase):
    def test_glm_retains_high_default_and_supports_all_efforts(self):
        self.assertEqual(Settings().request_options(GLM)['extra_body'],
                         {'chat_template_kwargs': {'reasoning_effort': 'high'}})
        for effort in ('low', 'high', 'max'):
            with self.subTest(effort=effort):
                self.assertEqual(Settings(reasoning_effort=effort).record(GLM)['effective_reasoning'], effort)

    def test_kimi_k31_effort_levels_and_unchanged_default(self):
        k31 = 'RCP-AIaaS/moonshotai/Kimi-K3.1-Pro'
        self.assertNotIn('reasoning_effort', Settings().request_options(k31))  # judge requests unchanged
        self.assertEqual(Settings().record(k31)['effective_reasoning'], 'provider_default')
        for effort in ('low', 'high', 'max'):
            with self.subTest(effort=effort):
                self.assertEqual(Settings(reasoning_effort=effort).request_options(k31)['reasoning_effort'], effort)
                self.assertEqual(Settings(reasoning_effort=effort).record(k31)['effective_reasoning'], effort)
        self.assertEqual(Settings(thinking='off').request_options(k31)['reasoning_effort'], 'none')
        for effort in ('medium', 'xhigh'):
            with self.subTest(effort=effort), self.assertRaises(ValueError):
                Settings(reasoning_effort=effort).request_options(k31)
        from baseline_multimodal_harness.models import lower_effort
        self.assertEqual(lower_effort(k31, Settings(reasoning_effort='high')).reasoning_effort, 'low')

    def test_qwen_uses_top_level_effort_and_template_toggle(self):
        for effort in ('low', 'medium', 'xhigh'):
            with self.subTest(effort=effort):
                options = Settings(thinking='on', reasoning_effort=effort).request_options(QWEN)
                self.assertEqual(options['reasoning_effort'], effort)
                self.assertEqual(options['extra_body'], {'chat_template_kwargs': {'enable_thinking': True}})
        options = Settings(thinking='off').request_options(QWEN)
        self.assertNotIn('reasoning_effort', options)
        self.assertEqual(options['extra_body'], {'chat_template_kwargs': {'enable_thinking': False}})

    def test_binary_modes_and_apertus_deployments(self):
        for model in (GEMMA, APERTUS, APERTUS + '-thinking'):
            for thinking in ('on', 'off'):
                with self.subTest(model=model, thinking=thinking):
                    record = Settings(thinking=thinking).record(model)
                    self.assertEqual(record['request_options']['extra_body'],
                                     {'chat_template_kwargs': {'enable_thinking': thinking == 'on'}})
                    self.assertEqual(record['effective_reasoning'], thinking)

    def test_defaults_do_not_override_other_deployments(self):
        for model in (QWEN, KIMI, GEMMA, APERTUS, APERTUS + '-thinking'):
            self.assertEqual(Settings().request_options(model), {'max_tokens': 65536, 'temperature': 0.0})
        self.assertEqual(Settings(thinking='on').record(KIMI)['effective_reasoning'], 'on')

    def test_unsupported_combinations_fail_instead_of_silently_ignoring(self):
        cases = [(GLM, {'thinking': 'off'}), (KIMI, {'thinking': 'off'}),
                 (GLM, {'reasoning_effort': 'xhigh'}), (QWEN, {'reasoning_effort': 'high'}),
                 (QWEN, {'thinking': 'off', 'reasoning_effort': 'low'}),
                 (GEMMA, {'reasoning_effort': 'high'}), (APERTUS, {'reasoning_effort': 'low'}),
                 (KIMI, {'reasoning_effort': 'max'})]
        for model, kwargs in cases:
            with self.subTest(model=model, kwargs=kwargs), self.assertRaises(ValueError):
                Settings(**kwargs).request_options(model)

    def test_cli_modes_are_recorded_for_resume_comparison(self):
        parser = argparse.ArgumentParser()
        add_generation_args(parser)
        settings = settings_from_args(parser.parse_args(['--thinking', 'on', '--reasoning-effort', 'xhigh']))
        record = settings.record(QWEN)
        self.assertEqual(record['thinking'], 'on')
        self.assertEqual(record['effective_reasoning'], 'xhigh')
        self.assertNotEqual(record, Settings(thinking='on', reasoning_effort='low').record(QWEN))
        self.assertNotEqual(record, Settings(thinking='off').record(QWEN))


class ApertusOutputTests(unittest.TestCase):
    def test_json_constraints_do_not_suppress_thinking(self):
        self.assertFalse(use_json_response_format(APERTUS, Settings(thinking='on')))
        self.assertFalse(use_json_response_format(APERTUS + '-thinking', Settings()))
        self.assertTrue(use_json_response_format(APERTUS, Settings(thinking='off')))
        self.assertTrue(use_json_response_format(APERTUS, Settings()))
        self.assertTrue(use_json_response_format(GEMMA, Settings(thinking='on')))

    def test_inline_reasoning_cannot_be_mistaken_for_answer(self):
        answer, thought = split_answer_content(
            '<|inner_prefix|>Consider {"wrong": 1}<|inner_suffix|>\n```json\n{"answers": []}\n```', APERTUS)
        self.assertEqual(answer, '{"answers": []}')
        self.assertEqual(thought, 'Consider {"wrong": 1}')

    def test_unfinished_reasoning_is_rejected(self):
        with self.assertRaises(ValueError):
            split_answer_content('<|inner_prefix|>{"answers": []}', APERTUS)

    def test_plain_json_is_preserved(self):
        for model in (APERTUS, QWEN, GLM, GEMMA, KIMI):
            self.assertEqual(split_answer_content(' {"answers": []} ', model), ('{"answers": []}', ''))


if __name__ == '__main__':
    unittest.main()


class DeepSeekEffortTests(unittest.TestCase):
    MODEL = 'RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017'

    def test_named_levels_are_sent_as_vllm_integers(self):
        for name, value in (('low', 25), ('high', 50), ('xhigh', 75), ('max', 100)):
            with self.subTest(name=name):
                options = Settings(reasoning_effort=name).request_options(self.MODEL)
                self.assertEqual(options['extra_body'], {'chat_template_kwargs': {'reasoning_effort': value}})
                self.assertEqual(Settings(reasoning_effort=name).record(self.MODEL)['effective_reasoning'], f'{name} ({value})')
        self.assertNotIn('extra_body', Settings().request_options(self.MODEL))
        self.assertEqual(Settings(thinking='off').request_options(self.MODEL)['extra_body'],
                         {'chat_template_kwargs': {'thinking': False}})
        for kwargs in ({'reasoning_effort': 'medium'}, {'thinking': 'off', 'reasoning_effort': 'xhigh'}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Settings(**kwargs).request_options(self.MODEL)

    def test_integer_effort_for_deepseek_only(self):
        options = Settings(reasoning_effort='10').request_options(self.MODEL)
        self.assertEqual(options['extra_body'], {'chat_template_kwargs': {'reasoning_effort': 10}})
        self.assertEqual(Settings(reasoning_effort='10').record(self.MODEL)['effective_reasoning'], '10 (10)')
        for model in (GLM, QWEN, GEMMA):
            with self.subTest(model=model), self.assertRaises(ValueError):
                Settings(reasoning_effort='10').request_options(model)
        with self.assertRaises(ValueError):
            Settings(reasoning_effort='101')
