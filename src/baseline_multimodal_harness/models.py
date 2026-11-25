"""Reviewed image-capable model IDs; intersect with the live catalogue before use.

Sources: docs.cscs.ch/services/inference/api/, the Qwen/Gemma/Mistral model
cards, and docs.z.ai/guides/vlm/glm-5.3-flash. Listed capability does not imply
current availability. Add new deployments explicitly after reviewing modalities.
"""
from dataclasses import asdict, dataclass, replace
import math

from swissai import client

DEFAULT_MODEL = "RCP-AIaaS/zai-org/GLM-5.3-Flash"
DEEPSEEK = "RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017"
GLM53 = "CSCS-Inference/zai-org/GLM-5.3"
GPT_OSS = "RCP-AIaaS/openai/gpt-oss-120b"
KIMI = "RCP-AIaaS/moonshotai/Kimi-K3.1-Pro"
# Transcription as in harness v2 (d05cb56): GLM 5.3 Flash, effort high (= "default"), temperature 0.
# DeepSeek (any effort) did not fit the ~900 s endpoint limit for whole-exam transcription.
TRANSCRIPTION_MODEL = DEFAULT_MODEL
# Rubric derivation and judging: each model derives its own rubric and grades with it.
# gpt-oss-120b added as third judge 2026-11-15 (Luca), for dataset v2 and the judge-bias study.
# 2026-11-22 (Joan): third judge is Kimi K3.1 Pro instead of gpt-oss-120b. In the judge study on the
# validation set (9 judges, shared Kimi rubric) gpt-oss was the strictest outlier (-7.9 points against the
# judges' median, r 0.91) while Kimi sat at the median (-0.1, r 0.98) and derived valid rubrics for all
# 12 exams. Kimi uses its judge-study settings (STUDY_JUDGE_SETTINGS) for derivation and grading.
RUBRIC_MODELS = (DEEPSEEK, GLM53, KIMI)
MULTIMODAL_MODELS = {
    DEFAULT_MODEL: "glm_effort",
    # Probed 2026-11-06: reads images; thinking on at effort 50 by default (vLLM recipe);
    # chat_template_kwargs reasoning_effort 1-100 changes reasoning length; thinking=false disables it.
    DEEPSEEK: "deepseek_effort",
    "SwissAI-Research/Qwen/Qwen3.8-27B": "qwen_effort",
    "RCP-AIaaS/Qwen/Qwen3.5-397B-A17B": "provider_default",
    "RCP-AIaaS/Qwen/Qwen3.6-35B-A3B": "provider_default",
    "CSCS-Inference/moonshotai/Kimi-K2.7-Code": "thinking_only",
    "CSCS-Inference/google/gemma-4-31B-it": "toggle",
    "SwissAI-Research/google/gemma-4-E4B-it": "provider_default",
    "RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506": "provider_default",
    **{f"CSCS-Inference/swiss-ai/Apertus-v1.5-{size}{suffix}": "toggle"
       for size in ("8B", "70B") for suffix in ("", "-thinking")},
    **{f"RCP-AIaaS/swiss-ai/Apertus-v1.5-{size}": "toggle" for size in ("8B", "70B")},
    # Probed 2026-11-20 (judge study): thinks by default (reasoning_content on a one-line prompt), accepts
    # max_tokens 65536 and json_object output; thinking toggle not reviewed, so the deployment default is kept.
    # Probed 2026-11-22: reads page images (PhysikI/29s6rtuc p2 transcribed verbatim, 2090 image tokens);
    # moved from TEXT_ONLY_MODELS for the v2 pages benchmark.
    # Probed 2026-11-22: top-level reasoning_effort accepts none (0 reasoning tokens), low, high and max;
    # medium returns HTTP 500 ("supported values are high, low, max"), minimal and xhigh HTTP 400. The
    # deployment default reasoned as long as high/max on a short problem. "default" sends nothing, so the
    # judge requests (STUDY_JUDGE_SETTINGS, deployment default) are unchanged.
    KIMI: "kimi_effort",
}
# Text input only (HTTP 400 "not a multimodal model" on images, or images ignored). The three below
# were added 2026-11-07 with the controls the v0 text runner (src/answer_exams.py) used on them.
TEXT_ONLY_MODELS = {
    GLM53: "glm_effort",
    "CSCS-Inference/zai-org/GLM-5.2": "toggle",
    "CSCS-Inference/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16": "toggle",
    GPT_OSS: "openai_effort",  # accepts images but ignores them
}
MODEL_KINDS = {**MULTIMODAL_MODELS, **TEXT_ONLY_MODELS}

# Judge study (2026-11-20): nine judges each derive their own rubric and grade the validation set.
# The first three are the benchmark judges of 2026-11-15 with their own settings; the six
# others use temperature 0 (Gemma, Mistral and Apertus 1.0, see below), thinking on where it can be switched, default effort, and the same settings
# for derivation and grading. Probe 2026-11-20: all accept max_tokens 65536; Apertus 70B thinking
# returned no reasoning on a one-line prompt (as on exam problems, 2026-11-18), Apertus 8B thinking,
# Gemma 4 (enable_thinking) and Qwen 3.8 (enable_thinking) did reason; Mistral has no thinking.
STUDY_JUDGE_SETTINGS = {
    # Thinking deployments (their default is thinking). 2026-11-21 (user): rerun at temperature 1.0 with
    # 5 correction rounds (derive_rubrics.py --corrections 5); at temperature 0 with 2 rounds only the
    # exam without derivation targets got a rubric. Temperature-0 grades: grades/judge_study_v1_<judge>_temp0/.
    "CSCS-Inference/swiss-ai/Apertus-v1.5-70B-thinking": {"temperature": 1.0},
    "CSCS-Inference/swiss-ai/Apertus-v1.5-8B-thinking": {"temperature": 1.0},
    # 2026-11-21 (user): rerun at temperature 1.0 for derivation and grading, as Gemma (4 of 12 rubrics had
    # failed at 0). Its temperature-0 grades are kept under grades/judge_study_v1_mistral_temp0/.
    "RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506": {"temperature": 1.0},
    # 2026-11-21: at temperature 0 all 8 failed derivations looped in the reasoning ("a. a. a. ...") until
    # the ~300 s CSCS stream cut-off; rerun at temperature 1.0 (Google's recommended value) for derivation
    # and grading. Its temperature-0 grades are kept under grades/judge_study_v1_gemma_temp0/.
    "CSCS-Inference/google/gemma-4-31B-it": {"thinking": "on", "temperature": 1.0},
    "SwissAI-Research/Qwen/Qwen3.8-27B": {"thinking": "on"},
    "RCP-AIaaS/moonshotai/Kimi-K3.1-Pro": {},
}
JUDGE_STUDY_MODELS = (DEEPSEEK, GLM53, GPT_OSS, *STUDY_JUDGE_SETTINGS)  # the nine judges of the study
# vLLM encoder levels for DeepSeek V4.1 (the DeepSeek API maps names differently); sent as integers.
DEEPSEEK_EFFORT = {"low": 25, "high": 50, "xhigh": 75, "max": 100}


def require_multimodal(model: str) -> None:
    if model not in MULTIMODAL_MODELS:
        raise ValueError(f"Model is not in the reviewed multimodal registry: {model}")


def require_known(model: str) -> None:
    if model not in MODEL_KINDS:
        raise ValueError(f"Model is not in the reviewed model registry: {model}")


def available_models(*, include_text_only: bool = False) -> list[str]:
    with client().with_options(timeout=30, max_retries=0) as c:
        available = {model.id for model in c.models.list().data}
    return sorted(available.intersection(MODEL_KINDS if include_text_only else MULTIMODAL_MODELS))


@dataclass(frozen=True)
class Settings:
    max_tokens: int = 65536
    temperature: float = 0.0
    reasoning_effort: str = "default"
    timeout: float = 180
    max_seconds: float = 900
    thinking: str = "auto"
    top_p: float | None = None  # omitted from requests unless set

    def __post_init__(self):
        if self.max_tokens <= 0 or any(not math.isfinite(v) or v <= 0 for v in (self.timeout, self.max_seconds)):
            raise ValueError("Token and time budgets must be positive and finite")
        if not math.isfinite(self.temperature) or not 0 <= self.temperature <= 2:
            raise ValueError("Temperature must be between 0 and 2")
        if self.top_p is not None and (not math.isfinite(self.top_p) or not 0 < self.top_p <= 1):
            raise ValueError("top_p must be in (0, 1]")
        if self.reasoning_effort not in {"default", "low", "medium", "high", "max", "xhigh"} \
                and not (self.reasoning_effort.isdigit() and 1 <= int(self.reasoning_effort) <= 100):
            raise ValueError("Unknown reasoning effort")
        if self.thinking not in {"auto", "on", "off"}:
            raise ValueError("Thinking must be auto, on, or off")

    def request_options(self, model: str) -> dict:
        require_known(model)
        result = {"max_tokens": self.max_tokens, "temperature": self.temperature}
        if self.top_p is not None:
            result["top_p"] = self.top_p
        kind = MODEL_KINDS[model]
        effort = self.reasoning_effort
        template = {}
        if kind == "glm_effort":
            if self.thinking == "off":
                raise ValueError("GLM 5.3 deployments are thinking-only")
            if effort not in {"default", "low", "high", "max"}:
                raise ValueError("GLM effort must be low, high, or max")
            template["reasoning_effort"] = "high" if effort == "default" else effort
        elif kind == "deepseek_effort":
            if self.thinking == "off":
                if effort != "default":
                    raise ValueError("Reasoning effort cannot be selected with thinking off")
                template["thinking"] = False
            else:
                if effort not in {"default", *DEEPSEEK_EFFORT} and not effort.isdigit():
                    raise ValueError("DeepSeek effort must be low, high, xhigh, max, or an integer 1-100")
                if self.thinking == "on":
                    template["thinking"] = True
                if effort != "default":
                    template["reasoning_effort"] = DEEPSEEK_EFFORT.get(effort) or int(effort)
        elif kind == "openai_effort":
            if self.thinking != "auto":
                raise ValueError(f"{model} has no thinking toggle")
            if effort not in {"default", "low", "medium", "high"}:
                raise ValueError("gpt-oss effort must be low, medium, or high")
            if effort != "default":
                result["reasoning_effort"] = effort
        elif kind == "kimi_effort":
            if effort not in {"default", "low", "high", "max"}:
                raise ValueError("Kimi K3.1 effort must be low, high, or max")
            if self.thinking == "off":
                if effort != "default":
                    raise ValueError("Reasoning effort cannot be selected with thinking off")
                result["reasoning_effort"] = "none"
            elif effort != "default":
                result["reasoning_effort"] = effort
        elif kind == "qwen_effort":
            if effort not in {"default", "low", "medium", "xhigh"}:
                raise ValueError("Qwen 3.8 effort must be low, medium, or xhigh")
            if self.thinking == "off" and effort != "default":
                raise ValueError("Reasoning effort cannot be selected with thinking off")
            if self.thinking != "auto":
                template["enable_thinking"] = self.thinking == "on"
            if effort != "default":
                result["reasoning_effort"] = effort
        else:
            if effort != "default":
                raise ValueError(f"{model} has no selectable reasoning effort levels")
            if kind == "thinking_only":
                if self.thinking == "off":
                    raise ValueError("Kimi K2.7 Code is thinking-only")
            elif kind == "toggle":
                if self.thinking != "auto":
                    template["enable_thinking"] = self.thinking == "on"
            elif self.thinking != "auto":
                raise ValueError(f"Thinking controls have not been reviewed for {model}")
        if template:
            result["extra_body"] = {"chat_template_kwargs": template}
        return result

    def record(self, model: str) -> dict:
        options = self.request_options(model)
        kind = MODEL_KINDS[model]
        effective = "provider_default"
        if kind == "glm_effort":
            effective = options["extra_body"]["chat_template_kwargs"]["reasoning_effort"]
        elif kind == "deepseek_effort":
            effective = "off" if self.thinking == "off" else (
                "provider_default (50)" if self.reasoning_effort == "default"
                else f"{self.reasoning_effort} ({DEEPSEEK_EFFORT.get(self.reasoning_effort) or int(self.reasoning_effort)})")
        elif kind == "openai_effort":
            effective = "provider_default (medium)" if self.reasoning_effort == "default" else self.reasoning_effort
        elif kind == "kimi_effort":
            effective = "off" if self.thinking == "off" else (
                "provider_default" if self.reasoning_effort == "default" else self.reasoning_effort)
        elif kind == "qwen_effort":
            effective = "off" if self.thinking == "off" else (
                "provider_default" if self.reasoning_effort == "default" else self.reasoning_effort)
        elif kind == "thinking_only":
            effective = "on"
        elif kind == "toggle":
            effective = self.thinking if self.thinking != "auto" else "provider_default"
        return {**asdict(self), "effective_reasoning": effective, "request_options": options}


LOW_EFFORT_KINDS = {"glm_effort", "deepseek_effort", "qwen_effort", "openai_effort", "kimi_effort"}


def lower_effort(model: str, settings: "Settings") -> "Settings | None":
    """The same settings at reasoning effort low, for a retry after a time or token limit;
    None when the model has no effort control, thinking is off, or the effort is already low."""
    if MODEL_KINDS[model] not in LOW_EFFORT_KINDS or settings.thinking == "off":
        return None
    effective = settings.record(model)["effective_reasoning"]
    if settings.reasoning_effort == "low" or effective == "low" or (
            settings.reasoning_effort.isdigit() and int(settings.reasoning_effort) <= DEEPSEEK_EFFORT["low"]):
        return None
    return replace(settings, reasoning_effort="low")


def effort_arg(value: str) -> str:
    if value in {"default", "low", "medium", "high", "max", "xhigh"} or (value.isdigit() and 1 <= int(value) <= 100):
        return value
    raise ValueError(value)


def add_generation_args(parser) -> None:
    parser.add_argument("--max-tokens", type=int, default=Settings().max_tokens)
    parser.add_argument("--thinking", choices=["auto", "on", "off"], default="auto",
                        help="Thinking toggle; auto preserves the deployment default")
    parser.add_argument("--reasoning-effort", type=effort_arg, default="default",
                        help="GLM: low/high/max (default high); Qwen 3.8: low/medium/xhigh; "
                             "DeepSeek: low/high/xhigh/max or an integer 1-100; Kimi K3.1 Pro: low/high/max; "
                             "other models: default")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=None, help="Nucleus sampling; omitted from requests by default")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--max-seconds", type=float, default=900)


def settings_from_args(args) -> Settings:
    return Settings(**{key: getattr(args, key) for key in Settings.__dataclass_fields__})
