"""Reviewed image-capable model IDs; intersect with the live catalogue before use.

Sources: docs.cscs.ch/services/inference/api/, the Qwen/Gemma/Mistral model
cards, and docs.z.ai/guides/vlm/glm-5.3-flash. Listed capability does not imply
current availability. Add new deployments explicitly after reviewing modalities.
"""
from dataclasses import asdict, dataclass
import math

from swissai import client

DEFAULT_MODEL = "RCP-AIaaS/zai-org/GLM-5.3-Flash"
MULTIMODAL_MODELS = {
    DEFAULT_MODEL: "glm_effort",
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
}


def require_multimodal(model: str) -> None:
    if model not in MULTIMODAL_MODELS:
        raise ValueError(f"Model is not in the reviewed multimodal registry: {model}")


def available_models() -> list[str]:
    with client().with_options(timeout=30, max_retries=0) as c:
        available = {model.id for model in c.models.list().data}
    return sorted(available.intersection(MULTIMODAL_MODELS))


@dataclass(frozen=True)
class Settings:
    max_tokens: int = 65536
    temperature: float = 0.0
    reasoning_effort: str = "default"
    timeout: float = 180
    max_seconds: float = 900
    thinking: str = "auto"

    def __post_init__(self):
        if self.max_tokens <= 0 or any(not math.isfinite(v) or v <= 0 for v in (self.timeout, self.max_seconds)):
            raise ValueError("Token and time budgets must be positive and finite")
        if not math.isfinite(self.temperature) or not 0 <= self.temperature <= 2:
            raise ValueError("Temperature must be between 0 and 2")
        if self.reasoning_effort not in {"default", "low", "medium", "high", "max", "xhigh"}:
            raise ValueError("Unknown reasoning effort")
        if self.thinking not in {"auto", "on", "off"}:
            raise ValueError("Thinking must be auto, on, or off")

    def request_options(self, model: str) -> dict:
        require_multimodal(model)
        result = {"max_tokens": self.max_tokens, "temperature": self.temperature}
        kind = MULTIMODAL_MODELS[model]
        effort = self.reasoning_effort
        template = {}
        if kind == "glm_effort":
            if self.thinking == "off":
                raise ValueError("GLM 5.3 Flash is thinking-only")
            if effort not in {"default", "low", "high", "max"}:
                raise ValueError("GLM effort must be low, high, or max")
            template["reasoning_effort"] = "high" if effort == "default" else effort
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
        kind = MULTIMODAL_MODELS[model]
        effective = "provider_default"
        if kind == "glm_effort":
            effective = options["extra_body"]["chat_template_kwargs"]["reasoning_effort"]
        elif kind == "qwen_effort":
            effective = "off" if self.thinking == "off" else (
                "provider_default" if self.reasoning_effort == "default" else self.reasoning_effort)
        elif kind == "thinking_only":
            effective = "on"
        elif kind == "toggle":
            effective = self.thinking if self.thinking != "auto" else "provider_default"
        return {**asdict(self), "effective_reasoning": effective, "request_options": options}


def add_generation_args(parser) -> None:
    parser.add_argument("--max-tokens", type=int, default=Settings().max_tokens)
    parser.add_argument("--thinking", choices=["auto", "on", "off"], default="auto",
                        help="Thinking toggle; auto preserves the deployment default")
    parser.add_argument("--reasoning-effort", choices=["default", "low", "medium", "high", "max", "xhigh"],
                        default="default", help="GLM: low/high/max (default high); Qwen 3.8: low/medium/xhigh; other models: default")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--max-seconds", type=float, default=900)


def settings_from_args(args) -> Settings:
    return Settings(**{key: getattr(args, key) for key in Settings.__dataclass_fields__})
