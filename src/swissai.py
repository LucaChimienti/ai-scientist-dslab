"""Thin client for the Swiss AI Research Platform (OpenAI-compatible).

- Key and base URL come from .env (SWISSAI_API_KEY, SWISSAI_BASE_URL); the key is never logged.
- All models here are OPEN-WEIGHT models served in Switzerland: solutions and rubrics may be sent.
"""
from __future__ import annotations

import base64
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

MODELS = {
    # role -> model id on the endpoint (checked 2026-10-17 with src/swissai_check.py)
    "vision": "CSCS-Inference/google/gemma-4-31B-it",          # page transcription (multimodal)
    "structure": "CSCS-Inference/zai-org/GLM-5.3",             # text -> structured items
    "structure_alt": "RCP-AIaaS/Qwen/Qwen3.5-397B-A17B",        # fallback / second opinion
}


@dataclass
class Reply:
    text: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    seconds: float
    reasoning: str | None = None
    finish_reason: str | None = None


def client(timeout: float = 600) -> OpenAI:
    key = os.getenv("SWISSAI_API_KEY", "").strip().strip('"').strip("'")
    base = os.getenv("SWISSAI_BASE_URL", "https://api.swissai.svc.cscs.ch/v1").strip().strip('"').rstrip("/")
    if not key:
        raise SystemExit("SWISSAI_API_KEY missing in .env")
    return OpenAI(api_key=key, base_url=base, timeout=timeout, max_retries=0)


def image_part(png_bytes: bytes) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png_bytes).decode()}}


_RATE_LOCK = threading.Lock()
_RECENT: deque[float] = deque()
_COOLDOWN_UNTIL = 0.0  # set on HTTP 429: every thread waits until the server's retry-after has passed
REQUESTS_PER_MINUTE = int(os.getenv("SWISSAI_RPM", "14"))  # endpoint limit observed: 15/min


def _throttle() -> None:
    """Process-wide token bucket: at most REQUESTS_PER_MINUTE request starts per rolling minute."""
    while True:
        with _RATE_LOCK:
            now = time.monotonic()
            if now < _COOLDOWN_UNTIL:
                wait = _COOLDOWN_UNTIL - now
                _RATE_LOCK.release()
                try:
                    time.sleep(wait)
                finally:
                    _RATE_LOCK.acquire()
                continue
            while _RECENT and now - _RECENT[0] > 60:
                _RECENT.popleft()
            if len(_RECENT) < REQUESTS_PER_MINUTE:
                _RECENT.append(now)
                return
            wait = 60 - (now - _RECENT[0]) + 0.5
        time.sleep(wait)


def _retry_after(exc: Exception) -> float | None:
    m = re.search(r"[Rr]etry after (\d+)", str(exc))
    return float(m.group(1)) + 1 if m else None


def chat(model: str, messages: list[dict], *, max_tokens: int = 8000, temperature: float = 0.0,
         response_format: dict | None = None, retries: int = 6, thinking: bool | None = None,
         extra_body: dict | None = None, timeout: float = 600, allow_empty: bool = False) -> Reply:
    """One chat completion with throttling and retry. Raises on empty content (e.g. thinking budget exhausted)
    unless allow_empty=True, in which case the Reply has text "" and finish_reason set (callers record it).

    thinking=False disables hidden reasoning on models that support the vLLM chat-template switch
    (GLM, Qwen); without it, GLM 5.3 spends the whole max_tokens budget on reasoning.
    """
    c = client(timeout)
    last: Exception | None = None
    global _COOLDOWN_UNTIL
    attempt = rate_limited = 0
    while attempt < retries:
        _throttle()
        t0 = time.monotonic()
        try:
            kw = dict(model=model, messages=messages, max_tokens=max_tokens, temperature=temperature)
            if response_format:
                kw["response_format"] = response_format
            body = dict(extra_body or {})
            if thinking is not None:
                body.setdefault("chat_template_kwargs", {})["enable_thinking"] = thinking
            if body:
                kw["extra_body"] = body
            r = c.chat.completions.create(**kw)
            msg = r.choices[0].message
            text = msg.content or ""
            reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
            if not text.strip() and not allow_empty:
                raise RuntimeError(f"empty content from {model} (finish_reason={r.choices[0].finish_reason}); "
                                   f"raise max_tokens? reasoning chars={len(reasoning or '')}")
            u = r.usage
            return Reply(text, r.model, getattr(u, "prompt_tokens", None), getattr(u, "completion_tokens", None),
                         round(time.monotonic() - t0, 1), reasoning, r.choices[0].finish_reason)
        except Exception as exc:  # network, 5xx, rate limit, empty content
            last = exc
            if "429" in str(exc) and rate_limited < 60:  # rate limit: does not use up a retry; all threads pause
                rate_limited += 1
                print(f"    rate-limited (429), pausing all requests")
                wait = _retry_after(exc) or 30
                with _RATE_LOCK:
                    _COOLDOWN_UNTIL = max(_COOLDOWN_UNTIL, time.monotonic() + wait)
                time.sleep(wait)
                continue
            attempt += 1
            wait = _retry_after(exc) or 5 * attempt
            print(f"    retry {attempt}/{retries} after error: {type(exc).__name__}: {str(exc)[:120]} (sleep {wait}s)")
            time.sleep(wait)
    raise RuntimeError(f"chat failed after {retries} attempts: {last}")
