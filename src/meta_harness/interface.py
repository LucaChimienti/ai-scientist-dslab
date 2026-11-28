"""What a harness gets: solve(problem, model, tools) -> answers.

- problem: the question side of one problem, exactly what text mode shows (problem_id, title, context,
  figure_descriptions, parts with question_id/type/max_points/question/options). Never solution or rubric.
- model: the target model behind a per-problem budget (BUDGET). model.chat(messages, temperature=None,
  max_tokens=None, json=False) -> the reply text (inline reasoning and Markdown fences removed). Only this
  one model is reachable. Rate limits and server errors are retried inside chat() and cost no budget; a
  failed or cut-off call raises ModelCallError, an exhausted budget raises BudgetExceeded.
- tools: python(code) runs code in a separate process (sandbox.py); parse_json(text); validate(answers)
  -> None or the reason it would be rejected; default_prompt() (the baseline text-mode prompt);
  problem_text(); answer_format() (the required JSON format with this problem's IDs).
Every call and tool run is logged in the problem's folder; those logs are the traces the proposer reads.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import threading
import time
from typing import Callable

from jsonschema import ValidationError

from baseline_multimodal_harness import per_problem
from baseline_multimodal_harness.baseline_png_harness import split_answer_content, use_json_response_format
from baseline_multimodal_harness.batch_common import save_json as write_json  # atomic, creates folders
from baseline_multimodal_harness.models import Settings
from baseline_multimodal_harness.recovery import parse_json_response
from meta_harness import sandbox

BUDGET = {"calls": 8, "tokens": 200_000, "model_seconds": 900, "python_runs": 20}
PROBLEM_FIELDS = ("problem_id", "title", "context", "figure_descriptions")
PART_FIELDS = ("question_id", "type", "max_points", "question", "options")
MAX_REASONING_LOG = 50_000  # characters of reasoning kept per call in the trace


class BudgetExceeded(Exception):
    """The problem's call, token, time or tool budget is used up."""


class ModelCallError(Exception):
    """A model call failed: kind is 'time_limit', 'incomplete' (cut at max_tokens), 'transient' or 'error'."""

    def __init__(self, kind: str, error_type: str):
        super().__init__(f"{kind}: {error_type}")
        self.kind, self.error_type = kind, error_type


def problem_view(problem: dict) -> dict:
    """A fresh copy of the question side only (allow-listed fields)."""
    view = {k: copy.deepcopy(problem.get(k)) for k in PROBLEM_FIELDS}
    view["context"] = view["context"] or ""
    view["figure_descriptions"] = list(view["figure_descriptions"] or [])
    view["parts"] = [{k: copy.deepcopy(part.get(k)) for k in PART_FIELDS} for part in problem["parts"]]
    for part in view["parts"]:
        part["options"] = dict(part["options"] or {})
    return view


def endpoint_backend(model: str, settings: Settings) -> Callable[..., dict]:
    """One streaming chat request to the endpoint (as baseline_png_harness.run_pngs sends it)."""
    from swissai import client

    def call(messages: list[dict], *, temperature: float, max_tokens: int, json_mode: bool, max_seconds: float) -> dict:
        request = dict(model=model, messages=messages,
                       **{**settings.request_options(model), "temperature": temperature, "max_tokens": max_tokens},
                       stream=True, stream_options={"include_usage": True})
        if json_mode and use_json_response_format(model, settings):
            request["response_format"] = {"type": "json_object"}
        text, reasoning, usage, finish = [], [], None, None
        started = time.monotonic()
        with client().with_options(timeout=settings.timeout, max_retries=0) as c:
            with c.chat.completions.create(**request) as stream:
                for chunk in stream:
                    if time.monotonic() - started > max_seconds:
                        raise TimeoutError("Time budget exceeded")
                    if chunk.usage:
                        usage = chunk.usage.model_dump()
                    for choice in chunk.choices:
                        text.append(choice.delta.content or "")
                        reasoning.append(getattr(choice.delta, "reasoning_content", None)
                                         or getattr(choice.delta, "reasoning", None) or "")
                        finish = choice.finish_reason or finish
        return {"text": "".join(text), "reasoning": "".join(reasoning), "usage": usage, "finish_reason": finish}
    return call


class Model:
    """The target model with a budget. Thread-safe; budget is reserved before each call."""

    def __init__(self, model_id: str, settings: Settings, log_dir: Path, *, backend=None,
                 budget: dict = BUDGET, sleep=time.sleep):
        self._id, self._settings, self._log = model_id, settings, Path(log_dir)
        self._backend = backend or endpoint_backend(model_id, settings)
        self._budget, self._sleep = dict(budget), sleep
        self._lock = threading.Lock()
        self._closed = False
        self.used = {"calls": 0, "tokens": 0, "model_seconds": 0.0}

    def close(self) -> None:
        self._closed = True

    @property
    def calls_left(self) -> int:
        return self._budget["calls"] - self.used["calls"]

    @property
    def tokens_left(self) -> int:
        return self._budget["tokens"] - self.used["tokens"]

    @property
    def seconds_left(self) -> float:
        return self._budget["model_seconds"] - self.used["model_seconds"]

    def _messages(self, messages) -> list[dict]:
        if isinstance(messages, str):
            return [{"role": "user", "content": messages}]
        if not isinstance(messages, list) or not messages:
            raise TypeError("messages must be a string or a non-empty list of {role, content} dicts")
        out = []
        for m in messages:
            if not isinstance(m, dict) or m.get("role") not in {"system", "user", "assistant"} \
                    or not isinstance(m.get("content"), str):
                raise TypeError("each message needs role system/user/assistant and string content")
            out.append({"role": m["role"], "content": m["content"]})
        return out

    def chat(self, messages, *, temperature: float | None = None, max_tokens: int | None = None,
             json: bool = False) -> str:
        messages = self._messages(messages)
        temperature = self._settings.temperature if temperature is None else float(temperature)
        if not 0 <= temperature <= 1:
            raise ValueError("temperature must be between 0 and 1")
        max_tokens = self._settings.max_tokens if max_tokens is None else int(max_tokens)
        if not 1 <= max_tokens <= self._settings.max_tokens:
            raise ValueError(f"max_tokens must be between 1 and {self._settings.max_tokens}")
        with self._lock:
            if self._closed:
                raise BudgetExceeded("problem time is over")
            if self.calls_left <= 0 or self.tokens_left <= 0 or self.seconds_left < 5:
                raise BudgetExceeded(f"budget used up: {self.used}")
            self.used["calls"] += 1
            number = self.used["calls"]
            max_seconds = min(self._settings.max_seconds, self.seconds_left)
        record = {"call": number, "utc": datetime.now(timezone.utc).isoformat(), "messages": messages,
                  "temperature": temperature, "max_tokens": max_tokens, "json": bool(json)}
        waits, started = list(per_problem.TRANSIENT_WAITS), time.monotonic()
        try:
            while True:
                attempt = time.monotonic()
                try:
                    reply = self._backend(messages, temperature=temperature, max_tokens=max_tokens,
                                          json_mode=bool(json), max_seconds=max_seconds)
                    break
                except Exception as exc:
                    status = getattr(exc, "status_code", None)
                    quick = time.monotonic() - attempt < max_seconds / 2
                    transient = (status is not None and (status == 429 or status >= 500)) or (
                        type(exc).__name__ in {"APIConnectionError", "APITimeoutError", "APIError"} and quick)
                    if transient and waits:  # waiting for the endpoint is not the harness's time
                        self._sleep(round(waits.pop(0) * random.uniform(0.75, 1.25)))
                        continue
                    kind = ("transient" if transient else "time_limit" if isinstance(exc, TimeoutError)
                            or type(exc).__name__ in {"APIConnectionError", "APITimeoutError"} else "error")
                    record.update(status="failed", error_type=type(exc).__name__, kind=kind)
                    raise ModelCallError(kind, type(exc).__name__) from None
                finally:
                    with self._lock:
                        self.used["model_seconds"] = round(self.used["model_seconds"] + time.monotonic() - attempt, 2)
            usage = reply.get("usage") or {}
            tokens = (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0) or (
                sum(len(m["content"]) for m in messages) + len(reply["text"]) + len(reply.get("reasoning") or "")) // 4
            with self._lock:
                self.used["tokens"] += tokens
            text, inline = split_answer_content(reply["text"], self._id) if reply["text"].strip() else ("", "")
            reasoning = (reply.get("reasoning") or "") + inline
            record.update(finish_reason=reply.get("finish_reason"), usage=usage, tokens=tokens,
                          response=text, reasoning_characters=len(reasoning),
                          reasoning=reasoning[:MAX_REASONING_LOG])
            if reply.get("finish_reason") != "stop":
                record.update(status="failed", kind="incomplete", error_type="Incomplete")
                raise ModelCallError("incomplete", f"finish_reason={reply.get('finish_reason')}")
            record["status"] = "completed"
            return text
        except ValueError as exc:  # Apertus reply without its reasoning closing marker
            record.update(status="failed", kind="error", error_type=type(exc).__name__)
            raise ModelCallError("error", type(exc).__name__) from None
        finally:
            record["seconds"] = round(time.monotonic() - started, 2)
            write_json(self._log / "calls" / f"{number:02d}.json", record)


class Tools:
    """Helpers for one problem; python() runs are logged and budgeted."""

    def __init__(self, problem: dict, log_dir: Path, *, budget: dict = BUDGET):
        self._problem, self._log, self._budget = problem, Path(log_dir), dict(budget)
        self._lock = threading.Lock()
        self._validate = per_problem.problem_validator(problem)
        self.python_runs = 0

    def python(self, code: str, timeout: float = 30) -> dict:
        with self._lock:
            if self.python_runs >= self._budget["python_runs"]:
                raise BudgetExceeded("python runs used up")
            self.python_runs += 1
            number = self.python_runs
        result = sandbox.run(code, timeout)
        write_json(self._log / "tools" / f"{number:02d}.json", {"code": code, **result})
        return result

    @staticmethod
    def parse_json(text: str):
        """JSON from a model reply (Markdown fences removed, invalid backslash escapes repaired); ValueError if none."""
        if not isinstance(text, str):
            raise ValueError("expected text")
        body = text.strip()
        if body.startswith("```"):
            body = body.split("\n", 1)[1] if "\n" in body else ""
            body = body.rstrip().removesuffix("```").strip()
        try:
            return parse_json_response(body)[0]
        except json.JSONDecodeError:
            start, end = body.find("{"), body.rfind("}")
            if 0 <= start < end:
                try:
                    return parse_json_response(body[start:end + 1])[0]
                except json.JSONDecodeError:
                    pass
            raise ValueError("no valid JSON object in the reply") from None

    def validate(self, value) -> str | None:
        """None if the runner would accept these answers, else the reason (a list is taken as the answers)."""
        value = {"answers": copy.deepcopy(value)} if isinstance(value, list) else copy.deepcopy(value)
        try:
            self._validate(value)
            return None
        except (ValueError, ValidationError, TypeError, KeyError) as exc:
            return getattr(exc, "message", None) or str(exc) or type(exc).__name__

    def default_prompt(self) -> str:
        return per_problem.problem_prompt(self._problem, "text")

    def problem_text(self) -> str:
        return per_problem.problem_text(self._problem)

    def answer_format(self) -> str:
        parts = "\n".join(f'- "{p["question_id"]}": {p["type"]}, {p["max_points"]:g} points' for p in self._problem["parts"])
        return per_problem.INSTRUCTIONS.replace("{parts}", parts)


def accept(problem: dict, value) -> dict:
    """The runner's check of a harness result: {"answers": [...]} normalised, or ValueError."""
    value = {"answers": value} if isinstance(value, list) else value
    if not isinstance(value, dict):
        raise ValueError(f"solve() returned {type(value).__name__}, expected a dict or list")
    value = copy.deepcopy(value)
    try:
        per_problem.problem_validator(problem)(value)
    except ValidationError as exc:
        raise ValueError(f"answers invalid: {exc.message}") from None
    return value
