"""The interface a candidate harness gets, and the logged LLM client behind it.

A candidate is src/meta_harness/candidates/<id>/harness.py with
    META = {"name": ..., "parent": ..., "rationale": ..., "helpers": [model ids]}
    def answer_problem(ctx: Context) -> dict      # {"answers": [{"question_id", "type", "answer"}, ...]}

`ctx` holds only what a student sees: the problem's IDs, types, points and title, the exam's page
images (solution pages removed), and a client (`ctx.call`) that may reach the target model and the
helpers the candidate declares. Every request and reply is written under the problem's folder
(calls/NNN_<label>/ and trace.jsonl), so the proposer can read exactly what happened.
Reference solutions and rubrics never reach a candidate.

Conditions, recorded per problem and aggregated per run:
  target_only       every call went to the model under test, and the dataset text was not used
  helper_assisted   at least one call went to a helper model
  dataset_text      the candidate read the dataset transcription (ctx.dataset_text()), which a vision
                    model wrote; reported separately because the page setup is about reading the pages
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import threading
import time

from jsonschema import ValidationError

from swissai import client, image_part
from baseline_multimodal_harness.baseline_png_harness import split_answer_content, use_json_response_format, write_json
from baseline_multimodal_harness.models import Settings, lower_effort  # noqa: F401  (re-exported for candidates)
from baseline_multimodal_harness.per_problem import TRANSIENT_WAITS, problem_text, problem_validator
from baseline_multimodal_harness.recovery import parse_json_response
from meta_harness import mode

__all__ = ["Context", "Reply", "CallError", "TimeLimit", "BudgetExceeded", "Settings", "lower_effort",
           "parse_json", "configure_limits"]

MAX_CALLS_PER_PROBLEM = 24

# Setup rule for every candidate (user, 2026-11-27): the targets run in thinking mode; a request that hits
# a time limit is sent once more to the target's non-thinking version (same prompt, images and settings,
# thinking off). Recorded as role "target_fallback"; the run stays target_only.
GEMMA = "CSCS-Inference/google/gemma-4-31B-it"
APERTUS_THINKING = "CSCS-Inference/swiss-ai/Apertus-v1.5-70B-thinking"
APERTUS = "CSCS-Inference/swiss-ai/Apertus-v1.5-70B"
MISTRAL = "RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506"
# Held-out models beyond the search (user, 2026-12-11): run at their benchmark-v2 baselines' thinking level.
KIMI = "RCP-AIaaS/moonshotai/Kimi-K3.1-Pro"
GLM_FLASH = "RCP-AIaaS/zai-org/GLM-5.3-Flash"
DEEPSEEK = "RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017"
QWEN = "SwissAI-Research/Qwen/Qwen3.8-27B"
# 2026-12-11 (user): the fallback covers every thinking run whose deployment can switch thinking off.
# GLM 5.3 is thinking-only (no fallback); Apertus 70B and Mistral do not think.
THINKING_OFF = {"thinking": "off", "reasoning_effort": "default"}
THINKING_FALLBACK = {GEMMA: (GEMMA, THINKING_OFF), APERTUS_THINKING: (APERTUS, THINKING_OFF),
                     KIMI: (KIMI, THINKING_OFF), DEEPSEEK: (DEEPSEEK, THINKING_OFF), QWEN: (QWEN, THINKING_OFF)}
# Setup settings per model (user, 2026-11-28: one common harness for all models; 2026-11-30: start every
# model at temperature 1.0). SETUP_DEFAULTS are the starting values: a candidate may change them in
# META["settings"]["default"] or per call. SETUP_FIXED is applied last and cannot be changed by META (a
# call may still switch thinking off for a deliberate step). Apertus thinks; Mistral has no thinking control.
SETUP_DEFAULTS = {APERTUS_THINKING: {"temperature": 1.0}, MISTRAL: {"temperature": 1.0}, GEMMA: {"temperature": 1.0}}
SETUP_FIXED = {APERTUS_THINKING: {"thinking": "on"}, GEMMA: {"thinking": "on"},
               # as their benchmark-v2 baselines (provenance settings): Kimi and GLM at effort high,
               # DeepSeek and Qwen at the provider default (they think), Apertus 70B without thinking
               APERTUS: {"thinking": "off"}, KIMI: {"thinking": "auto", "reasoning_effort": "high"},
               GLM_FLASH: {"thinking": "auto", "reasoning_effort": "high"},
               DEEPSEEK: {"thinking": "auto", "reasoning_effort": "default"},
               QWEN: {"thinking": "auto", "reasoning_effort": "default"}}
if mode.TEXT:
    # Text setup (user, 2026-12-05): Apertus 1.5 70B without thinking (the non-thinking deployment, thinking
    # off; a call cannot switch it on), Mistral as in pages, Gemma (held out) thinking on as in pages.
    SETUP_DEFAULTS[APERTUS] = {"temperature": 1.0}
    SETUP_FIXED[APERTUS] = {"thinking": "off"}
# A stream dropped (or closed without a finish reason) after this long is a time limit, not a transport
# error: the CSCS endpoint cuts streams at ~300 s (models.py, 2026-11-21), the RCP one at ~900 s.
TIME_LIMIT_FLOOR_SECONDS = 240
POLICY = {"version": 4, "thinking_fallback": {k: [m, o] for k, (m, o) in THINKING_FALLBACK.items()},
          "setup_defaults": SETUP_DEFAULTS, "setup_fixed": SETUP_FIXED,
          "time_limit": f"time budget, or a drop after min(max_seconds/2, {TIME_LIMIT_FLOOR_SECONDS}) s",
          "max_calls_per_problem": MAX_CALLS_PER_PROBLEM}
if mode.TEXT:  # pages runs keep their recorded POLICY unchanged; text runs record their input
    POLICY["input"] = "text: per_problem.problem_text (dataset transcription, page map m5 figure descriptions)"

# Strong-model transfer test (user, 2026-12-11; text only, held-out v2, c900 only, compared with the existing
# benchmark text batches). Each model gets the settings of its benchmark batch: thinking auto (provider default,
# thinking on), reasoning effort as there (Kimi high, the others default), temperature 0.0 as a starting value
# (a candidate may change it), max_tokens left at the 65536 default (no thinking cap), and the benchmark's
# retry rule: a time limit is retried once at reasoning effort low. Applied only by use_strong_setup(), so the
# recorded POLICY of the earlier runs (Apertus, Mistral, Gemma) is unchanged. Text mode only (test_heldout.py);
# the pages setup keeps the SETUP_FIXED / THINKING_FALLBACK entries above for these models.
STRONG_EFFORT = {KIMI: "high", QWEN: "default", GLM_FLASH: "default", DEEPSEEK: "default"}


def use_strong_setup() -> None:
    for model, effort in STRONG_EFFORT.items():
        SETUP_DEFAULTS[model] = {"temperature": 0.0}
        SETUP_FIXED[model] = {"thinking": "auto", "reasoning_effort": effort}
        THINKING_FALLBACK[model] = (model, {"reasoning_effort": "low"})
    POLICY["thinking_fallback"] = {k: [m, o] for k, (m, o) in THINKING_FALLBACK.items()}
    POLICY["strong_setup"] = "benchmark batch settings; time limit retried once at effort low (2026-12-11)"


# HTTP 429/5xx waits for answer requests: the baseline's 8, then 8 more of 300 s. The judges share the
# endpoint's ~15 requests/minute, so an answer request can wait behind a grading burst; giving up after
# 8 waits (~27 min) would score congestion as a failed problem. Waits do not change answers (not in POLICY).
RATE_LIMIT_WAITS = tuple(TRANSIENT_WAITS) + (300,) * 8


def time_limit_seconds(settings: Settings) -> float:
    return min(settings.max_seconds / 2, TIME_LIMIT_FLOOR_SECONDS)

# In-flight requests per provider (the part of the model ID before the first "/"), shared by every
# candidate and model a runner process evaluates in parallel. The judges are not counted.
_LIMITS: dict[str, int] = {"CSCS-Inference": 2, "RCP-AIaaS": 2, "SwissAI-Research": 2}
_SEMAPHORES: dict[str, threading.BoundedSemaphore] = {}
_SEM_LOCK = threading.Lock()


def configure_limits(limits: dict[str, int]) -> None:
    """Set the per-provider in-flight caps; call before the first request."""
    with _SEM_LOCK:
        _LIMITS.update(limits)
        _SEMAPHORES.clear()


def _semaphore(model: str) -> threading.BoundedSemaphore:
    provider = model.split("/", 1)[0]
    with _SEM_LOCK:
        if provider not in _SEMAPHORES:
            _SEMAPHORES[provider] = threading.BoundedSemaphore(_LIMITS.get(provider, 4))
        return _SEMAPHORES[provider]


class CallError(Exception):
    """A request that failed after the transport retries (HTTP error, dropped stream, bad markers)."""


class TimeLimit(CallError):
    """The request hit the time budget or the endpoint's cut-off."""


class BudgetExceeded(Exception):
    """The candidate made more than MAX_CALLS_PER_PROBLEM calls for one problem."""


@dataclass
class Reply:
    text: str                 # the answer content (Apertus inline reasoning and ``` fences removed)
    reasoning: str            # reasoning_content, or Apertus inline reasoning
    finish_reason: str | None # "stop" when complete; "length" when cut at max_tokens
    model: str
    seconds: float
    usage: dict | None
    folder: Path
    fallback: bool = False    # answered by the non-thinking version after a time limit (THINKING_FALLBACK)

    @property
    def complete(self) -> bool:
        return self.finish_reason == "stop"


def parse_json(text: str):
    """The project's lenient JSON parse (repairs single backslashes in LaTeX); raises ValueError."""
    value, _ = parse_json_response(text)
    return value


def _png_crop(png: bytes, box: tuple[float, float, float, float], scale: float) -> bytes:
    import pymupdf
    with pymupdf.open(stream=png, filetype="png") as doc:
        page = doc[0]
        w, h = page.rect.width, page.rect.height
        x0, y0, x1, y1 = box
        clip = pymupdf.Rect(x0 * w, y0 * h, x1 * w, y1 * h)
        return page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=clip).tobytes("png")


@dataclass
class Context:
    exam_id: str
    problem: dict                       # page-map problem: problem_id, title, pages, figure_pages, parts
    pages: dict[int, Path]              # every exam page a model may see (solution pages removed)
    page_count: int
    target: str
    out: Path                           # the problem's folder; candidates may write notes here
    helpers: frozenset[str] = frozenset()
    settings: Settings = field(default_factory=Settings)
    _calls: list = field(default_factory=list, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    used_dataset_text: bool = False

    # -- what the problem is -------------------------------------------------------------------
    @property
    def problem_id(self) -> str:
        return self.problem["problem_id"]

    @property
    def parts(self) -> list[dict]:
        """[{question_id, type, max_points}] in order; answers must use exactly these IDs and types."""
        return [{k: p[k] for k in ("question_id", "type", "max_points")} for p in self.problem["parts"]]

    @property
    def problem_pages(self) -> list[int]:
        """The pages the baseline shows: front matter + this problem's pages (+ formula appendix).
        Text mode: none (no page images are available)."""
        return [] if mode.TEXT else list(self.problem["pages"])

    @property
    def figure_pages(self) -> list[int]:
        return [] if mode.TEXT else list(self.problem.get("figure_pages", []))

    def dataset_text(self) -> str:
        """The problem as transcribed in the dataset (marks the run as condition dataset_text).
        Text mode: this is the input itself (what the benchmark's text mode shows), so no mark."""
        if not mode.TEXT:
            self.used_dataset_text = True
        return problem_text(self.problem)

    def problem_text(self) -> str:
        """Text mode: the problem as the benchmark's text mode shows it (transcription, figure descriptions,
        parts with points and options). Pages mode: the same as dataset_text() (marks the run)."""
        return self.dataset_text()

    def validate(self, value) -> None:
        """The baseline check: exactly the listed IDs with the listed types, valid entries; raises ValueError."""
        try:
            problem_validator(self.problem)(value, exam_id=self.exam_id)
        except ValidationError as exc:
            raise ValueError(f"Answer schema: {exc.message}") from None

    # -- images --------------------------------------------------------------------------------
    def page_png(self, number: int) -> bytes:
        if number not in self.pages:
            raise ValueError(f"Page {number} is not available to models")
        return self.pages[number].read_bytes()

    def crop(self, number: int, box: tuple[float, float, float, float], scale: float = 2.0) -> bytes:
        """A region of a page as PNG; box = (x0, y0, x1, y1) as fractions of width and height."""
        if not all(0 <= v <= 1 for v in box) or box[0] >= box[2] or box[1] >= box[3] or not 0.25 <= scale <= 4:
            raise ValueError("Invalid crop box or scale")
        return _png_crop(self.page_png(number), box, scale)

    # -- the model -----------------------------------------------------------------------------
    def call(self, prompt: str, images=(), *, model: str | None = None, settings: Settings | None = None,
             json_mode: bool = False, system: str | None = None, history: list[dict] | None = None,
             label: str = "call", **overrides) -> Reply:
        """One streamed chat request. images: page numbers, (label, png bytes) pairs, or png bytes.

        Settings: `settings` (default ctx.settings) with `overrides` applied (temperature=..., thinking=...,
        max_tokens=..., max_seconds=...). json_mode asks for a JSON object where the deployment allows it.
        `history` is prepended as earlier chat messages (text only). HTTP 429/5xx and quick connection
        drops are retried after waits; a time limit raises TimeLimit; other failures raise CallError.
        A reply cut at max_tokens is returned with finish_reason "length"."""
        model = model or self.target
        if model != self.target and model not in self.helpers:
            raise PermissionError(f"Model {model} is neither the target nor a declared helper")
        if mode.TEXT and SETUP_FIXED.get(model, {}).get("thinking") == "off" and overrides.get("thinking") not in (None, "off"):
            overrides = {**overrides, "thinking": "off"}  # text setup: a non-thinking target stays non-thinking
            label = f"{label}_nothinkfixed"
        current = replace(settings or self.settings, **overrides)
        if overrides.get("thinking") == "off" and "reasoning_effort" not in overrides:
            # a deliberate no-thinking step: an effort level cannot be sent with thinking off
            current = replace(current, reasoning_effort="default")
        try:
            current.request_options(model)
        except ValueError:
            # A common harness may switch thinking on or off; on a model without that control (Mistral)
            # the switch is dropped instead of failing, and the request records it.
            if "thinking" not in overrides:
                raise
            current = replace(current, thinking=(settings or self.settings).thinking)
            current.request_options(model)
            label = f"{label}_nothinkctl"
        content, inputs = [{"type": "text", "text": prompt}], []
        for item in images:
            if isinstance(item, int):
                caption, blob = f"Exam page {item}/{self.page_count}", self.page_png(item)
            elif isinstance(item, tuple):
                caption, blob = item
            else:
                caption, blob = f"Image {len(inputs) + 1}", item
            inputs.append({"label": caption, "sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob),
                           **({"page": item} if isinstance(item, int) else {})})
            if caption:
                content.append({"type": "text", "text": caption})
            content.append(image_part(blob))
        messages = ([{"role": "system", "content": system}] if system else []) + list(history or []) + \
                   [{"role": "user", "content": content if inputs else prompt}]
        role = "target" if model == self.target else "helper"
        meta = {"system": system, "history": history, "prompt": prompt, "images": inputs}
        try:
            return self._send(model, current, messages, json_mode, label, role, meta)
        except TimeLimit:
            # Setup rule (THINKING_FALLBACK): a thinking target that hits a time limit is asked the same
            # request once more by its non-thinking version. Counts as the target (condition target_only).
            fallback = THINKING_FALLBACK.get(model) if role == "target" else None
            if not fallback:
                raise
            fb_model, fb_overrides = fallback
            print(f"  [{self.exam_id} {self.problem_id}] {model.rsplit('/', 1)[-1]}: time limit; "
                  f"retrying with {fb_model.rsplit('/', 1)[-1]} {fb_overrides}", flush=True)
            reply = self._send(fb_model, replace(current, **fb_overrides), messages, json_mode,
                               f"{label}_nothink", "target_fallback", meta)
            reply.fallback = True
            return reply

    def _send(self, model: str, current: Settings, messages: list, json_mode: bool, label: str, role: str,
              meta: dict) -> Reply:
        with self._lock:
            if len(self._calls) >= MAX_CALLS_PER_PROBLEM:
                raise BudgetExceeded(f"More than {MAX_CALLS_PER_PROBLEM} calls for one problem")
            index = len(self._calls) + 1
            self._calls.append(None)
        folder = self.out / "calls" / f"{index:03d}_{''.join(c if c.isalnum() else '_' for c in label)[:40]}"
        folder.mkdir(parents=True, exist_ok=False)
        request = dict(model=model, messages=messages, **current.request_options(model), stream=True,
                       stream_options={"include_usage": True})
        if json_mode and use_json_response_format(model, current):
            request["response_format"] = {"type": "json_object"}
        write_json(folder / "request.json", {"model": model, "role": role, "label": label, **meta,
                                             "settings": current.record(model),
                                             "response_format": request.get("response_format")})
        inputs = meta["images"]
        waits = list(RATE_LIMIT_WAITS)
        while True:
            record = {"index": index, "label": label, "model": model, "role": role, "images": len(inputs),
                      "started_utc": datetime.now(timezone.utc).isoformat()}
            try:
                with _semaphore(model):
                    reply = _stream(request, folder, model, current)
                record.update(status="completed", finish_reason=reply.finish_reason, seconds=reply.seconds,
                              usage=reply.usage, answer_chars=len(reply.text), reasoning_chars=len(reply.reasoning))
                self._log(index, record)
                return reply
            except TimeLimit as exc:
                record.update(status="time_limit", error=str(exc))
                self._log(index, record)
                raise
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                quick = type(exc).__name__ in {"APIConnectionError", "APITimeoutError", "APIError"} and \
                    getattr(exc, "_elapsed", 0) < time_limit_seconds(current)
                if ((status is not None and (status == 429 or status >= 500)) or quick) and waits:
                    wait = round(waits.pop(0) * random.uniform(0.75, 1.25))
                    print(f"  [{self.exam_id} {self.problem_id}] {model.rsplit('/', 1)[-1]}: "
                          f"{status or type(exc).__name__}; retrying in {wait} s", flush=True)
                    time.sleep(wait)
                    continue
                record.update(status="failed", error_type=type(exc).__name__, http_status=status)
                self._log(index, record)
                if isinstance(exc, CallError):
                    raise
                raise CallError(f"{type(exc).__name__} (HTTP {status})") from exc

    def _log(self, index: int, record: dict) -> None:
        with self._lock:
            self._calls[index - 1] = record
            with (self.out / "trace.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def call_records(self) -> list[dict]:
        return [r for r in self._calls if r]


def _stream(request: dict, folder: Path, model: str, settings: Settings) -> Reply:
    """Stream one request into folder/{response.txt, reasoning.txt}; like baseline run_pngs, without parsing."""
    started = time.monotonic()
    finish_reason, usage, reported, c = None, None, None, None
    try:
        c = client().with_options(timeout=settings.timeout, max_retries=0)
        with (folder / "response.txt").open("w", encoding="utf-8") as raw, \
             (folder / "reasoning.txt").open("w", encoding="utf-8") as reasoning:
            with c.chat.completions.create(**request) as stream:
                for chunk in stream:
                    if time.monotonic() - started > settings.max_seconds:
                        raise TimeLimit("Overall streaming time budget exceeded")
                    reported = chunk.model
                    if chunk.usage:
                        usage = chunk.usage.model_dump()
                    for choice in chunk.choices:
                        delta = choice.delta
                        if delta.content:
                            raw.write(delta.content)
                        thought = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
                        if thought:
                            reasoning.write(thought)
                        if choice.finish_reason:
                            finish_reason = choice.finish_reason
    except TimeLimit:
        raise
    except Exception as exc:
        elapsed = time.monotonic() - started
        # A stream dropped after a long time is the endpoint's cut-off (~300-900 s): a time limit.
        if type(exc).__name__ in {"APIConnectionError", "APITimeoutError"} and elapsed >= time_limit_seconds(settings):
            raise TimeLimit(f"{type(exc).__name__} after {elapsed:.0f} s") from exc
        exc._elapsed = elapsed
        raise
    finally:
        if c is not None:
            c.close()
    seconds = round(time.monotonic() - started, 2)
    if finish_reason is None:
        if seconds >= time_limit_seconds(settings):
            raise TimeLimit(f"Stream closed without a finish reason after {seconds:.0f} s")
        raise CallError("Stream closed without a finish reason")
    text = (folder / "response.txt").read_text(encoding="utf-8")
    reasoning_text = (folder / "reasoning.txt").read_text(encoding="utf-8")
    try:
        answer, inline = split_answer_content(text, model)
    except ValueError:  # Apertus reasoning never closed: the whole reply is reasoning
        answer, inline, finish_reason = "", text, "length" if finish_reason == "stop" else finish_reason
    reply = Reply(text=answer, reasoning=reasoning_text + inline, finish_reason=finish_reason,
                  model=reported or model, seconds=seconds, usage=usage, folder=folder)
    write_json(folder / "reply.json", {"finish_reason": finish_reason, "reported_model": reported,
                                       "seconds": seconds, "usage": usage, "answer_chars": len(answer),
                                       "reasoning_chars": len(reply.reasoning)})
    return reply
