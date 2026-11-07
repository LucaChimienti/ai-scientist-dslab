"""One streaming text-only JSON request (rubric derivation, judging); every attempt is preserved."""
from __future__ import annotations

from pathlib import Path
import time
from typing import Callable

from swissai import client
from baseline_multimodal_harness.baseline_png_harness import write_json
from baseline_multimodal_harness.recovery import parse_json_response


def time_limited(exc: Exception) -> bool:
    """Endpoint cut-offs and our own time budget, not invalid content."""
    if isinstance(exc, TimeoutError) or type(exc).__name__ in {"APITimeoutError", "APIConnectionError"}:
        return True
    return isinstance(exc, ValueError) and (str(exc).startswith("Incomplete response")
                                           or type(exc).__name__ == "JSONDecodeError")


def stream_json(request: dict, out: Path, validate: Callable[[dict], dict], *,
                timeout: float, max_seconds: float) -> dict:
    """Stream, parse (only invalid-escape repair), validate; raise on any failure."""
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "request.json", request)
    started = last_update = time.monotonic()
    metadata = {"model": request["model"], "status": "running"}
    write_json(out / "provenance.json", metadata)
    finish = None
    answer_chars = reasoning_chars = 0
    try:
        with client().with_options(timeout=timeout, max_retries=0) as c, \
             (out / "response.txt").open("w", encoding="utf-8") as raw, \
             (out / "reasoning.txt").open("w", encoding="utf-8") as reasoning:
            with c.chat.completions.create(**request) as stream:
                for chunk in stream:
                    if time.monotonic() - started > max_seconds:
                        raise TimeoutError("Time budget exceeded")
                    metadata.update(response_id=chunk.id, reported_model=chunk.model)
                    if chunk.usage:
                        metadata["usage"] = chunk.usage.model_dump()
                    for choice in chunk.choices:
                        text = choice.delta.content or ""
                        thought = getattr(choice.delta, "reasoning_content", None) or getattr(choice.delta, "reasoning", None) or ""
                        raw.write(text); raw.flush()
                        reasoning.write(thought); reasoning.flush()
                        answer_chars += len(text)
                        reasoning_chars += len(thought)
                        if choice.finish_reason:
                            finish = choice.finish_reason
                    if time.monotonic() - last_update >= 20:
                        print(f"  {time.monotonic()-started:.0f}s: {answer_chars} output characters, {reasoning_chars} reasoning characters", flush=True)
                        last_update = time.monotonic()
        metadata["finish_reason"] = finish
        if finish != "stop":
            raise ValueError(f"Incomplete response: finish_reason={finish}")
        parsed, repair = parse_json_response((out / "response.txt").read_text(encoding="utf-8"))
        metadata["json_repair"] = repair
        result = validate(parsed)
        write_json(out / "result.json", result)
        metadata["status"] = "completed"
        return result
    except BaseException as exc:
        metadata.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                        error_type=type(exc).__name__)
        if isinstance(exc, ValueError):
            metadata["error"] = str(exc)  # local validation messages only; no SDK payloads
        raise
    finally:
        metadata["elapsed_seconds"] = round(time.monotonic() - started, 2)
        write_json(out / "provenance.json", metadata)
