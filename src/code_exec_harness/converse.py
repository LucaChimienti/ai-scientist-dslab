"""One answering attempt as a conversation: the model may run Python before it returns its JSON answers.

A copy of baseline_png_harness.run_pngs (same streaming loop, same files, same JSON parsing and checks), made
multi-turn. With code_rounds=0 it sends exactly the baseline request: one turn, with the JSON response format
where the baseline uses it. With code_rounds>0, each reply is either
  - JSON answers: parsed and validated as in the baseline; the attempt ends, or
  - a ```python block: run in the sandbox; its output goes back as the next user turn ("Output (run k/N)").
After N runs, a reply that still asks for code gets one final turn: "No more code runs. Return the JSON now."
The JSON response format is not requested in code mode, because the model must be able to reply with code.

Files of one attempt: request.json (first request, hashed images), answer_schema.json, provenance.json,
answers.json, and turns/NN/ with response.txt, reasoning.txt and, for a code turn, code.py and exec.json.
response.txt and reasoning.txt at the top level hold the final turn, so tools that read baseline attempts
still work.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import time

from jsonschema import ValidationError

from swissai import client, image_part
from baseline_multimodal_harness.recovery import parse_json_response
from baseline_multimodal_harness.models import Settings
from baseline_multimodal_harness.output_paths import exam_id_from_folder

from code_exec_harness import sandbox

CODE_BLOCK = re.compile(r"```(?:python|py|python3)[ \t]*\n(.*?)```", re.S | re.I)
OUTPUT_TURN = "Output (run {k}/{n}):\n{output}\n\n{remaining}"
REMAINING = {True: "You may run more code, or reply with the JSON answers.",
             False: "That was your last code run. Reply now with the JSON answers only."}
FINAL_TURN = "No more code runs are available. Reply now with the JSON answers only, no code."
# v4: a final reply that is not valid JSON, or whose answers fail the checks, gets one repair turn in the same
# conversation, sent with the JSON response format (where the baseline uses it) instead of failing the attempt.
REPAIR_TURN = ("Your last reply could not be used as the answer ({reason}). Reply with the same answers as one JSON "
               "object in the required format: an \"answers\" array with exactly the listed question_id and type "
               "entries. JSON only, no code, no commentary.")

# v3: a rate limit (HTTP 429) or server error (5xx) on a later turn is waited out and the same turn resent, so the
# conversation is kept. Seconds, each varied by +-25 %. The first turn is left to answer.py's waits, as in the
# baseline (nothing is lost there).
TURN_WAITS = (30, 60, 120, 240, 300, 300, 300, 300, 300, 300)


def _transient(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    return status is not None and (status == 429 or status >= 500)


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def split_answer_content(text: str, model: str) -> tuple[str, str]:
    """Separate Apertus inline reasoning (copy of the baseline function)."""
    answer = text.strip()
    thought = ""
    if "/swiss-ai/Apertus-v1.5-" in model and answer.startswith("<|inner_prefix|>"):
        thought, separator, answer = answer[len("<|inner_prefix|>"):].partition("<|inner_suffix|>")
        if not separator:
            raise ValueError("Apertus response ended before its reasoning closing marker")
        answer = answer.strip()
    if answer.startswith("```json\n") or answer.startswith("```\n"):
        _, _, body = answer.partition("\n")
        if body.rstrip().endswith("```"):
            answer = body.rstrip()[:-3].strip()
    return answer, thought


def use_json_response_format(model: str, settings: Settings) -> bool:
    """Copy of the baseline rule (Apertus inline reasoning is suppressed by the JSON grammar)."""
    return not ("/swiss-ai/Apertus-v1.5-" in model and (
        settings.thinking == "on" or (settings.thinking == "auto" and model.endswith("-thinking"))))


def parse_answers(text: str, tolerant: bool) -> tuple[dict, dict]:
    """The baseline parse (recovery.parse_json_response). With tolerant=True (code mode only), a reply that fails
    on a raw control character inside a string (a literal line break in an answer) is parsed once more with
    json.loads(strict=False), which relaxes only that rule; the same invalid-escape repair applies. Code mode
    cannot request the JSON response format that rules this error out in code-off mode. Recorded in the
    repair record as control_characters_allowed."""
    try:
        value, repair = parse_json_response(text)
        return value, {**repair, "control_characters_allowed": False}
    except json.JSONDecodeError as exc:
        if not tolerant or not exc.msg.startswith("Invalid control character"):
            raise
    fixed, repairs = text, 0
    while True:
        try:
            return json.loads(fixed, strict=False), {"invalid_escape_repairs": repairs, "control_characters_allowed": True}
        except json.JSONDecodeError as exc:
            if exc.msg != "Invalid \\escape" or repairs >= 10000 or fixed[exc.pos:exc.pos + 1] != "\\":
                raise
            fixed = fixed[:exc.pos] + "\\" + fixed[exc.pos:]
            repairs += 1


def extract_code(text: str) -> str | None:
    match = CODE_BLOCK.search(text)
    return match.group(1).strip() if match else None


def _stream(c, request: dict, turn_dir: Path, settings: Settings, metadata: dict) -> tuple[str, str | None, float]:
    """One streamed request (the baseline loop); returns (raw content, finish_reason, seconds)."""
    started = last_update = time.monotonic()
    chars = reasoning_chars = 0
    finish_reason = None
    try:
        with (turn_dir / "response.txt").open("w", encoding="utf-8") as raw, \
             (turn_dir / "reasoning.txt").open("w", encoding="utf-8") as reasoning:
            with c.chat.completions.create(**request) as stream:
                for chunk in stream:
                    elapsed = time.monotonic() - started
                    if elapsed > settings.max_seconds:
                        raise TimeoutError("Overall streaming time budget exceeded")
                    metadata["reported_model"] = chunk.model
                    metadata["response_id"] = chunk.id
                    if chunk.usage:
                        usage = chunk.usage.model_dump()
                        metadata.setdefault("turn_usage", []).append(usage)
                    for choice in chunk.choices:
                        delta = choice.delta
                        if delta.content:
                            raw.write(delta.content)
                            raw.flush()
                            chars += len(delta.content)
                        thought = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
                        if thought:
                            reasoning.write(thought)
                            reasoning.flush()
                            reasoning_chars += len(thought)
                        if choice.finish_reason:
                            finish_reason = choice.finish_reason
                    if time.monotonic() - last_update >= 20:
                        print(f"  {elapsed:.0f}s: {chars} answer characters, {reasoning_chars} reasoning characters", flush=True)
                        last_update = time.monotonic()
    finally:
        metadata["elapsed_seconds"] = round(time.monotonic() - started, 2)  # of the last request (time_limited)
    return (turn_dir / "response.txt").read_text(encoding="utf-8"), finish_reason, time.monotonic() - started


def _sum_usage(usages: list[dict]) -> dict:
    total: dict = {}
    for usage in usages:
        for key, value in usage.items():
            if isinstance(value, (int, float)):
                total[key] = total.get(key, 0) + value
    return total


def converse(exam_dir: Path, pages: list[Path], out: Path, *, model: str, prompt: str, settings: Settings,
             validator, answer_schema: dict, page_labels: list[str] | None = None, require_pages: bool = True,
             code_rounds: int = 0, exec_timeout: float = sandbox.DEFAULT_TIMEOUT, backend: str = "auto") -> Path:
    """One attempt; preserves every turn and raises on failure, like run_pngs."""
    identity = exam_id_from_folder(exam_dir)
    settings.request_options(model)  # validate before writing output
    if not pages and require_pages:
        raise ValueError("No page images supplied")
    if page_labels is not None and len(page_labels) != len(pages):
        raise ValueError("Each page must have exactly one label")
    if code_rounds < 0:
        raise ValueError("code_rounds must be >= 0")
    backend = sandbox.choose_backend(backend) if code_rounds else None
    out.mkdir(parents=True, exist_ok=False)
    content = [{"type": "text", "text": prompt}]
    inputs = []
    for number, path in enumerate(pages, 1):
        blob = path.read_bytes()
        label = page_labels[number - 1] if page_labels is not None else f"Exam page {number}/{len(pages)}"
        inputs.append({"label": label, "page": number, "path": str(path.relative_to(exam_dir)),
                       "sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob)})
        content.extend([{"type": "text", "text": label}, image_part(blob)])
    messages = [{"role": "user", "content": content if pages else prompt}]
    base_request = dict(model=model, **settings.request_options(model),
                        stream=True, stream_options={"include_usage": True})
    if not code_rounds and use_json_response_format(model, settings):
        base_request["response_format"] = {"type": "json_object"}
    write_json(out / "request.json", {
        "model": model, "prompt": prompt, "images": inputs,
        "settings": settings.record(model), "response_format": base_request.get("response_format"),
        "timeout_seconds": settings.timeout, "max_seconds": settings.max_seconds,
        "code_exec": {"rounds": code_rounds, "exec_timeout": exec_timeout, "backend": backend,
                      "helpers_sha256": sandbox.helpers_sha256() if code_rounds else None},
    })
    write_json(out / "answer_schema.json", answer_schema)
    metadata = {"run_id": out.name, "status": "running", "requested_model": model, "code_rounds": code_rounds,
                "sandbox_backend": backend, "started_utc": datetime.now(timezone.utc).isoformat()}
    write_json(out / "provenance.json", metadata)
    started = time.monotonic()
    runs, turns, finish_reason, final_sent, repair_sent = [], 0, None, False, False
    c = None
    try:
        c = client().with_options(timeout=settings.timeout, max_retries=0)
        while True:
            turns += 1
            turn_dir = out / "turns" / f"{turns:02d}"
            turn_dir.mkdir(parents=True)
            if turns > 1:
                write_json(turn_dir / "request_delta.json", messages[-2:])  # assistant reply + new user turn
            waits = list(TURN_WAITS)
            while True:
                try:
                    request = {**base_request, "messages": messages}
                    if repair_sent and use_json_response_format(model, settings):
                        request["response_format"] = {"type": "json_object"}  # the repair turn only
                    text, finish_reason, _ = _stream(c, request, turn_dir, settings, metadata)
                    break
                except Exception as exc:
                    if turns == 1 or not _transient(exc) or not waits:
                        raise
                    wait = round(waits.pop(0) * random.uniform(0.75, 1.25))
                    metadata.setdefault("turn_retries", []).append(
                        {"turn": turns, "http_status": getattr(exc, "status_code", None), "wait_seconds": wait})
                    print(f"  turn {turns}: HTTP {getattr(exc, 'status_code', None)}; resending in {wait} s", flush=True)
                    time.sleep(wait)
            metadata["finish_reason"] = finish_reason
            if finish_reason != "stop":
                raise ValueError(f"Incomplete response: finish_reason={finish_reason!r}; raw output preserved")
            answer_text, inline_reasoning = split_answer_content(text, model)
            if inline_reasoning:
                with (turn_dir / "reasoning.txt").open("a", encoding="utf-8") as reasoning:
                    reasoning.write(inline_reasoning)
            code = extract_code(answer_text) if code_rounds and not repair_sent else None
            parsed = None
            if code is not None:
                try:  # a reply may quote code and still be the final JSON
                    parsed, repair = parse_answers(answer_text, tolerant=True)
                except Exception:
                    parsed = None
            if code is not None and parsed is None:
                messages.append({"role": "assistant", "content": answer_text})
                if len(runs) < code_rounds:
                    (turn_dir / "code.py").write_text(code + "\n", encoding="utf-8")
                    result = sandbox.run_code(code, timeout=exec_timeout, backend=backend)
                    write_json(turn_dir / "exec.json", result.record())
                    runs.append({"turn": turns, "seconds": result.seconds, "exit_code": result.exit_code,
                                 "timed_out": result.timed_out})
                    k = len(runs)
                    messages.append({"role": "user", "content": OUTPUT_TURN.format(
                        k=k, n=code_rounds, output=result.feedback(), remaining=REMAINING[k < code_rounds])})
                    print(f"  code run {k}/{code_rounds}: exit {result.exit_code}, {result.seconds:.1f} s", flush=True)
                    continue
                if final_sent:
                    raise ValueError("Model kept asking for code after its last run")
                final_sent = True
                messages.append({"role": "user", "content": FINAL_TURN})
                continue
            # Final reply: parse and check exactly as the baseline; in code mode one repair turn on failure (v4).
            try:
                answers, repair = parse_answers(answer_text, tolerant=code_rounds > 0) if parsed is None else (parsed, repair)
                validator(answers, exam_id=identity)
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                if not code_rounds or repair_sent:
                    raise
                repair_sent = True
                reason = "not valid JSON" if isinstance(exc, json.JSONDecodeError) else "the answers do not match the listed entries"
                metadata["repair_turn"] = {"turn": turns + 1, "after": type(exc).__name__}
                messages.append({"role": "assistant", "content": answer_text})
                messages.append({"role": "user", "content": REPAIR_TURN.format(reason=reason)})
                print(f"  turn {turns}: final reply unusable ({type(exc).__name__}); one JSON repair turn", flush=True)
                continue
            for name in ("response.txt", "reasoning.txt"):  # top-level copies of the final turn
                (out / name).write_text((turn_dir / name).read_text(encoding="utf-8"), encoding="utf-8")
            metadata["json_repair"] = repair
            reasoning_chars = sum(len(p.read_text(encoding="utf-8")) for p in (out / "turns").glob("*/reasoning.txt"))
            metadata["reasoning_characters"] = reasoning_chars
            if settings.thinking == "on" and not reasoning_chars:
                metadata["thinking_warning"] = "Thinking was requested but no reasoning was observed; endpoint behavior is unverified."
            if repair["invalid_escape_repairs"]:
                write_json(out / "json_repair.json", repair)
            write_json(out / "answers.json", answers)
            metadata.update(status="completed", answer_count=len(answers["answers"]))
            print(f"Saved {len(answers['answers'])} answers after {turns} turn(s), {len(runs)} code run(s): "
                  f"{out / 'answers.json'}", flush=True)
            break
    except (Exception, KeyboardInterrupt) as exc:
        metadata.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                        error_type=type(exc).__name__, finish_reason=finish_reason,
                        http_status=getattr(exc, "status_code", None))
        # Do not serialize exception messages, which may include request data or credentials.
        print(f"Run {metadata['status']}: {type(exc).__name__}. Partial output preserved in {out}", file=sys.stderr)
        raise
    finally:
        metadata.update(turns=turns, code_runs=runs, code_run_count=len(runs),
                        exec_seconds=round(sum(r["seconds"] for r in runs), 3),
                        usage=_sum_usage(metadata.get("turn_usage", [])),
                        conversation_seconds=round(time.monotonic() - started, 2),
                        finished_utc=datetime.now(timezone.utc).isoformat())
        write_json(out / "provenance.json", metadata)
        if c is not None:
            c.close()
    return out / "answers.json"
