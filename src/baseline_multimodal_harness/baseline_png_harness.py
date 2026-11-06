"""Answer an exam from its ordered PNG pages in one model request.

Usage:
  python -u src/baseline_multimodal_harness/baseline_png_harness.py --exam-dir data/items/PhysikI/wq2npp8i
  python src/baseline_multimodal_harness/baseline_png_harness.py --dry-run

Only pages/exam_pNN.png are sent. No transcripts, solutions, tools, or answer keys.
Exam answers are saved under data/mulidmodal_hanress_benchmark/<model>/<course>/<exam>/<run_id>/.
The legacy single-solution extraction command retains its solutions_<model> location.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from datetime import datetime, timezone

from jsonschema import Draft202012Validator

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swissai import ROOT, client, image_part
from baseline_multimodal_harness.recovery import parse_json_response
from baseline_multimodal_harness.models import Settings, add_generation_args, settings_from_args
from baseline_multimodal_harness.output_paths import exam_runs, exam_id_from_folder

from baseline_multimodal_harness.mc_policy import exam_from_path, schema_for_exam, MULTI_SELECT_EXAM

DEFAULT_MODEL = "RCP-AIaaS/zai-org/GLM-5.3-Flash"
DEFAULT_EXAM = ROOT / "data/items/PhysikI/wq2npp8i"
PROMPT = r"""Answer every question and sub-question of the physics exam in the attached
page images, supplied in original page order. Read the original text, equations,
diagrams, and answer options directly from the images.

Return one JSON object with an "answers" array, in exam order. Each entry has:
- "question_id": the printed hierarchical identifier plus sub-question letter,
  e.g. "1.2c" or "3b". Use separate entries for separately labelled sub-questions.
- "type": "multiple_choice" or "free_response".
- "answer": for multiple choice, ONLY the selected lowercase option letter
  ("a", "b", "c", "d", etc.), with no explanation. For free response, provide
  the answer in the exam's language, including the derivation or justification
  requested, final expressions and units. Express mathematics using LaTeX strings
  with backslashes properly escaped for JSON. For a requested sketch, describe
  its geometry, axes, labels, and essential features precisely in words.

Answer each actual question once. Cover sheets and repeated answer-grid labels
are not additional questions. Do not include grades, rubrics, or copied questions.
Return valid JSON only, without Markdown fences or commentary.
"""

ANSWER_SCHEMA = {
    "type": "object", "required": ["answers"], "additionalProperties": False,
    "properties": {"answers": {
        "type": "array", "minItems": 1,
        "items": {
            "type": "object", "additionalProperties": False,
            "required": ["question_id", "type", "answer"],
            "properties": {
                "question_id": {"type": "string", "minLength": 1},
                "type": {"enum": ["multiple_choice", "free_response"]},
                "answer": {"type": "string", "minLength": 1},
            },
            "allOf": [{
                "if": {"properties": {"type": {"const": "multiple_choice"}}},
                "then": {"properties": {"answer": {"pattern": "^[a-z]$"}}},
            }],
        },
    }},
}


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def exam_pages(exam_dir: Path, prefix: str = "exam") -> list[Path]:
    pages = sorted(p for p in (exam_dir / "pages").glob(f"{prefix}_p*.png")
                   if re.fullmatch(rf"{re.escape(prefix)}_p\d+\.png", p.name))
    pages.sort(key=lambda p: int(re.search(r"\d+", p.stem).group()))
    if not pages:
        raise ValueError(f"No {prefix} PNG pages found in {exam_dir / 'pages'}")
    numbers = [int(re.search(r"\d+", p.stem).group()) for p in pages]
    if numbers != list(range(1, len(pages) + 1)):
        raise ValueError(f"Exam pages must be consecutive from 1; found {numbers}")
    return pages


def validate_answers(value: dict, *, exam_id: str = "") -> None:
    Draft202012Validator(schema_for_exam(ANSWER_SCHEMA, exam_id)).validate(value)
    ids = [a["question_id"].strip() for a in value["answers"]]
    if any(not i for i in ids) or len(ids) != len(set(ids)):
        raise ValueError("Question IDs must be nonempty and unique")
    if any(not a["answer"].strip() for a in value["answers"]):
        raise ValueError("Answers must not be blank")


def split_answer_content(text: str, model: str) -> tuple[str, str]:
    """Separate Apertus inline reasoning; leave response.txt byte-for-byte intact."""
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
    # These deployments expose inline reasoning. JSON grammar suppresses the
    # reasoning markers and therefore defeats an explicit thinking request.
    return not ("/swiss-ai/Apertus-v1.5-" in model and (
        settings.thinking == "on" or (settings.thinking == "auto" and model.endswith("-thinking"))))


def run_pngs(exam_dir: Path, pages: list[Path], out: Path, *, model: str,
             prompt: str = PROMPT, settings: Settings = Settings(),
             page_prefix: str = "exam", answer_schema: dict = ANSWER_SCHEMA,
             validator=validate_answers, page_labels: list[str] | None = None) -> Path:
    """One streaming request; preserve every attempt, raise on failure. No CLI state."""
    identity = exam_from_path(exam_dir)
    answer_schema = schema_for_exam(answer_schema, identity)
    if identity == MULTI_SELECT_EXAM:
        prompt += "\nExam-specific MC exception: multiple options may be correct. Return ALL selected option letters as a comma-separated lowercase string, e.g. a,b. This overrides any single-letter instruction above. Select the complete set; no partial credit."
    settings.request_options(model)  # Validate before writing output.
    if not pages:
        raise ValueError("No page images supplied")
    if page_labels is not None and len(page_labels) != len(pages):
        raise ValueError("Each page must have exactly one label")
    out.mkdir(parents=True, exist_ok=False)
    content = [{"type": "text", "text": prompt}]
    inputs = []
    for number, path in enumerate(pages, 1):
        blob = path.read_bytes()
        label = page_labels[number - 1] if page_labels is not None else f"{page_prefix.capitalize()} page {number}/{len(pages)}"
        inputs.append({"label": label, "page": number, "path": str(path.relative_to(exam_dir)),
                       "sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob)})
        content.extend([{"type": "text", "text": label}, image_part(blob)])
    request = dict(model=model, messages=[{"role": "user", "content": content}],
                   **settings.request_options(model),
                   stream=True, stream_options={"include_usage": True})
    if use_json_response_format(model, settings):
        request["response_format"] = {"type": "json_object"}
    # Record exact text/settings and hashed image references without duplicating base64 PNGs.
    write_json(out / "request.json", {
        "model": model, "prompt": prompt, "images": inputs,
        "settings": settings.record(model), "response_format": request.get("response_format"),
        "timeout_seconds": settings.timeout, "max_seconds": settings.max_seconds,
    })
    write_json(out / "answer_schema.json", answer_schema)
    metadata = {"run_id": out.name, "status": "running", "requested_model": model,
                "started_utc": datetime.now(timezone.utc).isoformat()}
    write_json(out / "provenance.json", metadata)
    print(f"Output: {out}\nSending one request; no automatic retries.", flush=True)
    started = last_update = time.monotonic()
    chars = reasoning_chars = 0
    finish_reason = None
    c = None
    try:
        c = client().with_options(timeout=settings.timeout, max_retries=0)
        with (out / "response.txt").open("w", encoding="utf-8") as raw, \
             (out / "reasoning.txt").open("w", encoding="utf-8") as reasoning:
            with c.chat.completions.create(**request) as stream:
                for chunk in stream:
                    elapsed = time.monotonic() - started
                    if elapsed > settings.max_seconds:
                        raise TimeoutError("Overall streaming time budget exceeded")
                    metadata["reported_model"] = chunk.model
                    metadata["response_id"] = chunk.id
                    if chunk.usage:
                        metadata["usage"] = chunk.usage.model_dump()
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
        metadata["finish_reason"] = finish_reason
        if finish_reason != "stop":
            raise ValueError(f"Incomplete response: finish_reason={finish_reason!r}; raw output preserved")
        answer_text, inline_reasoning = split_answer_content(
            (out / "response.txt").read_text(encoding="utf-8"), model)
        if inline_reasoning:
            with (out / "reasoning.txt").open("a", encoding="utf-8") as reasoning:
                reasoning.write(inline_reasoning)
        answers, repair = parse_json_response(answer_text)
        metadata['json_repair'] = repair
        metadata['reasoning_characters'] = len((out / 'reasoning.txt').read_text(encoding='utf-8'))
        if settings.thinking == 'on' and not metadata['reasoning_characters']:
            metadata['thinking_warning'] = 'Thinking was requested but no reasoning was observed; endpoint behavior is unverified.'
        if repair['invalid_escape_repairs']:
            write_json(out / 'json_repair.json', repair)
        validator(answers, exam_id=identity)
        write_json(out / "answers.json", answers)
        metadata.update(status="completed", answer_count=len(answers["answers"]))
        print(f"Saved {len(answers['answers'])} answers: {out / 'answers.json'}", flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        metadata.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                        error_type=type(exc).__name__, finish_reason=finish_reason,
                        http_status=getattr(exc, "status_code", None))
        # Do not serialize exception messages, which may include request data or credentials.
        print(f"Run {metadata['status']}: {type(exc).__name__}. Partial output preserved in {out}", file=sys.stderr)
        raise
    finally:
        metadata["elapsed_seconds"] = round(time.monotonic() - started, 2)
        metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(out / "provenance.json", metadata)
        if c is not None:
            c.close()
    return out / "answers.json"


def main(*, page_prefix: str = "exam", prompt: str = PROMPT,
         output_prefix: str = "answers", description: str = __doc__,
         answer_schema: dict = ANSWER_SCHEMA, validator=validate_answers, include_exam: bool = False) -> int:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exam-dir", type=Path, default=DEFAULT_EXAM)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    add_generation_args(parser)
    parser.add_argument("--dry-run", action="store_true", help="Show inputs and prompt without API calls or writes")
    args = parser.parse_args()
    settings = settings_from_args(args)
    settings.request_options(args.model)
    exam_dir = args.exam_dir.resolve()
    pages = exam_pages(exam_dir, page_prefix)
    page_labels = None
    if include_exam:
        from baseline_multimodal_harness.parse_solution_from_png import solution_inputs
        pages, page_labels = solution_inputs(exam_dir)
    print(f"Model: {args.model}\nExam: {exam_dir}\nPages: {len(pages)} ({"exam + solution" if include_exam else page_prefix} images)", flush=True)
    if args.dry_run:
        print("\n".join(p.name for p in pages))
        print("\n" + prompt)
        return 0
    model_name = re.sub(r"[^A-Za-z0-9._-]+", "_", args.model.rsplit("/", 1)[-1])
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = (exam_runs(ROOT, args.model, exam_id_from_folder(exam_dir)) / run_id
           if page_prefix == "exam" and output_prefix == "answers"
           else exam_dir / f"{output_prefix}_{model_name}" / run_id)
    try:
        run_pngs(exam_dir, pages, out, model=args.model, prompt=prompt, settings=settings,
                 page_prefix=page_prefix, answer_schema=answer_schema, validator=validator, page_labels=page_labels)
    except (Exception, KeyboardInterrupt):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
