"""Check what the Swiss AI Research Platform endpoint supports, without ever printing the key.

Reads SWISSAI_API_KEY and SWISSAI_BASE_URL from .env. Tests:
  1. GET  /models                      -> list of served model ids
  2. POST /chat/completions            -> plain text answer
  3. POST /chat/completions (json)     -> response_format json_schema / json_object
  4. POST /responses                   -> OpenAI Responses API (what command_line_scoring uses)
  5. POST /responses with input_file   -> inline PDF input (SCORING_PDF_TRANSPORT=inline path)
  6. POST /files                       -> Files API (SCORING_PDF_TRANSPORT=files path)

Usage:  python src/swissai_check.py [--model MODEL_ID] [--pdf path/to/small.pdf]
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
KEY = os.getenv("SWISSAI_API_KEY", "").strip().strip('"').strip("'")
BASE = os.getenv("SWISSAI_BASE_URL", "https://api.swissai.svc.cscs.ch/v1").strip().strip('"').rstrip("/")


def redact(text: str) -> str:
    return text.replace(KEY, "[KEY]") if KEY else text


def call(method: str, path: str, **kw):
    r = requests.request(method, BASE + path, headers={"Authorization": f"Bearer {KEY}"}, timeout=180, **kw)
    body = r.text
    try:
        body = r.json()
    except ValueError:
        pass
    return r.status_code, body


def show(label: str, status: int, body, extract=None) -> bool:
    ok = 200 <= status < 300
    summary = ""
    if ok and extract:
        try:
            summary = extract(body)
        except Exception as exc:  # unexpected shape
            summary, ok = f"(unexpected response shape: {exc})", False
    elif not ok:
        summary = redact(json.dumps(body)[:300] if not isinstance(body, str) else body[:300])
    print(f"[{'OK ' if ok else 'NO '}] {label}: HTTP {status} {summary}")
    return ok


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", help="model id to use for the request tests (default: first listed)")
    p.add_argument("--pdf", type=Path, help="small PDF for the input_file tests")
    a = p.parse_args()

    if not KEY:
        print("SWISSAI_API_KEY is not set in .env")
        return 1
    print(f"base url: {BASE}   key: present ({len(KEY)} chars, starts with {KEY[:6]}...)")

    status, body = call("GET", "/models")
    if not show("GET /models", status, body, lambda b: f"{len(b['data'])} models"):
        return 1
    models = [m["id"] for m in body["data"]]
    for m in models:
        print(f"      - {m}")
    model = a.model or models[0]
    print(f"\nusing model: {model}\n")

    msg = [{"role": "user", "content": "Reply with exactly the word: pong"}]
    status, body = call("POST", "/chat/completions", json={"model": model, "messages": msg, "max_tokens": 20})
    show("chat/completions", status, body, lambda b: repr(b["choices"][0]["message"]["content"].strip()))

    schema = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"],
              "additionalProperties": False}
    status, body = call("POST", "/chat/completions", json={
        "model": model, "messages": [{"role": "user", "content": "Return JSON with key answer = 'pong'."}],
        "max_tokens": 50, "response_format": {"type": "json_schema", "json_schema": {"name": "t", "strict": True, "schema": schema}}})
    show("chat/completions + json_schema", status, body, lambda b: repr(b["choices"][0]["message"]["content"].strip()))

    status, body = call("POST", "/responses", json={"model": model, "input": "Reply with exactly the word: pong",
                                                     "max_output_tokens": 20, "store": False})
    resp_ok = show("responses", status, body, lambda b: repr(b.get("output_text") or b["output"][-1]["content"][0]["text"].strip()))

    if a.pdf:
        data = base64.b64encode(a.pdf.read_bytes()).decode()
        if resp_ok:
            status, body = call("POST", "/responses", json={
                "model": model, "max_output_tokens": 60, "store": False,
                "input": [{"role": "user", "content": [
                    {"type": "input_file", "filename": a.pdf.name, "file_data": "data:application/pdf;base64," + data},
                    {"type": "input_text", "text": "What is the title on the first page? Answer in one line."}]}]})
            show("responses + inline input_file PDF", status, body,
                 lambda b: repr((b.get("output_text") or b["output"][-1]["content"][0]["text"]).strip()[:80]))
        status, body = call("POST", "/chat/completions", json={
            "model": model, "max_tokens": 60,
            "messages": [{"role": "user", "content": [
                {"type": "file", "file": {"filename": a.pdf.name, "file_data": "data:application/pdf;base64," + data}},
                {"type": "text", "text": "What is the title on the first page? Answer in one line."}]}]})
        show("chat/completions + file part PDF", status, body,
             lambda b: repr(b["choices"][0]["message"]["content"].strip()[:80]))
        status, body = call("POST", "/files", files={"file": (a.pdf.name, a.pdf.read_bytes(), "application/pdf")},
                            data={"purpose": "user_data"})
        if show("files upload (Files API)", status, body, lambda b: b.get("id", "?")):
            call("DELETE", f"/files/{body['id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
