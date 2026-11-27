"""
Example model adapters for score_benchmark.py.

For a local llama.cpp server use llama_server.py instead of the `openai`
adapter below -- it adds a preflight that catches the usual mistake (a server
started without --mmproj, which silently ignores images).

The scorer calls your function with as many of
`(image_path, prompt, sample)` as your signature accepts, and expects a string
containing the claimed function plus a ```latex fenced block.

    python score_benchmark.py --model gemini-2.5-flash \
        --model-fn example_model_fn:gemini
    python score_benchmark.py --model llava-7b --model-fn example_model_fn:ollama
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from urllib import request


def gemini(image_path: str, prompt: str) -> str:
    """Google Gemini via REST.  Needs GEMINI_API_KEY in the environment."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
    image_b64 = base64.b64encode(Path(image_path).read_bytes()).decode()
    body = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/png", "data": image_b64}},
            ]
        }]
    }
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{model}:generateContent?key={key}")
    req = request.Request(url, data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
    with request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read())
    parts = data["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts)


def ollama(image_path: str, prompt: str) -> str:
    """Any model served by a local Ollama.  Needs OLLAMA_MODEL, e.g. llava."""
    base = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    model = os.environ.get("OLLAMA_MODEL")
    if not model:
        raise RuntimeError("set OLLAMA_MODEL, e.g. llava:7b")
    image_b64 = base64.b64encode(Path(image_path).read_bytes()).decode()
    body = json.dumps({"model": model, "prompt": prompt,
                       "images": [image_b64], "stream": False}).encode()
    with request.urlopen(f"{base}/api/generate", data=body, timeout=600) as resp:
        return json.loads(resp.read())["response"]


def openai(image_path: str, prompt: str) -> str:
    """Any OpenAI-compatible vision endpoint (vLLM, LM Studio, OpenAI itself)."""
    key = os.environ.get("OPENAI_API_KEY", "")
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model = os.environ.get("OPENAI_MODEL")
    if not model:
        raise RuntimeError("set OPENAI_MODEL (and OPENAI_BASE_URL for local servers)")
    image_b64 = base64.b64encode(Path(image_path).read_bytes()).decode()
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url",
             "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
        ]}],
        "max_tokens": 2048,
    }).encode()
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = request.Request(f"{base}/chat/completions", data=body, headers=headers)
    with request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read())
    return data["choices"][0]["message"]["content"]
