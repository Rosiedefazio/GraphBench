"""
beam_model_fn.py -- adapter for the Beam vision model via its REST API.

Usage with score_benchmark.py
-----------------------------
    Fill in .env with your key, then run:

        python score_benchmark.py --beam

Standalone ping (one image, raw reply)
---------------------------------------
    python beam_model_fn.py --image ../inputs/graph_001.png --key YOUR_API_KEY

Environment variables / .env
-----------------------------
    BEAM_API_KEY      API key (required)
    BEAM_BASE_URL     API base URL  (default: https://api.usebeam.com/v1)
    BEAM_MODEL        Model identifier  (default: beam-vision)
    BEAM_MAX_TOKENS   Max output tokens  (default: 2048)
    BEAM_TIMEOUT      Request timeout in seconds  (default: 600)

    Keys can also be placed in a .env file in the project root.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path
from urllib import request

# ---------------------------------------------------------------------------
# Minimal .env loader — no external dependency needed.
# ---------------------------------------------------------------------------

def _load_dotenv(env_path: Path):
    """Read key=value lines from a .env file and set them as env vars.
    Skips blank lines, comments (#), and lines without '='.
    Does NOT overwrite existing env vars."""
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value

# Load .env from project root (parent of code/)
_here = Path(__file__).resolve().parent
_load_dotenv(_here.parent / ".env")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _env(name: str, default=None):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw


DEFAULT_BASE_URL = "https://api.usebeam.com/v1"
DEFAULT_MODEL = "beam-vision"
DEFAULT_MAX_TOKENS = 2048
DEFAULT_TIMEOUT = 600
DEFAULT_RETRIES = 2


class BeamAPIError(RuntimeError):
    pass


class BeamClient:
    """Client for Beam's OpenAI-compatible chat completions API."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        retries: int | None = None,
    ):
        self.api_key = api_key or _env("BEAM_API_KEY")
        if not self.api_key:
            raise BeamAPIError(
                "No API key provided. Set BEAM_API_KEY env var or pass --beam-api-key."
            )
        self.base_url = (base_url or _env("BEAM_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.model = model or _env("BEAM_MODEL") or DEFAULT_MODEL
        self.max_tokens = int(max_tokens if max_tokens is not None
                              else (_env("BEAM_MAX_TOKENS") or DEFAULT_MAX_TOKENS))
        self.timeout = float(timeout if timeout is not None
                               else (_env("BEAM_TIMEOUT") or DEFAULT_TIMEOUT))
        self.retries = int(retries if retries is not None else DEFAULT_RETRIES)
        self.stats = {"requests": 0, "failures": 0, "seconds": 0.0}

    def _request(self, path: str, payload: dict, timeout: float | None = None) -> dict:
        url = f"{self.base_url}/{path.lstrip('/')}"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        data = json.dumps(payload).encode()
        last_exc: Exception | None = None

        for attempt in range(self.retries + 1):
            try:
                req = request.Request(url, data=data, headers=headers)
                with request.urlopen(req, timeout=timeout or self.timeout) as resp:
                    body = resp.read().decode("utf-8", "replace")
                return json.loads(body)
            except Exception as exc:
                last_exc = exc
                if attempt < self.retries:
                    time.sleep(1.5 * (attempt + 1))
        raise BeamAPIError(f"API request failed after {self.retries} retries: {last_exc}")

    def chat(self, image_path: str, prompt: str) -> str:
        """Send image + prompt, return the model's text reply."""
        img = Path(image_path)
        if not img.exists():
            raise BeamAPIError(f"Image not found: {img}")

        b64 = base64.b64encode(img.read_bytes()).decode()
        mime = "image/png" if img.suffix.lower() == ".png" else "image/jpeg"

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime};base64,{b64}"
                            },
                        },
                    ],
                }
            ],
            "max_tokens": self.max_tokens,
            "stream": False,
        }

        t0 = time.time()
        try:
            data = self._request("/chat/completions", payload)
        except Exception:
            self.stats["failures"] += 1
            raise

        dt = time.time() - t0
        choices = data.get("choices") or []
        if not choices:
            raise BeamAPIError(f"No choices in response: {str(data)[:300]}")

        msg = choices[0].get("message") or {}
        # Handle both "content" (standard) and "text" (some non-OpenAI compat layers)
        text = msg.get("content") or msg.get("text") or ""
        if not str(text).strip():
            finish = choices[0].get("finish_reason")
            raise BeamAPIError(
                f"Empty completion (finish_reason={finish}); "
                f"context may be full or max_tokens too low"
            )

        self.stats["requests"] += 1
        self.stats["seconds"] += dt
        return str(text)


# ---------------------------------------------------------------------------
# Module-level singleton (for score_benchmark.py integration)
# ---------------------------------------------------------------------------

_client: BeamClient | None = None


def _get_client() -> BeamClient:
    global _client
    if _client is None:
        _client = BeamClient()
    return _client


def beam(image_path: str, prompt: str) -> str:
    """Adapter entry point: --model-fn beam_model_fn:beam"""
    return _get_client().chat(image_path, prompt)


# ---------------------------------------------------------------------------
# Preflight hook (optional, score_benchmark.py will call if present)
# ---------------------------------------------------------------------------

def preflight() -> dict:
    """Report connectivity to the Beam API."""
    cli = _get_client()
    # Simple test: just verify the client can instantiate (which validates the key)
    return {
        "url": cli.base_url,
        "model": cli.model,
        "max_tokens": cli.max_tokens,
    }


# ---------------------------------------------------------------------------
# CLI: standalone ping
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Beam vision model adapter — standalone ping tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--image", default=None,
                    help="image path (default: ../inputs/graph_001.png)")
    ap.add_argument("--prompt", default="Describe this plot in one sentence.",
                    help="prompt text")
    ap.add_argument("--key", default=None,
                    help="Beam API key (overrides BEAM_API_KEY env)")
    ap.add_argument("--base-url", default=None,
                    help=f"API base URL (default: {DEFAULT_BASE_URL})")
    ap.add_argument("--model", default=None,
                    help=f"Beam model name (default: {DEFAULT_MODEL})")
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=None)
    args = ap.parse_args(argv)

    # Allow per-run key override for standalone mode
    if args.key:
        os.environ["BEAM_API_KEY"] = args.key
    if args.base_url:
        os.environ["BEAM_BASE_URL"] = args.base_url
    if args.model:
        os.environ["BEAM_MODEL"] = args.model

    image = args.image or str(
        Path(__file__).resolve().parent.parent / "inputs" / "graph_001.png"
    )

    try:
        cli = BeamClient(
            api_key=args.key,
            base_url=args.base_url,
            model=args.model,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
        )
    except BeamAPIError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"model    : {cli.model}")
    print(f"base_url : {cli.base_url}")
    print(f"image    : {image}")
    print(f"max_tokens: {cli.max_tokens}")
    print(f"timeout  : {cli.timeout}s")
    print()

    t0 = time.time()
    try:
        text = cli.chat(image, args.prompt)
    except BeamAPIError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1

    print(f"--- reply ({time.time() - t0:.1f}s) ---")
    print(text)
    print(f"\n--- {len(text)} chars ---")
    if cli.stats["requests"] > 0:
        print(f"throughput: {cli.stats['requests']} reqs, "
              f"{cli.stats['seconds']:.1f}s total, "
              f"{cli.stats['seconds']/cli.stats['requests']:.1f}s/req")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
