"""
llama_server.py -- adapter for a local llama.cpp `llama-server`.

Stdlib only: it speaks llama.cpp's OpenAI-compatible HTTP API directly, so
neither the `openai` package nor `llama-cpp-python` has to be installed.

    python score_benchmark.py --model qwen3.6-35b --model-fn llama_server:llama

Vision is the thing to get right.  A multimodal GGUF on its own is *not*
enough -- llama.cpp needs the separate multimodal projector, or the server
silently drops image content and answers from the text alone:

    llama-server -m model.gguf --mmproj mmproj-model.gguf \
                 --host 127.0.0.1 --port 8080 -ngl 999 -c 8192

`preflight()` below checks exactly that (GET /props -> modalities.vision) and
refuses to run a 50-sample benchmark against a server that cannot see, which
otherwise looks like a very bad model rather than a missing flag.

Standalone tools
----------------
    python llama_server.py info
    python llama_server.py ping --image ../inputs/graph_001.png

Environment
-----------
Values are read from the repo `.env` file first and then from the real
environment; an exported variable always wins over the file.  No server
address is baked into this file -- see `.env`.

    LLAMA_SERVER_URL    REQUIRED. llama.cpp server to talk to
    LLAMA_MODEL         model id to send (default: whatever the server reports)
    LLAMA_MAX_TOKENS    default 1200
    LLAMA_TEMPERATURE   default 0.0 (benchmark runs should be deterministic)
    LLAMA_TIMEOUT       default 600 s per request
    LLAMA_API_KEY       optional; sent as "Authorization: Bearer ..."
    LLAMA_ALLOW_NO_VISION  set to 1 to skip the vision check
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# The server address lives in .env, not here, so retargeting the benchmark is a
# config edit rather than a code edit.
URL_ENV_VAR = "LLAMA_SERVER_URL"


def load_env(path: str | Path | None = None) -> dict:
    """Minimal `.env` loader -- stdlib only, no python-dotenv dependency.

    Parses `KEY=VALUE` lines from the repo `.env` into `os.environ` using
    `setdefault`, so a variable that is genuinely exported still beats the
    file.  Blank lines, `#` comments, an optional `export ` prefix and matched
    quotes are all handled.  Returns the pairs found, whether or not they were
    applied.

    Called once at import so that `--model-fn llama_server:llama`, the CLI here
    and `nail_server.py` (which imports this module) all see the same config.
    """
    here = Path(__file__).resolve().parent
    candidates = [Path(path)] if path else [here.parent / ".env",
                                            here / ".env",
                                            Path.cwd() / ".env"]
    loaded: dict[str, str] = {}
    for cand in candidates:
        if not cand.is_file():
            continue
        for raw in cand.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line[:7].lower() == "export ":
                line = line[7:].lstrip()
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            if not key:
                continue
            loaded[key] = value
            os.environ.setdefault(key, value)
        break                      # first .env found wins
    return loaded


load_env()


def _env(name: str, default):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw


class LlamaServerError(RuntimeError):
    pass


def _resolve_url(url: str | None = None) -> str:
    """Explicit argument > LLAMA_SERVER_URL (.env or exported) > clear error.

    There is deliberately no hardcoded fallback address.  Guessing a host means
    a misconfigured run either hangs, or worse, quietly scores whatever model
    happens to be listening somewhere.
    """
    resolved = url or _env(URL_ENV_VAR, None)
    if not resolved:
        raise LlamaServerError(
            f"no llama.cpp server URL configured ({URL_ENV_VAR} is unset).\n"
            f"  set it in the repo .env, e.g.\n"
            f"      {URL_ENV_VAR}=http://127.0.0.1:8080\n"
            f"  or export it, or pass --url"
        )
    return str(resolved).rstrip("/")


class LlamaServer:
    """Minimal client for one llama-server instance (OpenAI-compatible API)."""

    def __init__(self, url: str | None = None, model: str | None = None,
                 max_tokens: int | None = None, temperature: float | None = None,
                 timeout: float | None = None, api_key: str | None = None,
                 retries: int = 2):
        # An explicit url argument beats LLAMA_SERVER_URL.  nail_server passes
        # its own resolved address, so a LLAMA_SERVER_URL in .env cannot hijack
        # that adapter onto a different host.
        self.url = _resolve_url(url)
        self.model = model or _env("LLAMA_MODEL", None)
        self.max_tokens = int(max_tokens if max_tokens is not None
                              else _env("LLAMA_MAX_TOKENS", 1200))
        self.temperature = float(temperature if temperature is not None
                                 else _env("LLAMA_TEMPERATURE", 0.0))
        self.timeout = float(timeout if timeout is not None
                             else _env("LLAMA_TIMEOUT", 600))
        self.api_key = api_key if api_key is not None else _env("LLAMA_API_KEY", None)
        self.retries = retries
        # throughput bookkeeping, handy when a run is slower than expected
        self.stats = {"requests": 0, "failures": 0, "seconds": 0.0,
                      "completion_tokens": 0}

    # ------------------------------------------------------------------ HTTP
    def _request(self, path: str, payload: dict | None = None,
                 timeout: float | None = None) -> dict:
        url = self.url + path
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = None if payload is None else json.dumps(payload).encode()
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                req = urllib.request.Request(url, data=data, headers=headers)
                with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
                    body = r.read().decode("utf-8", "replace")
                return json.loads(body) if body else {}
            except urllib.error.HTTPError as exc:
                # llama.cpp answers 4xx/5xx with {"error": {"message": ...}};
                # surface that instead of a bare "HTTP Error 400".
                detail = ""
                try:
                    err_body = json.loads(exc.read().decode("utf-8", "replace"))
                    detail = err_body.get("error", {}).get("message", "") or ""
                except Exception:
                    pass
                last = LlamaServerError(f"{path} -> HTTP {exc.code}: {detail[:400]}")
                if exc.code < 500:            # a 4xx will not fix itself
                    raise last from None
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                reason = getattr(exc, "reason", exc)
                last = LlamaServerError(f"{url} unreachable: {reason}")
            if attempt < self.retries:
                time.sleep(1.5 * (attempt + 1))
        raise last or LlamaServerError(f"{url}{path} failed")

    # ------------------------------------------------------------- discovery
    def health(self) -> dict:
        return self._request("/health", timeout=10)

    def props(self) -> dict:
        return self._request("/props", timeout=15)

    def server_model(self) -> str | None:
        try:
            data = self._request("/v1/models", timeout=15)
            items = data.get("data") or []
            return items[0].get("id") if items else None
        except Exception:
            return None

    def wait_ready(self, wait: float = 180) -> dict:
        """Poll /health -- llama-server answers nothing until the model is up."""
        deadline = time.time() + wait
        last: Exception | None = None
        while time.time() < deadline:
            try:
                return self.health()
            except Exception as exc:
                last = exc
                time.sleep(2)
        raise LlamaServerError(f"server not ready after {wait:.0f}s: {last}")

    def describe(self) -> dict:
        """Facts about the server, no judgement -- what `info` prints."""
        info: dict = {"url": self.url}
        props = self.props()
        gen = props.get("default_generation_settings", {}) or {}
        info["model_alias"] = props.get("model_alias")
        info["model_path"] = props.get("model_path")
        info["n_ctx"] = gen.get("n_ctx")
        modal = props.get("modalities") or {}
        info["vision"] = bool(modal.get("vision", False))
        info["slots"] = props.get("total_slots")
        if not self.model:
            self.model = self.server_model() or props.get("model_alias") or "llama-server"
        info["model"] = self.model
        return info

    def preflight(self) -> dict:
        """Fail fast, and fail with the actual fix.  Called once by
        score_benchmark.py before the first sample if it can find this function.
        """
        try:
            self.health()
        except Exception as exc:
            raise LlamaServerError(
                f"no llama-server at {self.url} ({exc}).\n"
                f"  start one, e.g.\n"
                f"  llama-server -m model.gguf --mmproj mmproj.gguf "
                f"--host 127.0.0.1 --port {self.url.rsplit(':', 1)[-1]} "
                f"-ngl 999 -c 8192"
            ) from None

        try:
            info = self.describe()
        except Exception as exc:
            print(f"  llama-server: /props unavailable ({exc}); assuming it is fine")
            return {"url": self.url, "model": self.model or "llama-server"}

        if not info["vision"] and os.environ.get("LLAMA_ALLOW_NO_VISION") != "1":
            raise LlamaServerError(
                f"{self.url} reports modalities.vision=false -- it cannot see "
                f"images, so every sample would be answered blind.\n"
                f"  model: {info.get('model_path')}\n"
                f"  fix:   add --mmproj <mmproj-model.gguf> when starting "
                f"llama-server\n"
                f"  or set LLAMA_ALLOW_NO_VISION=1 to run anyway"
            )
        return info

    # -------------------------------------------------------------- generate
    def chat(self, image_path: str, prompt: str, system: str | None = None) -> str:
        img = Path(image_path)
        if not img.exists():
            raise LlamaServerError(f"image not found: {img}")
        b64 = base64.b64encode(img.read_bytes()).decode()
        mime = "image/png" if img.suffix.lower() == ".png" else "image/jpeg"

        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url",
             "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ]
        messages = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": content}]
        payload = {
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": False,
        }
        if self.model:
            payload["model"] = self.model

        t0 = time.time()
        try:
            data = self._request("/v1/chat/completions", payload)
        except Exception:
            self.stats["failures"] += 1
            raise
        dt = time.time() - t0

        choices = data.get("choices") or []
        if not choices:
            raise LlamaServerError(f"no choices in response: {str(data)[:300]}")
        msg = choices[0].get("message") or {}
        text = msg.get("content")
        if text is None or not str(text).strip():
            # Some builds use `text`; reasoning models may put everything in
            # `reasoning_content` and leave `content` empty.
            text = choices[0].get("text") or msg.get("reasoning_content") or ""
        if not str(text).strip():
            finish = choices[0].get("finish_reason")
            raise LlamaServerError(f"empty completion (finish_reason={finish}); "
                                   f"the context may be full or max_tokens too low")

        self.stats["requests"] += 1
        self.stats["seconds"] += dt
        usage = data.get("usage") or {}
        self.stats["completion_tokens"] += int(usage.get("completion_tokens") or 0)
        return str(text)


# ---------------------------------------------------------------------------
# score_benchmark.py entry points
# ---------------------------------------------------------------------------

_SERVER: LlamaServer | None = None


def _server() -> LlamaServer:
    global _SERVER
    if _SERVER is None:
        _SERVER = LlamaServer()
    return _SERVER


def preflight() -> dict:
    """score_benchmark calls this once up front when the adapter exposes it."""
    return _server().preflight()


def llama(image_path: str, prompt: str) -> str:
    """The adapter: --model-fn llama_server:llama"""
    return _server().chat(image_path, prompt)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["info", "ping"],
                    help="info = query the server; ping = one image, raw reply")
    ap.add_argument("--url", default=None,
                    help=f"server URL (default: {URL_ENV_VAR} from .env)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--image", default=None, help="image for ping "
                    "(default: ../inputs/graph_001.png)")
    ap.add_argument("--prompt", default="Describe this plot in one sentence.")
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=None)
    ap.add_argument("--wait", type=float, default=0,
                    help="wait up to N seconds for the server to come up")
    args = ap.parse_args(argv)

    srv = LlamaServer(url=args.url, model=args.model, max_tokens=args.max_tokens,
                      timeout=args.timeout)
    try:
        if args.wait:
            srv.wait_ready(args.wait)
        if args.cmd == "info":
            try:
                srv.health()
            except Exception as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 1
            info = srv.describe()          # facts only; does not refuse a blind server
            print(f"url        : {info.get('url')}")
            print(f"model      : {info.get('model')}")
            print(f"alias      : {info.get('model_alias')}")
            print(f"path       : {info.get('model_path')}")
            print(f"context    : {info.get('n_ctx')} tokens")
            print(f"slots      : {info.get('slots')}")
            print(f"vision     : {'YES' if info.get('vision') else 'NO'}")
            if not info.get("vision"):
                print("             this server cannot see images; a benchmark run "
                      "against it will be refused (see --mmproj)")
            return 0

        image = args.image or str(Path(__file__).resolve().parent.parent
                                  / "inputs" / "graph_001.png")
        info = srv.preflight()
        print(f"model {info.get('model')}  vision={info.get('vision')}  "
              f"n_ctx={info.get('n_ctx')}")
        print(f"image: {image}")
        t0 = time.time()
        text = srv.chat(image, args.prompt)
        print(f"--- reply ({time.time() - t0:.1f}s) ---")
        print(text)
        print(f"--- {len(text)} chars ---")
        return 0
    except LlamaServerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
