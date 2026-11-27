"""
nail_server.py -- adapter for the local Nail-Qwen3.6 vision server.

Model discovered on the local server (address: NAIL_SERVER_URL in .env)
----------------------------------------------------------------------
    model_alias : nail_qwen3.6_iq4xs
    model_path  : Nail-Qwen3.6-35B-A3B-MTP-UD-IQ4_XS.gguf
    model_ftype : IQ4_XS - 4.25 bpw
    n_ctx       : 73216 tokens (with --mmproj loaded)
    slots       : 1
    vision      : True

Usage with score_benchmark.py
-----------------------------
    python score_benchmark.py --nail
    python score_benchmark.py --nail --ping
    python score_benchmark.py --nail --out-dir results/nail_qwen3.6_iq4xs

Or explicitly:

    python score_benchmark.py --model nail_qwen3.6_iq4xs \
        --model-fn nail_server:nail

VISION IS REQUIRED
------------------
This is a graph-reading benchmark, so the adapter refuses to run against a
server that cannot see images.  `preflight()` checks `/props ->
modalities.vision` once before the first sample and fails with the actual fix
(add `--mmproj <mmproj.gguf>`) rather than letting 50 samples come back
answering from text alone.

There is deliberately no text-only fallback: a run without the image measures
guessing, not vision, and would be indistinguishable from a real score in the
CSV.

Reasoning-model note
--------------------
Nail puts its chain of thought in `reasoning_content` and leaves `content`
empty until it finishes thinking.  `max_tokens` therefore has to cover thinking
*and* the answer; the default here is 8192 rather than the 1200 the generic
llama.cpp adapter uses.

Environment
-----------
Values are read from the repo `.env` file first and then from the real
environment; an exported variable always wins over the file.  The file is
parsed by `llama_server.load_env()`, which runs when this module imports it.

    NAIL_SERVER_URL     REQUIRED. Nail server address (set it in .env)
    NAIL_MODEL          default nail_qwen3.6_iq4xs
    NAIL_MAX_TOKENS     default 8192 (reasoning model needs headroom)
    NAIL_TEMPERATURE    default 0.0 (deterministic benchmark)
    NAIL_TIMEOUT        default 900 s per request
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Make sure code/ is importable so `llama_server` resolves whether this module
# is loaded as `nail_server` or by absolute path.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from llama_server import LlamaServer, LlamaServerError  # noqa: E402

# The server address lives in .env, not here; URL_ENV_VAR names the key.
URL_ENV_VAR = "NAIL_SERVER_URL"
NAIL_MODEL = "nail_qwen3.6_iq4xs"
NAIL_MAX_TOKENS = 8192
NAIL_TIMEOUT = 900


def _env(name: str, default=None):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw


def _server_url(cli_url: str | None = None) -> str:
    """--url flag > NAIL_SERVER_URL (.env or exported) > clear error.

    No hardcoded fallback: pointing this adapter at some other server would
    still produce a plausible-looking CSV for a model that never ran.
    """
    url = cli_url or _env(URL_ENV_VAR, None)
    if not url:
        raise LlamaServerError(
            f"no Nail server URL configured ({URL_ENV_VAR} is unset).\n"
            f"  set it in the repo .env, e.g.\n"
            f"      {URL_ENV_VAR}=http://127.0.0.1:9931\n"
            f"  or export it, or pass --url"
        )
    return url


_SERVER: LlamaServer | None = None


def _server() -> LlamaServer:
    global _SERVER
    if _SERVER is None:
        _SERVER = LlamaServer(
            url=_server_url(),
            model=_env("NAIL_MODEL", NAIL_MODEL),
            max_tokens=int(_env("NAIL_MAX_TOKENS", NAIL_MAX_TOKENS)),
            temperature=float(_env("NAIL_TEMPERATURE", 0.0)),
            timeout=float(_env("NAIL_TIMEOUT", NAIL_TIMEOUT)),
        )
    return _SERVER


def preflight() -> dict:
    """Checked once by score_benchmark.py before the first sample.

    Uses llama_server's own guard, which refuses a vision=false server.  The
    message is rewritten to name this model and this benchmark so the fix is
    obvious; nothing here can be bypassed by an environment variable.
    """
    srv = _server()
    try:
        info = srv.preflight()
    except LlamaServerError as exc:
        if "vision=false" in str(exc):
            raise LlamaServerError(
                f"{NAIL_MODEL} at {srv.url} cannot see images "
                f"(modalities.vision=false).\n"
                "  This is a graph-READING benchmark -- every sample would be "
                "answered from the\n"
                "  prompt alone, which measures guessing rather than vision, so "
                "the run is\n"
                "  refused instead of scored.\n"
                "  fix: restart llama-server with the multimodal projector:\n"
                f"       llama-server -m <{NAIL_MODEL}.gguf> "
                "--mmproj <mmproj-model.gguf> --port <port>\n"
                f"\n  original: {exc}"
            ) from None
        raise
    info["model"] = info.get("model") or NAIL_MODEL
    return info


def nail(image_path: str, prompt: str) -> str:
    """The adapter: --model-fn nail_server:nail"""
    return _server().chat(image_path, prompt)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    import argparse
    import time

    ap = argparse.ArgumentParser(
        description="Nail-Qwen3.6 local vision server adapter -- info / ping",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("cmd", choices=["info", "ping"],
                    help="info = what is this server; ping = one image, raw reply")
    ap.add_argument("--url", default=None,
                    help=f"server URL (default: {URL_ENV_VAR} from .env)")
    ap.add_argument("--image", default=None,
                    help="image for ping (default: ../inputs/graph_001.png)")
    ap.add_argument("--prompt", default="Describe this plot in one sentence.")
    ap.add_argument("--max-tokens", type=int, default=None)
    args = ap.parse_args(argv)

    # precedence: --url flag > NAIL_SERVER_URL (.env or exported) > clear error
    srv = LlamaServer(url=_server_url(args.url),
                      model=_env("NAIL_MODEL", NAIL_MODEL),
                      max_tokens=args.max_tokens
                      or int(_env("NAIL_MAX_TOKENS", NAIL_MAX_TOKENS)),
                      timeout=float(_env("NAIL_TIMEOUT", NAIL_TIMEOUT)))

    try:
        if args.cmd == "info":
            info = srv.describe()
            print(f"url        : {info.get('url')}")
            print(f"model      : {info.get('model')}")
            print(f"path       : {info.get('model_path')}")
            print(f"context    : {info.get('n_ctx')} tokens")
            print(f"slots      : {info.get('slots')}")
            print(f"vision     : {'YES' if info.get('vision') else 'NO'}")
            if not info.get("vision"):
                print("             cannot see images -- a benchmark run against "
                      "this server will be refused")
            return 0

        image = args.image or str(_HERE.parent / "inputs" / "graph_001.png")
        info = _server().preflight()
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
