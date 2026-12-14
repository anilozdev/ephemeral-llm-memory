"""Minimal client for `ephemeral-serve` using only the stdlib.

Start the server first (loads a real model - needs a free GPU/CPU):

    ephemeral-serve --model Qwen/Qwen3-1.7B

Then:

    python examples/openai_server_example.py
    python examples/openai_server_example.py --stream

No `openai` package needed; with it, the same server works via
OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local").
"""

from __future__ import annotations

import argparse
import json
import urllib.request


def main() -> int:
    parser = argparse.ArgumentParser(description="Ephemeral OpenAI-compatible server client")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--prompt", default="Hello, who are you?")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--stream", action="store_true")
    args = parser.parse_args()

    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": args.prompt}],
        "max_tokens": 256,
        "stream": args.stream,
    }
    req = urllib.request.Request(
        f"{args.base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    if args.api_key:
        req.add_header("Authorization", f"Bearer {args.api_key}")
    with urllib.request.urlopen(req, timeout=600) as resp:
        if args.stream:
            for line in resp:
                line = line.decode().strip()
                if not line.startswith("data:") or "[DONE]" in line:
                    continue
                delta = json.loads(line[5:])["choices"][0].get("delta", {})
                print(delta.get("content", ""), end="", flush=True)
            print()
        else:
            obj = json.load(resp)
            print(obj["choices"][0]["message"]["content"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
