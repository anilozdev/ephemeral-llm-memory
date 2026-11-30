#!/usr/bin/env python3
"""
Interactive & scriptable Constant-VRAM CLI (`ephemeral-chat` / `python -m ephemeral_memory.cli`).

Streams arbitrary documents, codebases, or 100K+ token logs into O(1) Rust/GPU ephemeral
memory and runs multi-turn chat with automatic rolling-KV eviction.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Iterable, List

from .hooks import load_frozen_llm, setup_device
from .session import EphemeralSession

TEXT_EXTENSIONS = {
    ".txt", ".md", ".py", ".rs", ".toml", ".json", ".yaml", ".yml",
    ".c", ".cpp", ".h", ".hpp", ".js", ".ts", ".tsx", ".go", ".java", ".log",
}
SKIP_DIRS = {".git", "target", "dist", "build", "__pycache__", ".venv", "venv", "node_modules"}


def iter_files_from_paths(paths: Iterable[str]) -> List[Path]:
    out: List[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            out.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in TEXT_EXTENSIONS:
                    if not any(part in SKIP_DIRS for part in child.parts):
                        out.append(child)
    return out


def ingest_paths(session: EphemeralSession, paths: Iterable[str]) -> int:
    files = iter_files_from_paths(paths)
    total_added = 0
    t0 = time.perf_counter()
    for fp in files:
        try:
            content = fp.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if not content.strip():
            continue
        tagged = f"[File: {fp.name}]\n{content}\n"
        added = session.ingest(tagged, reset_first=False)
        total_added += added
    dt = time.perf_counter() - t0
    if total_added > 0:
        tok_s = total_added / max(1e-6, dt)
        st = session.stats()
        print(
            f"[Ingested {len(files)} file(s) | +{total_added:,} tok in {dt:.2f}s ({tok_s:,.0f} tok/s) | "
            f"Total Streamed: {st['streamed_tokens']:,} tok | VRAM: {st['vram_allocated_gib']:.2f} GiB]"
        )
    return total_added


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        prog="ephemeral-chat",
        description="Zero-backprop Constant-VRAM LLM Streaming Chat & Document/Codebase CLI",
    )
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-1.7B", help="Hugging Face model ID")
    parser.add_argument(
        "--ingest",
        nargs="*",
        default=[],
        help="File(s) or directory paths to stream into ephemeral memory at startup",
    )
    parser.add_argument("--kv-budget", type=int, default=384, help="Rolling KV token budget")
    parser.add_argument("--mem-budget", type=int, default=256, help="Retrieved ephemeral memory budget")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Max tokens per response")
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Run a single non-interactive query/chat turn and exit",
    )
    parser.add_argument(
        "--qa",
        action="store_true",
        help="With --prompt, run strict 2-line Bounded-KV QA (`session.answer`) instead of freeform chat",
    )
    args = parser.parse_args()

    device, dtype, hw_str = setup_device()
    print(f"[Hardware] {hw_str} | Loading frozen {args.model}...")
    model, tokenizer = load_frozen_llm(args.model, device=device, dtype=dtype)

    with EphemeralSession(model, tokenizer) as session:
        if args.ingest:
            ingest_paths(session, args.ingest)

        if args.prompt is not None:
            if args.qa:
                ans = session.answer(
                    args.prompt,
                    kv_budget=args.kv_budget,
                    max_new_tokens=args.max_new_tokens,
                )
                print(ans)
            else:
                session.chat(
                    args.prompt,
                    rolling_kv_budget=args.kv_budget,
                    memory_kv_budget=args.mem_budget,
                    max_new_tokens=args.max_new_tokens,
                    stream_callback=lambda chunk: print(chunk, end="", flush=True),
                )
                print()
            st = session.stats()
            print(
                f"\n[Telemetry | Streamed: {st['streamed_tokens']:,} tok | "
                f"Spans: {st['episodic_spans']} | VRAM: {st['vram_allocated_gib']:.2f} GiB | "
                f"Rust RAM: {st['rust_ram_mb']:.2f} MB]"
            )
            return

        print(
            "\n=== Ephemeral Memory Constant-VRAM Chat ===\n"
            "Commands: /ingest <file_or_dir> | /stats | /reset | /quit\n"
        )
        while True:
            try:
                user_in = input("\nYou > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break

            if not user_in:
                continue
            if user_in.lower() in ("/quit", "/exit"):
                break
            if user_in.lower() == "/reset":
                session.reset()
                print("[Session memory cleared.]")
                continue
            if user_in.lower() == "/stats":
                print(session.stats())
                continue
            if user_in.lower().startswith("/ingest "):
                target = user_in[8:].strip().strip("\"'")
                ingest_paths(session, [target])
                continue

            print("Assistant > ", end="", flush=True)
            t0 = time.perf_counter()
            session.chat(
                user_in,
                rolling_kv_budget=args.kv_budget,
                memory_kv_budget=args.mem_budget,
                max_new_tokens=args.max_new_tokens,
                stream_callback=lambda chunk: print(chunk, end="", flush=True),
            )
            dt = time.perf_counter() - t0
            st = session.stats()
            print(
                f"\n  [{dt:.2f}s | Streamed: {st['streamed_tokens']:,} tok | "
                f"Active Vocab: {st['active_vocab_cols']} | VRAM: {st['vram_allocated_gib']:.2f} GiB]"
            )


if __name__ == "__main__":
    main()
