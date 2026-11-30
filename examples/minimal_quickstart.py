#!/usr/bin/env python3
"""
Minimal 10-line quickstart demonstrating zero-backprop ephemeral memory
attached to a frozen Hugging Face CausalLM (`Qwen/Qwen3-1.7B` by default).
"""

import argparse
from ephemeral_memory import EphemeralSession, fingerprint_model, load_frozen_llm, verify_zero_drift


SAMPLE_DOSSIER = (
    "TECHNICAL DOSSIER: HELIOS-9K CRYOGENIC FUSION TESTBED\n"
    "Section 1: Experimental torus 'Helios-9K' uses superconducting coil alloy "
    "'Nb3Sn-V742-Rev9C84' (prototype Helios-4B used 'Nb3Sn-V741-Rev8B12'). "
    "Its high-pressure liquid helium circulation unit was manufactured by contractor 'KryoTech-Nordic-GmbH'.\n"
    + (
        "Auxiliary bus monitors verified nominal voltage regulation across redundant rails while "
        "automated telemetry daemons archived housekeeping frames to magnetoresistive storage. " * 18
    )
    + "\nSection 2: Engineering Directive E-402 states that any machinery built by "
    "KryoTech-Nordic-GmbH must be fitted exclusively with gasket part 'Kalrez-Perfluoro-ZX904'.\n"
    + (
        "Quarterly compliance audits conducted by independent metrology panels confirmed full "
        "adherence to international safety tolerances across all seven regional annexes. " * 18
    )
    + "\nSection 3: Final pre-cooldown inspection is scheduled for Bay 07."
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal EphemeralSession quickstart")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-1.7B")
    args = parser.parse_args()

    model, tokenizer = load_frozen_llm(args.model)
    ref_fp = fingerprint_model(model)

    with EphemeralSession(model, tokenizer) as mem:
        # 1) Streaming Perplexity (Static vs. Zero-Backprop Ephemeral Memory)
        static_stats = mem.eval_perplexity(SAMPLE_DOSSIER, window_len=128, stride=64, use_ephemeral=False)
        ephem_stats = mem.eval_perplexity(SAMPLE_DOSSIER, window_len=128, stride=64, use_ephemeral=True)
        print(
            f"[Streaming PPL] Static: {static_stats['ppl']:.3f} -> "
            f"Ephemeral: {ephem_stats['ppl']:.3f} (Rust CPU: {ephem_stats['rust_cpu_ms']:.2f} ms)"
        )

        # 2) Bounded-KV (kv_budget=384) 2-Hop Question Answering
        n_tok = mem.ingest(SAMPLE_DOSSIER)
        q = "Which exact gasket part is required for the Helios-9K liquid helium circulation unit?"
        ans = mem.answer(q, kv_budget=384)
        print(f"[Bounded-KV 2-Hop QA | {n_tok} doc tokens -> 384 KV budget]\n  Q: {q}\n  A: {ans}")

    drift = verify_zero_drift(model, ref_fp)
    print(f"[Zero-Drift Check] Max weight drift across all frozen parameters: {drift:.6f}")


if __name__ == "__main__":
    main()
