# ephemeral-llm-memory

**Zero-backprop test-time ephemeral memory engine in Rust (`PyO3`) + PyTorch for frozen LLMs — closes 83.0% of the `Qwen3-1.7B → Qwen3-4B` perplexity gap while running faster than `4B` in 4.5 GiB less VRAM.**

[![Rust](https://img.shields.io/badge/Rust-1.80%2B-DEA584?logo=rust&logoColor=black)](ephemeral_rust/src/lib.rs)
[![PyO3](https://img.shields.io/badge/PyO3-0.23-3776AB?logo=python&logoColor=white)](ephemeral_rust/Cargo.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](llm_rust_fast_bench.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)

![Speed vs Perplexity Pareto Frontier](results/llm_rust_speed_pareto.png)

---

## TL;DR Highlights

- **0-Backprop, 0 Weight Drift (`0.000000`):** Base `Qwen/Qwen3-1.7B` weights stay strictly frozen (`requires_grad=False`). All document-specific memory lives in transient state (<16 MB) and is wiped completely at document boundaries.
- **83.0% of the `1.7B → 4B` Perplexity Gap Closed:** Drops unseen WikiText-2 perplexity (`20` long articles, `40,960` BPE tokens) from `17.896 → 15.328` (vs. `Qwen3-4B` at `14.792`), outperforming standard Okapi BM25 RAG (`16.444`) on **19 / 20** articles without adding a single retrieved token to the KV cache.
- **Faster than `Qwen3-4B` with 4.5 GiB Less VRAM (`3.21 GiB` vs. `7.71 GiB`):**
  - **Strict `Batch=1` Streaming:** `535.3 ms/article` (`1.7B + Rust v3.2`) vs. `642.3 ms/article` (`Qwen3-4B Static`) — cutting adapter overhead **2.6x** compared to Python `v3.1` (`+102.7 ms` vs. `+267.2 ms`).
  - **Batched Sliding Window (`Batch=16`):** `333.4 ms/article` (`>6,140 tok/s`) vs. `732.9 ms/article` (`Qwen3-4B`) — **2.2x faster** end-to-end on AMD Radeon RX 9070 XT (`bfloat16`).
- **Microsecond-Scale Native Rust Fusion:** The compiled `PyO3` + `rustc_hash::FxHashMap` core executes $O(1)$ inverted-index suffix matching, Pitman-Yor discounting, active-vocabulary registration, and sequential Bayesian Model Averaging in **`8.30 ms` total per 2,048-token article** (`~4.0 µs/token`; `7.18 ms` batched).
- **Beat `4B + BM25 RAG` on Bounded-KV Multi-Hop QA:** Under a strict `384`-token KV budget across 36 multi-hop questions, `1.7B + Ephemeral` reaches **`75.0%` Exact Match** (`83.3%` on 2-hop semantic bridges) vs. **`61.1%` EM** (`16.7%` on 2-hop bridges) for `Qwen3-4B + BM25 RAG`.
- **Mechanically Verified Causality:** Future-token corruption tests verify strict token-level causality down to IEEE-754 `float32` rounding (`max_diff = 1.19e-7`, zero future leakage).

---

## How It Works

Instead of running gradient descent on LoRA adapters at test time or stuffing static text chunks into a growing KV cache, `ephemeral-llm-memory` attaches two lightweight, zero-backprop paths to a frozen transformer backbone:

### 1. Subspace Logit-Level Adaptation (Zero KV-Cache Overhead)
1. **`ActiveVocabKWTA` (<16 MB Analytical Fast Weights):** Hidden states (`h_mid` + `h_final`) are projected via a fixed Johnson-Lindenstrauss matrix into a sparse $k$-Winners-Take-All code $s_t \in \mathbb{R}^{1024}$ ($k=32$). Rather than allocating a `[1024, 151936]` matrix for Qwen3's 151K BPE vocabulary, columns are allocated dynamically only for tokens observed in the current stream ($m_{\text{act}} \le 900$) and updated in `torch.no_grad()` via two cone-normalized analytical delta passes (spectral radius $\le 1$).
2. **Native Rust $O(1)$ Token-LCS Pitman-Yor Engine (`ephemeral_rust`):** Built on the insight that Qwen3's `151,936` BPE token IDs fit in 18 bits ($< 2^{18}$), exact `1, 2, 3, 5`-token suffix matches are queried in $O(1)$ cache-resident lookups via `FxHashMap` inverted posting lists. Continuation ambiguity is measured via exact Gini impurity and discounted with hierarchical Pitman-Yor escape probabilities.
3. **Subspace Log-Sum-Exp Algebra:** Every expert distribution decomposes linearly into scaled base probabilities plus sparse document mass:
   $$p_{\text{out}}(t, v) = \beta_t \, p_{\text{base}}(t, v) + q_{\text{sparse}}(t, v)$$
   Computing adapted partition functions and exact Shannon entropies inside the $O(m_{\text{act}})$ active subspace eliminates `[T, 151936]` `float32` clones and GPU boolean-mask host synchronizations, collapsing >1 GB/chunk of memory traffic into a single ~64 KB transfer.
4. **Sequential Bayesian Model Averaging (BMA):** Causal log-loss tracking weights the adapted neural core, consensus semantic $k$NN (`h_final` cosine top-64), conservative Token-LCS, and aggressive Token-LCS experts at every token step prior to observing the ground-truth target.

### 2. Frozen-Key 2-Hop Episodic Retrieval + Entropy/Gini Gate
- **Zero- drift Semantic Retrieval:** Document chunks are indexed using mean+max pooled frozen `h_final` representations from `Qwen3-1.7B` itself (no external embedding model). Under bounded KV budgets, a 2-hop semantic bridge query recovers intermediate entity links that lexical BM25 misses.
- **Full-KV Safety Gate:** During autoregressive QA decoding, logit-level nudging only activates when base model uncertainty is high ($H \ge 0.75\text{ bits}$) *and* document continuation is unambiguous ($\text{Gini} < 0.22$), preserving `<|im_end|>` and deterministic reasoning chains (`0.0%` regression in Full-KV).

---

## Benchmark Results

All experiments were run locally on a single **AMD Radeon RX 9070 XT (16 GiB VRAM, ROCm, `bfloat16`)** with zero training or fine-tuning of the pretrained Qwen3 checkpoints.

### Table 1: Speed, VRAM & Unseen WikiText-2 Perplexity (`20 Articles`, `40,960 BPE Tokens`)

*Window = 256 tokens (`stride = 128`). Note that BM25 RAG uses 384 KV tokens per step (+50% context window), whereas Ephemeral `v3.1`/`v3.2` use strictly 256 KV tokens (0 extra prompt tokens).*

| System & Execution Mode | Active VRAM | Overall PPL ↓ | Rare / OOV PPL ↓ | Latency (`ms/article`) ↓ | Adapter Overhead |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-1.7B` Static *(Stream, Batch=1)* | **3.21 GiB** | `17.896` | `19.229` | `432.6 ms` | — |
| `Qwen3-1.7B` + Okapi BM25 RAG *(+128 KV tok)* | **3.21 GiB** | `16.444` | `17.801` | — | +50% KV window |
| `Qwen3-1.7B` + Python Ephemeral `v3.1` *(Stream)* | **3.21 GiB** | `15.329` | `15.260` | `699.8 ms` | `+267.2 ms` |
| **`Qwen3-1.7B` + Rust `PyO3` `v3.2` *(Stream)*** | **3.21 GiB** | **`15.332`** | **`15.286`** | **`535.3 ms`** | **`+102.7 ms` *(2.6x faster)*** |
| `Qwen3-4B` Static Reference *(Stream, Batch=1)* | `7.71 GiB` | `14.805` | `13.785` | `642.3 ms` | — |
| `Qwen3-1.7B` Static *(Batched Window)* | **3.21 GiB** | `17.893` | `19.229` | `230.2 ms` | — |
| **`Qwen3-1.7B` + Rust `PyO3` `v3.2` *(Batched)*** | **3.21 GiB** | **`15.328`** | **`15.286`** | **`333.4 ms`** | **`+103.2 ms` *(>6,140 tok/s)*** |
| `Qwen3-4B` Static Reference *(Batched Window)* | `7.71 GiB` | `14.792` | `13.787` | `732.9 ms` | — |

- **Pure Rust CPU Fusion Time:** `8.30 ms/article` in `Batch=1` streaming (`7.18 ms/article` batched) across all `2,048` tokens.
- **Invariants:** Causality `max_diff = 0.00000012` | Parameter weight drift = `0.000000`.

---

### Table 2: 36-Question Multi-Hop QA Isolation (`Bounded-KV = 384` vs. `Full-KV`)

![BM25 RAG vs Ephemeral v3.1 Isolation](results/llm_rag_vs_ephemeral_v31.png)

| System (`KV Budget`) | Exact Match (EM) ↑ | Token F1 ↑ | Rare ID / Code ↑ | 2-Hop Bridge ↑ | Math ↑ | Conditional Logic ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1.7B` Truncated (`384` KV) | `22.2%` | `22.2%` | `21.4%` | `0.0%` | `12.5%` | `50.0%` |
| `4B` Truncated (`384` KV) | `25.0%` | `25.0%` | `21.4%` | `0.0%` | `12.5%` | `62.5%` |
| `1.7B` + Okapi BM25 RAG (`384` KV) | `55.6%` | `66.0%` | `100.0%` | `16.7%` | `25.0%` | `37.5%` |
| `4B` + Okapi BM25 RAG (`384` KV) | `61.1%` | `69.7%` | `100.0%` | `16.7%` | `50.0%` | `37.5%` |
| **`1.7B` + Ephemeral `v3.1` (`384` KV)** | **`75.0%`** | **`76.9%`** | **`100.0%`** | **`83.3%`** | **`37.5%`** | **`62.5%`** |
| `1.7B` Full-KV Static *(All Context)* | `83.3%` | `85.2%` | `100.0%` | `100.0%` | `50.0%` | `75.0%` |
| `1.7B` Full-KV + Ephemeral `v3.1` *(Gated)* | `83.3%` | `85.2%` | `100.0%` | `100.0%` | `50.0%` | `75.0%` |
| `4B` Full-KV Static *(Upper Ceiling)* | `94.4%` | `94.4%` | `100.0%` | `100.0%` | `87.5%` | `87.5%` |

---

## Honest Limitations

- **Does not raise the Full-KV reasoning ceiling:** When the entire document already fits cleanly inside the model's attention window (`Full-KV`), ephemeral memory does *not* make a 1.7B model reason like a 4B model on multi-step arithmetic or complex logic (`83.3%` vs. `94.4%` EM). The Entropy/Gini gate ensures it stays out of the way (`0.0%` degradation), rather than inventing reasoning capacity that is not in the frozen weights.
- **Where it shines:** Continuous long-document streaming without inflating the KV cache, rapid zero-shot adaptation to unseen domain terminology/entities/identifiers (OOV PPL `19.229 → 15.286`), and bounded-memory multi-hop recall on VRAM-constrained hardware (`3.21 GiB`).

---

## Quickstart & Reproduction

### Prerequisites
- Python `3.10+`, PyTorch `2.2+` (CUDA or ROCm GPU with `>= 8 GiB` VRAM; `>= 10 GiB` recommended to run the `Qwen3-4B` reference baseline)
- Rust toolchain (`cargo` / `rustc 1.80+`)

### 1. Install Dependencies & Build the Native Rust Extension

```bash
pip install -r requirements.txt

cd ephemeral_rust
RUSTFLAGS="-C target-cpu=native" maturin develop --release
cd ..
```

### 2. Run the Speed, Causality & Perplexity Benchmark (`v3.2` Rust vs. `v3.1` Python vs. `Qwen3-4B`)

```bash
# Full 20-article benchmark (40,960 BPE tokens) + Pareto plot generation
python llm_rust_fast_bench.py --wiki_articles 20

# Quick 2-article smoke & causality check
python llm_rust_fast_bench.py --wiki_articles 2
```

### 3. Run the BM25 RAG vs. Ephemeral Isolation & 36-Question Multi-Hop QA Suite

```bash
python llm_rag_vs_ephemeral_bench.py --wiki_articles 20
```

---

## Repository Structure

```text
├── ephemeral_rust/               # Native Rust (PyO3) O(1) inverted-index suffix & BMA crate
│   ├── Cargo.toml
│   ├── pyproject.toml
│   └── src/lib.rs
├── llm_rust_fast_bench.py        # Subspace GPU + Rust PyO3 v3.2 speed & causality benchmark
├── llm_rag_vs_ephemeral_bench.py # Okapi BM25 RAG vs. Ephemeral v3.1 PPL & 36-Q QA isolation
├── llm_ephemeral_bench.py        # Core Qwen3 loader, hooks, QA harness & v3.0 baseline
├── experiments/                  # Byte-level WikiText-2 lineage prototypes (854K vs. 4.86M)
│   ├── wiki_ephemeral_bench.py
│   └── wiki_ephemeral_v2.py
└── results/                      # Verified benchmark plots & JSON metric summaries
    ├── llm_rust_speed_pareto.png
    ├── llm_rust_speed_v32.json
    ├── llm_rag_vs_ephemeral_v31.png
    └── llm_rag_vs_ephemeral_v31.json
```

## License

Released under the [MIT License](LICENSE).
