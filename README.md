# ephemeral-llm-memory

**Zero-backprop test-time ephemeral memory engine in Rust (`PyO3`) + PyTorch for frozen LLMs — closes 83.0% of the `Qwen3-1.7B → Qwen3-4B` perplexity gap while running faster than `4B` in 4.5 GiB less VRAM.**

[![Rust](https://img.shields.io/badge/Rust-1.80%2B-DEA584?logo=rust&logoColor=black)](ephemeral_rust/src/lib.rs)
[![PyO3](https://img.shields.io/badge/PyO3-0.24-3776AB?logo=python&logoColor=white)](ephemeral_rust/Cargo.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](ephemeral_memory/engine.py)
[![Version](https://img.shields.io/badge/Release-v0.2.0-2563EB.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)

![Speed vs Perplexity Pareto Frontier](results/llm_rust_speed_pareto.png)

---

## Intuition & When to Use It

Standard RAG stuffs 1–3 static text snippets into your prompt, inflating the KV cache while missing global terminology shifts and multi-hop entity bridges. Test-time LoRA updates model weights via backpropagation, risking drift and latency spikes.

**`ephemeral-llm-memory` takes a third path:** it keeps the LLM **100% frozen** (`0` backprop, `0.000000` weight drift) inside a small, fixed KV window (`256–384` tokens) while running a **<16 MB transient sidecar** in Rust (`PyO3`) + GPU subspace algebra. As tokens stream past, the sidecar tracks active-vocabulary fast weights, exact $O(1)$ multi-token suffix statistics, and frozen-hidden-state 2-hop passage links — then wipes itself clean at the end of the session.

- **Use it when:** you are **VRAM-constrained** (`3.2 GiB` vs. `7.7 GiB`), streaming long documents/codebases with a bounded KV cache, adapting on the fly to unseen domain identifiers/entities, or answering multi-hop questions over evicted context without deploying a separate embedding model.
- **Skip it when:** your entire prompt already fits comfortably inside Full-KV attention and your bottleneck is pure abstract math/logic ceiling rather than memory or OOV adaptation.

```mermaid
flowchart LR
    Doc["Streaming Document / Context"] --> LLM["Frozen CausalLM (256-384 KV Budget)"]
    LLM -->|"h_mid + h_final (Forward Hooks)"| Enc["Dual-Layer Encoder (bfloat16)"]
    Enc -->|"Sparse Cones s_t"| KWTA["ActiveVocabKWTA (<16 MB GPU Fast Weights)"]
    Enc -->|"Frozen Token Keys"| Ret["2-Hop MaxSim + Rare-IDF Span Index"]
    Doc -->|"Token IDs"| Rust["RustEphemeralCore (PyO3 FxHashMap O(1) LCS + BMA)"]
    LLM -->|"Raw Logits"| Gate["Subspace LSE & Entropy / Gini Safety Gate"]
    KWTA --> Gate
    Rust --> Gate
    Ret -->|"Top Spans (Bounded-KV QA)"| LLM
    Gate --> Out["Adapted Next-Token Distribution (0 Weight Drift)"]
```

---

## 10-Line Python Quickstart (`ephemeral_memory` SDK)

```python
from ephemeral_memory import EphemeralSession, load_frozen_llm

model, tokenizer = load_frozen_llm("Qwen/Qwen3-1.7B")

with EphemeralSession(model, tokenizer) as mem:
    # 1) Bounded-KV (384 tokens) multi-hop QA over a long document
    mem.ingest(long_technical_document)
    answer = mem.answer("Which exact gasket part is required for the helium circulation unit?", kv_budget=384)

    # 2) Strictly causal streaming perplexity evaluation
    ppl_stats = mem.eval_perplexity(unseen_article_text, window_len=256, stride=128)
```

Run the self-contained example directly:
```bash
python examples/minimal_quickstart.py
```

---

## TL;DR Highlights

- **0-Backprop, 0 Weight Drift (`0.000000`):** Verified across `Qwen3ForCausalLM`, `LlamaForCausalLM` (`SmolLM2`), and `GPTNeoXForCausalLM` (`Pythia`) via exact `float64` parameter fingerprinting before and after every benchmark.
- **83.0% of the `Qwen3-1.7B → 4B` Perplexity Gap Closed:** Drops unseen WikiText-2 perplexity (`20` articles, `40,960` tokens) from `17.896 → 15.328` (vs. `Qwen3-4B` at `14.792`), beating Okapi BM25 RAG (`16.444`) on **19 / 20** articles without adding a single token to the KV cache.
- **Faster than `Qwen3-4B` in 4.5 GiB Less VRAM (`3.21 GiB` vs. `7.71 GiB`):**
  - **Strict `Batch=1` Streaming:** `535.3 ms/article` (`1.7B + Rust v3.2`) vs. `642.3 ms/article` (`Qwen3-4B Static`) — **2.6x lower adapter overhead** than Python `v3.1`.
  - **Batched Sliding Window (`Batch=16`):** `333.4 ms/article` (`>6,140 tok/s`) vs. `732.9 ms/article` (`Qwen3-4B`) — **2.2x faster** on AMD Radeon RX 9070 XT (`bfloat16`).
  - **Pure Rust CPU Fusion:** `8.30 ms` total per 2,048-token article (`~4.0 µs/token`).
- **Zero-Tuning Generalization (`60 / 60` Articles Improved):** With **zero hyperparameter changes**, default `EphemeralConfig()` improves streaming perplexity on **20/20** WikiText-2 articles each across `Qwen3-1.7B` (`-15.32%`), `Pythia-1.4B` (`-6.52%`), and `SmolLM2-1.7B` (`-3.55%`), plus unseen Python stdlib source modules (`9/10` modules on `Qwen3-1.7B`, `-3.77%`).
- **Validated on Public `HotpotQA` (`N=80` Validation) & Technical Multi-Hop QA:**
  - On **36 controlled multi-hop dossier questions** (`kv_budget=384`), `1.7B + Ephemeral` hits **`75.0%` EM** (`83.3%` on zero-overlap 2-hop bridges) vs. `61.1%` EM (`16.7%` 2-hop) for `4B + BM25 RAG`.
  - On **80 official `HotpotQA` (`distractor`) validation items** (`avg 1,472 tokens`, `kv_budget=384`), `Qwen3-1.7B + Ephemeral v3.2` matches `Qwen3-4B + BM25 RAG` (`41.2%` EM vs. `30.0%` truncated) while achieving **higher 2-hop gold paragraph recall than BM25** on both `Qwen3-1.7B` (`66.2%` vs. `63.7%`) and `SmolLM2-1.7B` (`65.0%` vs. `63.7%`), with **`0.0%` Full-KV regression** (`52.5% → 52.5%` EM).
- **Mechanically Verified Causality:** Future-token corruption tests confirm zero future leakage down to IEEE-754 `float32` rounding (`max_diff = 1.19e-7`).

---

## How It Works

### 1. Subspace Logit-Level Adaptation (Zero KV-Cache Overhead)
1. **`ActiveVocabKWTA` (<16 MB Analytical Fast Weights):** Dual-layer hidden states (`layers[L//2]` + final norm) are projected into a sparse $k$-Winners-Take-All cone $s_t \in \mathbb{R}^{2048}$ ($k=48$). Columns are allocated dynamically *only* for unique tokens observed in the current document ($M_{\text{act}} \le 4096$) and updated in `torch.no_grad()` via two cone-normalized analytical Softmax-Delta passes (spectral radius $\le 1$).
2. **Native Rust $O(1)$ Token-LCS Pitman-Yor Engine (`ephemeral_rust`):** Exact `1, 2, 3, 5`-token suffix matches are queried in $O(1)$ L1/L2 cache lookups via `rustc_hash::FxHashMap` inverted posting lists. Continuation ambiguity is measured via exact Gini impurity and discounted with hierarchical Pitman-Yor escape probabilities.
3. **Subspace Log-Sum-Exp Algebra:** Every expert distribution decomposes linearly into scaled base probabilities plus sparse document mass:
   $$p_{\text{out}}(t, v) = \beta_t \, p_{\text{base}}(t, v) + q_{\text{sparse}}(t, v)$$
   Computing adapted partition functions and exact Shannon entropies inside the $O(M_{\text{act}})$ active subspace eliminates `[T, V]` `float32` clones and GPU boolean-mask host syncs.
4. **Sequential Bayesian Model Averaging (BMA):** Causal log-likelihood tracking continuously reweights `[Base+kWTA, Semantic-kNN, Conservative-PY, Aggressive-PY]` every 64 tokens. **Why this makes hyperparameters robust:** if `py_alpha_cons` is set higher or lower, BMA automatically shifts posterior mass between the conservative and aggressive experts online.

### 2. Frozen-Key 2-Hop Episodic Retrieval + Decoding Safety Gate
- **Zero-Embedder 2-Hop Bridge Retrieval:** Overlapping document spans are indexed using frozen `h_final` sub-vectors (ColBERT-style token MaxSim + rare-token IDF) with adjacent-span Non-Maximum Suppression. Hop 1 locates the primary anchor span; Hop 2 extracts discriminative bridge tokens from Hop 1 to retrieve secondary rule/fact spans even when they share zero keywords with the question.
- **Reasoning-Preserving Safety Gate:** During autoregressive QA generation, logit nudging is strictly disabled during `Reasoning:` steps (`in_final_answer=False`) and whenever the model is confident ($H < 1.35\text{ bits}$ or $p_{\max} > 0.65$). Inside `Final Answer:`, suffix locking requires either an exact `3`-token match or $\ge 2$ consistent occurrences (`Gini < 0.22`) within active context — eliminating single-sample `N=1` distractor illusions (`0.0%` Full-KV regression on both technical QA and `HotpotQA`).

---

## Benchmark Results

All experiments were executed locally on a single **AMD Radeon RX 9070 XT (16 GiB VRAM, ROCm, `bfloat16`)** with frozen pretrained Hugging Face checkpoints.

### Table 1: Speed, VRAM & Unseen WikiText-2 Perplexity (`20 Articles`, `40,960 BPE Tokens`)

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

---

### Table 2: Zero-Tuning Cross-Model, Sensitivity & Public `HotpotQA` Evaluation (`v0.2`)

![v0.2 Generalization, Sensitivity & HotpotQA](results/v02_generalization_hotpotqa.png)

#### 2A. Zero-Tuning Cross-Architecture & Cross-Domain Perplexity (`EphemeralConfig()` Defaults Untouched)

| Frozen Backbone | Architecture & Vocab | WikiText-2 Static → Ephem PPL | Wiki Win Rate | Python Stdlib Static → Ephem PPL | Code Win Rate | Weight Drift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3-1.7B` | `Qwen3` (`151,936`) | `18.362 → 15.548` (**`-15.32%`**) | **`20 / 20`** | `6.306 → 6.069` (**`-3.77%`**) | **`9 / 10`** | `0.000000` |
| `EleutherAI/pythia-1.4b` | `GPT-NeoX` (`50,304`) | `14.686 → 13.729` (**`-6.52%`**) | **`20 / 20`** | `4.191 → 4.160` (**`-0.72%`**) | `6 / 10` | `0.000000` |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | `Llama` (`49,152`) | `10.131 → 9.772` (**`-3.55%`**) | **`20 / 20`** | `4.383 → 4.370` (`-0.30%`) | `5 / 10` | `0.000000` |

> *Note on base vs. instruction-tuned logits:* Pretrained base models (`Qwen3-1.7B`, `Pythia-1.4B`) carry calibrated token entropies and exhibit larger relative PPL reductions (`-6.5%` to `-15.3%`) than post-RLHF chat checkpoints (`SmolLM2-1.7B-Instruct`, `-3.55%`), whose sharpened softmax distributions trigger entropy-scaled priors more conservatively — yet all **60 / 60** unseen WikiText-2 articles improve across all three families.

#### 2B. Hyperparameter Sensitivity Sweep (`±50%` Perturbations on `Qwen3-1.7B`, `10` WikiText-2 Articles)

| Perturbation | Static PPL | Default (`15.027`) | `alpha_c = 1.3` | `alpha_c = 4.0` | `bma_eta = 0.10` | `bma_eta = 0.50` | `kwta_k = 24` | `kwta_k = 96` | `lr_sp = 0.60` | `lr_sp = 1.80` | **No BMA (`eta = 0`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **WikiText-2 PPL ↓** | `17.468` | **`15.027`** | `15.030` | `15.023` | `14.958` | `15.073` | `15.058` | `15.025` | `15.108` | `15.001` | `15.670` |

Varying `py_alpha_cons` across a **3x range (`1.3 → 4.0`)** changes PPL by only **`0.007`**, and every `±50%` perturbation across all four parameters stays within `[14.958, 15.108]` (retaining **>96.7%** of the PPL gain). Disabling Sequential BMA (`eta = 0`) costs `+0.643` PPL, confirming that online BMA is the mechanism absorbing hyperparameter sensitivity.

#### 2C. Public `HotpotQA` Validation (`distractor`, `N = 80` Multi-Hop Examples, Avg `1,472` Tokens, `KV Budget = 384`)

| System & KV Regime | Answer EM ↑ | Answer Token F1 ↑ | 2-Hop Gold Paragraph Recall ↑ |
| :--- | :---: | :---: | :---: |
| `Qwen3-1.7B` Truncated (`384` KV) | `30.0%` | `41.2%` | `35.0%` |
| `Qwen3-1.7B` + Okapi BM25 RAG (`384` KV) | `41.2%` | `49.4%` | `63.7%` |
| **`Qwen3-1.7B` + Ephemeral `v3.2` (`384` KV, 0-BP)** | **`41.2%`** | **`47.6%`** | **`66.2%`** |
| `Qwen3-4B` + Okapi BM25 RAG (`384` KV, `7.71 GiB`) | `41.2%` | `48.3%` | `63.7%` |
| `SmolLM2-1.7B` Truncated (`384` KV) | `8.8%` | `19.1%` | `33.8%` |
| `SmolLM2-1.7B` + Okapi BM25 RAG (`384` KV) | `12.5%` | `19.7%` | `63.7%` |
| **`SmolLM2-1.7B` + Ephemeral `v3.2` (`384` KV, 0-BP)** | `11.2%` | **`20.5%`** | **`65.0%`** |
| `Qwen3-1.7B` Full-KV Static *(All 10 Paragraphs)* | `52.5%` | `60.9%` | `100.0%` |
| **`Qwen3-1.7B` Full-KV + Ephemeral `v3.2` *(Gated)*** | **`52.5%`** *(0.0% loss)* | **`60.9%`** | `100.0%` |

---

### Table 3: 36-Question Technical Multi-Hop & Zero-Overlap Alias Isolation (`Bounded-KV = 384` vs. `Full-KV`)

![BM25 RAG vs Ephemeral v3.1 Isolation](results/llm_rag_vs_ephemeral_v31.png)

| System (`KV Budget`) | Exact Match (EM) ↑ | Token F1 ↑ | Rare ID / Code ↑ | 2-Hop Semantic Bridge ↑ | Math ↑ | Conditional Logic ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1.7B` Truncated (`384` KV) | `22.2%` | `22.2%` | `21.4%` | `0.0%` | `12.5%` | `50.0%` |
| `4B` Truncated (`384` KV) | `25.0%` | `25.0%` | `21.4%` | `0.0%` | `12.5%` | `62.5%` |
| `1.7B` + Okapi BM25 RAG (`384` KV) | `55.6%` | `66.0%` | `100.0%` | `16.7%` | `25.0%` | `37.5%` |
| `4B` + Okapi BM25 RAG (`384` KV) | `61.1%` | `69.7%` | `100.0%` | `16.7%` | `50.0%` | `37.5%` |
| **`1.7B` + Ephemeral `v3.1` (`384` KV)** | **`75.0%`** | **`76.9%`** | **`100.0%`** | **`83.3%`** | **`37.5%`** | **`62.5%`** |
| `1.7B` Full-KV Static *(All Context)* | `83.3%` | `85.2%` | `100.0%` | `100.0%` | `50.0%` | `75.0%` |
| `1.7B` Full-KV + Ephemeral *(Gated)* | `83.3%` | `85.2%` | `100.0%` | `100.0%` | `50.0%` | `75.0%` |
| `4B` Full-KV Static *(Upper Ceiling)* | `94.4%` | `94.4%` | `100.0%` | `100.0%` | `87.5%` | `87.5%` |

---

## Honest Limitations

- **Does not raise the Full-KV reasoning ceiling:** When all context already fits in attention (`Full-KV`), ephemeral memory does *not* turn a 1.7B model into a 4B reasoner (`83.3%` vs. `94.4%` EM on technical dossiers; `52.5%` vs. `52.5%` on `HotpotQA`). The safety gate ensures `0.0%` degradation rather than fabricating reasoning capacity absent from the frozen weights.
- **Lexical vs. semantic-bridge regimes:** On standard Wikipedia questions where bridge titles overlap lexically with the query (`HotpotQA`), `1.7B + Ephemeral` edges out `BM25` on 2-hop passage recall (`66.2%` vs. `63.7%`) and matches `4B + BM25` in EM (`41.2%`). Its largest QA advantage (`83.3%` vs. `16.7%`) appears on **indirect semantic/vendor alias bridges** and **rare multi-token technical identifiers** where keyword BM25 fails.

---

## Installation & Reproduction

### Prerequisites
- Python `3.10+`, PyTorch `2.2+` (CUDA or ROCm GPU), Rust toolchain (`rustc 1.80+`)

### 1. Build the Native Rust Core & Install the Python Package

```bash
pip install -r requirements.txt

# Inside a virtualenv / conda env:
cd ephemeral_rust && RUSTFLAGS="-C target-cpu=native" maturin develop --release && cd ..
pip install -e . --no-deps

# Or without a virtualenv (global Python):
cd ephemeral_rust && maturin build --release -o dist && pip install dist/*.whl && cd ..
pip install -e . --no-deps
```

### 2. Reproduce All Benchmarks

```bash
# 10-line SDK quickstart (streaming PPL + bounded-KV 2-hop QA + zero-drift check)
python examples/minimal_quickstart.py

# v3.2 Rust vs. Python vs. Qwen3-4B speed, causality & WikiText-2 Pareto benchmark
python llm_rust_fast_bench.py --wiki_articles 20

# v0.2 Zero-tuning cross-model (Qwen3, SmolLM2/Llama, Pythia/GPT-NeoX), sensitivity & HotpotQA (N=80)
python v02_generalization_and_hotpotqa_bench.py --wiki_articles 20 --sens_articles 10 --hotpot_n 80

# Controlled 36-question BM25 RAG vs. Ephemeral multi-hop isolation suite
python llm_rag_vs_ephemeral_bench.py --wiki_articles 20
```

---

## Repository Structure

```text
├── ephemeral_memory/                        # Clean Python SDK (`EphemeralSession`, hooks, engine, BM25)
│   ├── __init__.py
│   ├── engine.py
│   ├── hooks.py
│   ├── session.py
│   └── bm25.py
├── ephemeral_rust/                          # Native Rust (PyO3) O(1) inverted-index suffix & BMA crate
│   ├── Cargo.toml
│   ├── pyproject.toml
│   └── src/lib.rs
├── examples/
│   └── minimal_quickstart.py                # Minimal plug-and-play inference & 2-hop QA example
├── v02_generalization_and_hotpotqa_bench.py # Cross-model, sensitivity & HotpotQA (N=80) benchmark
├── llm_rust_fast_bench.py                   # Subspace GPU + Rust PyO3 v3.2 speed & causality benchmark
├── llm_rag_vs_ephemeral_bench.py            # Okapi BM25 RAG vs. Ephemeral PPL & 36-Q QA isolation
├── llm_ephemeral_bench.py                   # Core Qwen3 loader, hooks, QA harness & v3.0 baseline
├── experiments/                             # Byte-level WikiText-2 lineage prototypes (854K vs. 4.86M)
│   ├── wiki_ephemeral_bench.py
│   └── wiki_ephemeral_v2.py
└── results/                                 # Verified benchmark plots & JSON metric summaries
    ├── llm_rust_speed_pareto.png
    ├── llm_rust_speed_v32.json
    ├── v02_generalization_hotpotqa.png
    ├── v02_generalization_hotpotqa.json
    ├── llm_rag_vs_ephemeral_v31.png
    └── llm_rag_vs_ephemeral_v31.json
```

## License

Released under the [MIT License](LICENSE).
