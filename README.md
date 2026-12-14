# ephemeral-llm-memory

**Zero-backprop test-time ephemeral memory engine in Rust (`PyO3`) + PyTorch for frozen LLMs — streams `100K+` tokens in constant `3.46 GiB` VRAM and closes 83.0% of the `Qwen3-1.7B → Qwen3-4B` perplexity gap faster than `4B`.**

[![Build Wheels](https://github.com/anilozdev/ephemeral-llm-memory/actions/workflows/wheels.yml/badge.svg)](https://github.com/anilozdev/ephemeral-llm-memory/actions/workflows/wheels.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anilozdev/ephemeral-llm-memory/blob/main/notebooks/quickstart_colab.ipynb)
[![Rust](https://img.shields.io/badge/Rust-1.80%2B-DEA584?logo=rust&logoColor=black)](ephemeral_rust/src/lib.rs)
[![PyO3](https://img.shields.io/badge/PyO3-0.24-3776AB?logo=python&logoColor=white)](ephemeral_rust/Cargo.toml)
[![Release](https://img.shields.io/badge/Release-v0.3.0-2563EB.svg)](https://github.com/anilozdev/ephemeral-llm-memory/releases/tag/v0.3.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)

![v0.3 102,400-Token Constant-VRAM & 2-Hop Needle Benchmark](results/v03_100k_constant_vram.png)

![Speed vs Perplexity Pareto Frontier](results/llm_rust_speed_pareto.png)

---

## Intuition & When to Use It

Standard Full-KV attention balloons VRAM linearly (`>14 GiB` KV cache alone at `100K` tokens) while quadratic attention stalls throughput. Standard RAG stuffs 1–3 static text snippets into your prompt, missing global terminology shifts and multi-hop entity bridges. Test-time LoRA modifies model weights via backpropagation, risking drift and latency spikes.

**`ephemeral-llm-memory` takes a third path:** it keeps the LLM **100% frozen** (`0` backprop, `0.000000` weight drift) inside a tiny, fixed KV window (`256–384` tokens) while running an **$O(1)$ constant-memory sidecar** in Rust (`PyO3`) + GPU subspace ring buffers. As `100,000+` tokens stream past, older KV context evicts into Clock-LRU active-vocabulary fast weights, an $O(1)$ 64-bit 3-gram + bounded-unigram Rust index, and a vectorized GPU 2-hop passage ring — keeping total VRAM flat at **`3.46 GiB`** forever.

- **Use it when:** you are **VRAM-constrained** (`3.46 GiB` flat at `102.4K` tokens vs. `14.14+ GiB` Full-KV), streaming long documents/logs/codebases, running multi-turn local chat without KV bloat (`ephemeral-chat`), or answering multi-hop questions over evicted context without deploying a separate embedding model.
- **Skip it when:** your entire prompt already fits comfortably inside Full-KV attention and your bottleneck is pure abstract math/logic ceiling rather than memory or OOV adaptation.

```mermaid
flowchart LR
    Doc["100K+ Token Stream / Chat Turns"] --> LLM["Frozen CausalLM (256-384 Rolling KV)"]
    LLM -->|"h_mid + h_final (Forward Hooks)"| Enc["Dual-Layer Encoder (bfloat16)"]
    Enc -->|"Sparse Cones s_t"| KWTA["Clock-LRU ActiveVocabKWTA (4096 Cols O(1))"]
    Enc -->|"Frozen Token Keys"| Ret["Vectorized GPU 2-Hop Span Ring + Sem Ring"]
    Doc -->|"Evicted Tokens"| Rust["RustEphemeralCore (O(1) 3-Gram + Unigram + BMA)"]
    LLM -->|"Raw Logits"| Gate["Subspace LSE & Entropy / Gini Safety Gate"]
    KWTA --> Gate
    Rust --> Gate
    Ret -->|"Recalled 2-Hop Spans"| LLM
    Gate --> Out["Adapted Next-Token Distribution (0 Weight Drift)"]
```

---

## Zero-Rust Installation & 10-Line Quickstart

### Install Precompiled Binary Wheels (Linux, Windows, macOS — No Rust Compiler Needed)

```bash
pip install torch transformers numpy
pip install --find-links https://github.com/anilozdev/ephemeral-llm-memory/releases/expanded_assets/v0.3.0 ephemeral-rust ephemeral-memory
```

### Python SDK (`EphemeralSession`) & Live CLI (`ephemeral-chat`)

```python
from ephemeral_memory import EphemeralSession, load_frozen_llm

model, tokenizer = load_frozen_llm("Qwen/Qwen3-1.7B")

with EphemeralSession(model, tokenizer) as mem:
    # 1) Stream 100K+ tokens in constant 3.46 GiB VRAM & answer 2-hop questions in 384 KV tokens
    mem.ingest(long_document_or_100k_stream)
    answer = mem.answer("Which exact gasket part is required for the helium circulation unit?", kv_budget=384)

    # 2) Multi-turn chat: older turns automatically evict from Rolling KV into the O(1) sidecar
    reply = mem.chat("Summarize the thermal safety constraints we discussed earlier.", rolling_kv_budget=384)
```

### Serve it — OpenAI-compatible API (2 commands, stdlib server)

```bash
pip install -e .[bench]   # or the prebuilt wheels above; server itself needs no extra deps
ephemeral-serve --model Qwen/Qwen3-1.7B            # binds http://127.0.0.1:8000/v1
```

Then any OpenAI client works by changing only `base_url`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
for chunk in client.chat.completions.create(
    model="Qwen/Qwen3-1.7B",
    messages=[{"role": "user", "content": "Summarize our earlier discussion."}],
    stream=True,
):
    print(chunk.choices[0].delta.content or "", end="")
```

No `openai` package handy? `python examples/openai_server_example.py [--stream]` (stdlib only).

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Liveness + served model id |
| `GET /v1/models` | List served model(s) |
| `POST /v1/chat/completions` | Chat completions, `stream: true` = SSE chunks |

Options: `--host`, `--port`, `--api-key` (or `$EPHEMERAL_API_KEY`;
requires `Authorization: Bearer <key>`), `--model` (or `$EPHEMERAL_MODEL`).
Honest v1 notes: a single stateful session serves all requests
(serialized by a generation lock, multi-turn memory carries over),
decoding is the greedy safety-gated path (`temperature`/`top_p` accepted
but ignored), and token `usage` is reported as zeros for now. Loading
the model uses your GPU — don't serve on a device a training job owns.

Verified end-to-end on 2026-12-14 with `Qwen/Qwen3-1.7B` on AMD ROCm:
`/health` ok, `/v1/models` lists the served model, and the example
client returned a correct streamed and non-streamed completion.

Or launch the interactive Constant-VRAM terminal assistant over a local repository or log directory:
```bash
ephemeral-chat --model Qwen/Qwen3-1.7B --ingest ./my_project_dir
```

---

## TL;DR Highlights

- **`102,400` Tokens in Flat `3.458 GiB` VRAM (`O(1)` Memory & Throughput):** Resident GPU memory stays completely flat from `16K` (`3.458 GiB`) to `102.4K` tokens (`3.458 GiB`, **`0.000 GiB` growth** vs. `14.14+ GiB` Full-KV floor) at **`~9,000–10,500 tok/s`** ingestion speed (`0.15–0.33 µs/tok` Rust CPU time), hitting **`100.0%` EM (`5/5`)** on 2-hop technical needles planted up to `97,000` tokens earlier (`80.0%` for BM25 RAG, `0.0%` truncated).
- **0-Backprop, 0 Weight Drift (`0.000000`):** Verified across `Qwen3ForCausalLM`, `LlamaForCausalLM` (`SmolLM2`), and `GPTNeoXForCausalLM` (`Pythia`) via exact `float64` parameter fingerprinting.
- **83.0% of the `Qwen3-1.7B → 4B` Perplexity Gap Closed Faster than `4B`:** Drops unseen WikiText-2 PPL (`20` articles, `40,960` tokens) from `17.896 → 15.328` (vs. `Qwen3-4B` at `14.792`), running in **`535.3 ms` vs. `642.3 ms`** (`Batch=1` stream) and **`333.4 ms` vs. `732.9 ms`** (`Batch=16`, **2.2x faster**) in `4.5 GiB` less VRAM.
- **Zero-Tuning Generalization (`60 / 60` Articles Improved):** Untouched default `EphemeralConfig()` improves streaming PPL on **20/20** WikiText-2 articles each across `Qwen3-1.7B` (`-15.32%`), `Pythia-1.4B` (`-6.52%`), and `SmolLM2-1.7B` (`-3.55%`), plus unseen Python stdlib modules (`9/10` modules on `Qwen3-1.7B`, `-3.77%`).
- **Validated on Public `HotpotQA` (`N=80` Validation) & Technical Multi-Hop QA:** Matches `Qwen3-4B + BM25 RAG` (`41.2%` EM) on `HotpotQA` while beating BM25 on 2-hop gold recall (`66.2%` vs. `63.7%`) with **`0.0%` Full-KV regression** (`52.5% → 52.5%` EM), and reaches **`75.0%` vs. `61.1%` EM** (`83.3%` vs. `16.7%` on zero-overlap bridges) on the 36-question technical suite.

---

## Benchmark Results

All experiments were executed locally on a single **AMD Radeon RX 9070 XT (16 GiB VRAM, ROCm, `bfloat16`)** with frozen pretrained Hugging Face checkpoints.

### Table 1: `v0.3` Infinite-Stream Scaling (`4,096 → 102,400` Tokens on `Qwen3-1.7B`)

| Streamed Context Length | Full-KV Resident Weights+KV | **Ephemeral `v0.3` Resident VRAM** | Ingestion Speed | Pure Rust CPU Time | Active Vocab (`Clock-LRU`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `4,096` tokens | `3.67 GiB` | **`3.429 GiB`** | `8,964 tok/s` | `0.15 µs/tok` | `1,173 / 4,096` |
| `16,384` tokens | `4.96 GiB` *(eager OOM >12K)* | **`3.458 GiB`** | `9,587 tok/s` | `0.19 µs/tok` | `3,173 / 4,096` |
| `32,768` tokens | `6.71 GiB` *(KV floor)* | **`3.458 GiB`** | `8,798 tok/s` | `0.26 µs/tok` | `4,096 / 4,096` *(LRU active)* |
| `65,536` tokens | `10.21 GiB` *(KV floor)* | **`3.458 GiB`** | `9,749 tok/s` | `0.29 µs/tok` | `4,096 / 4,096` *(LRU active)* |
| **`102,400` tokens** | `14.14 GiB` *(KV floor)* | **`3.458 GiB` (`+0.000 GiB`)** | **`8,153 tok/s`** | **`0.32 µs/tok`** | **`4,096 / 4,096`** |

- **102.4K-Token 2-Hop Needle-in-a-Haystack (`kv_budget = 384`):** `Truncated (384 KV)` = `0.0%` EM | `Okapi BM25 RAG (384 KV)` = `80.0%` EM | **`Ephemeral v0.3 (384 KV)` = `100.0%` EM (`5/5`)**.
- **Rolling-KV Chat Eviction (`rolling_kv_budget = 192`):** 2-hop cluster/vault rules stated in Turns 1–2 and evicted into the sidecar by Turn 4 were recalled verbatim (`Glacier-Vault-ZX408`) in Turn 7 with `0.000000` weight drift.

---

### Table 2: Speed, VRAM & Unseen WikiText-2 Perplexity (`20 Articles`, `40,960 BPE Tokens`)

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

### Table 3: Zero-Tuning Cross-Model, Sensitivity & Public `HotpotQA` Evaluation (`v0.2`)

![v0.2 Generalization, Sensitivity & HotpotQA](results/v02_generalization_hotpotqa.png)

#### 3A. Zero-Tuning Cross-Architecture & Cross-Domain Perplexity (`EphemeralConfig()` Defaults Untouched)

| Frozen Backbone | Architecture & Vocab | WikiText-2 Static → Ephem PPL | Wiki Win Rate | Python Stdlib Static → Ephem PPL | Code Win Rate | Weight Drift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3-1.7B` | `Qwen3` (`151,936`) | `18.362 → 15.548` (**`-15.32%`**) | **`20 / 20`** | `6.306 → 6.069` (**`-3.77%`**) | **`9 / 10`** | `0.000000` |
| `EleutherAI/pythia-1.4b` | `GPT-NeoX` (`50,304`) | `14.686 → 13.729` (**`-6.52%`**) | **`20 / 20`** | `4.191 → 4.160` (**`-0.72%`**) | `6 / 10` | `0.000000` |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | `Llama` (`49,152`) | `10.131 → 9.772` (**`-3.55%`**) | **`20 / 20`** | `4.383 → 4.370` (`-0.30%`) | `5 / 10` | `0.000000` |

#### 3B. Hyperparameter Sensitivity Sweep (`±50%` Perturbations on `Qwen3-1.7B`, `10` WikiText-2 Articles)

| Perturbation | Static PPL | Default (`15.027`) | `alpha_c = 1.3` | `alpha_c = 4.0` | `bma_eta = 0.10` | `bma_eta = 0.50` | `kwta_k = 24` | `kwta_k = 96` | `lr_sp = 0.60` | `lr_sp = 1.80` | **No BMA (`eta = 0`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **WikiText-2 PPL ↓** | `17.468` | **`15.027`** | `15.030` | `15.023` | `14.958` | `15.073` | `15.058` | `15.025` | `15.108` | `15.001` | `15.670` |

#### 3C. Public `HotpotQA` Validation (`distractor`, `N = 80` Multi-Hop Examples, Avg `1,472` Tokens, `KV Budget = 384`)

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

### Table 4: 36-Question Technical Multi-Hop & Zero-Overlap Alias Isolation (`Bounded-KV = 384` vs. `Full-KV`)

![BM25 RAG vs Ephemeral v3.1 Isolation](results/llm_rag_vs_ephemeral_v31.png)

| System (`KV Budget`) | Exact Match (EM) ↑ | Token F1 ↑ | Rare ID / Code ↑ | 2-Hop Semantic Bridge ↑ | Math ↑ | Conditional Logic ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1.7B` Truncated (`384` KV) | `22.2%` | `22.2%` | `21.4%` | `0.0%` | `12.5%` | `50.0%` |
| `4B` Truncated (`384` KV) | `25.0%` | `25.0%` | `21.4%` | `0.0%` | `12.5%` | `62.5%` |
| `1.7B` + Okapi BM25 RAG (`384` KV) | `55.6%` | `66.0%` | `100.0%` | `16.7%` | `25.0%` | `37.5%` |
| `4B` + Okapi BM25 RAG (`384` KV) | `61.1%` | `69.7%` | `100.0%` | `16.7%` | `50.0%` | `37.5%` |
| **`1.7B` + Ephemeral (`384` KV)** | **`75.0%`** | **`76.9%`** | **`100.0%`** | **`83.3%`** | **`37.5%`** | **`62.5%`** |
| `1.7B` Full-KV Static *(All Context)* | `83.3%` | `85.2%` | `100.0%` | `100.0%` | `50.0%` | `75.0%` |
| `1.7B` Full-KV + Ephemeral *(Gated)* | `83.3%` | `85.2%` | `100.0%` | `100.0%` | `50.0%` | `75.0%` |
| `4B` Full-KV Static *(Upper Ceiling)* | `94.4%` | `94.4%` | `100.0%` | `100.0%` | `87.5%` | `87.5%` |

---

## Honest Limitations

- **Does not raise the Full-KV reasoning ceiling:** When all context already fits in attention (`Full-KV`), ephemeral memory does *not* turn a 1.7B model into a 4B reasoner (`83.3%` vs. `94.4%` EM on technical dossiers; `52.5%` vs. `52.5%` on `HotpotQA`). The safety gate ensures `0.0%` degradation rather than fabricating reasoning capacity absent from the frozen weights.
- **Lexical vs. semantic-bridge regimes:** On standard Wikipedia questions where bridge titles overlap lexically with the query (`HotpotQA`), `1.7B + Ephemeral` edges out `BM25` on 2-hop passage recall (`66.2%` vs. `63.7%`) and matches `4B + BM25` in EM (`41.2%`). Its largest QA advantage (`83.3%` vs. `16.7%`, and `100.0%` vs. `80.0%` at `102.4K` tokens) appears on **indirect semantic/vendor alias bridges** and **rare multi-token technical identifiers**.

---

## Building From Source & Reproducing All Benchmarks

```bash
pip install -r requirements.txt

# Build native Rust extension from source (requires rustc 1.80+):
cd ephemeral_rust && maturin build --release -o dist && pip install dist/*.whl && cd ..
pip install -e . --no-deps

# 1) Minimal quickstart & CLI codebase check
python examples/minimal_quickstart.py
ephemeral-chat --ingest ephemeral_rust/src/lib.rs --prompt "What is MAX_UNIGRAM_SCAN set to?" --qa

# 2) v0.3 102,400-token O(1) constant-VRAM & 2-hop needle benchmark
python v03_100k_constant_vram_bench.py --total_tokens 102400

# 3) v0.2 Zero-tuning cross-model (Qwen3, SmolLM2/Llama, Pythia/GPT-NeoX), sensitivity & HotpotQA (N=80)
python v02_generalization_and_hotpotqa_bench.py --wiki_articles 20 --sens_articles 10 --hotpot_n 80

# 4) v3.2 Rust vs. Python vs. Qwen3-4B speed & WikiText-2 Pareto benchmark
python llm_rust_fast_bench.py --wiki_articles 20
```

---

## Repository Structure

```text
├── .github/workflows/wheels.yml             # Multi-OS (Linux/Windows/macOS, py3.10-3.12) wheel CI/CD
├── ephemeral_memory/                        # Python SDK & `ephemeral-chat` Constant-VRAM CLI
│   ├── __init__.py
│   ├── cli.py
│   ├── engine.py
│   ├── hooks.py
│   ├── session.py
│   └── bm25.py
├── ephemeral_rust/                          # Native Rust (PyO3) O(1) 3-gram + unigram + Clock-LRU crate
│   ├── Cargo.toml
│   ├── pyproject.toml
│   └── src/lib.rs
├── notebooks/
│   └── quickstart_colab.ipynb               # Zero-Rust 1-click Google Colab GPU demo notebook
├── examples/
│   └── minimal_quickstart.py                # Minimal plug-and-play inference & 2-hop QA example
├── v03_100k_constant_vram_bench.py          # 102,400-token O(1) VRAM, throughput & 2-hop needle benchmark
├── v02_generalization_and_hotpotqa_bench.py # Cross-model, sensitivity & HotpotQA (N=80) benchmark
├── llm_rust_fast_bench.py                   # Subspace GPU + Rust PyO3 v3.2 speed & causality benchmark
├── llm_rag_vs_ephemeral_bench.py            # Okapi BM25 RAG vs. Ephemeral PPL & 36-Q QA isolation
├── llm_ephemeral_bench.py                   # Core Qwen3 loader, hooks, QA harness & v3.0 baseline
├── experiments/                             # Byte-level WikiText-2 lineage prototypes (854K vs. 4.86M)
└── results/                                 # Verified benchmark plots & JSON metric summaries
```

## License

Released under the [MIT License](LICENSE).
