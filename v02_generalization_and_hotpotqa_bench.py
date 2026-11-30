#!/usr/bin/env python3
"""
v02_generalization_and_hotpotqa_bench.py
========================================
v0.2 Comprehensive Generalization, Hyperparameter Sensitivity, and Public HotpotQA Benchmark:

1. Zero-Tuning Cross-Model & Cross-Domain Perplexity:
   Tests untouched default `EphemeralConfig()` hyperparameters across 3 distinct model
   architectures & tokenizers:
     - `Qwen/Qwen3-1.7B` (`Qwen3ForCausalLM`, 151,936 vocab)
     - `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`LlamaForCausalLM`, 49,152 vocab)
     - `EleutherAI/pythia-1.4b` (`GPTNeoXForCausalLM`, 50,304 vocab)
   on both Encyclopedic Prose (`WikiText-2` unseen test articles) and Source Code
   (10 real-world Python standard library modules).

2. Hyperparameter Sensitivity Analysis:
   Sweeps `py_alpha_cons`, `bma_eta` (including `0.0` = No BMA), `kwta_k`, and `lr_sp`
   across +/-50% perturbations on `Qwen/Qwen3-1.7B` to quantify stability.

3. Public Multi-Hop Benchmark (`HotpotQA` Distractor Validation Split):
   Evaluates `N=100` multi-hop validation examples (>= 900 context tokens, 10 Wikipedia
   paragraphs per question) under `kv_budget = 384` tokens across:
     - Truncated Static (`384` KV)
     - Standard Okapi BM25 RAG (`384` KV)
     - Zero-Backprop Ephemeral Memory v3.2 (`384` KV)
     - Full-KV Static vs. Full-KV Ephemeral Gated
   on `Qwen3-1.7B`, `Qwen3-4B` (BM25 reference), and `SmolLM2-1.7B-Instruct` (`Llama` family).
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import re
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download

from ephemeral_memory import (
    EphemeralConfig,
    EphemeralSession,
    StandardBM25Retriever,
    fingerprint_model,
    format_qa_prompt,
    load_frozen_llm,
    score_qa_prediction,
    setup_device,
    verify_zero_drift,
)


# ---------------------------------------------------------------------------
# 1. Corpus Loaders: WikiText-2 Articles, Python Source Code, and HotpotQA
# ---------------------------------------------------------------------------

ARTICLE_HEADING_RE = re.compile(r"^\s*=\s+[^=].*[^=]\s+=\s*$")


def load_wikitext_articles(max_articles: int = 20) -> Tuple[str, List[Tuple[str, str]]]:
    """Return `(calibration_train_sample, longest_test_articles)` from WikiText-2 Raw."""
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")

    def split_articles(lines: Sequence[str]) -> List[Tuple[str, str]]:
        arts: List[Tuple[str, str]] = []
        cur_title = ""
        cur_buf: List[str] = []
        for ln in lines:
            if ARTICLE_HEADING_RE.match(ln):
                if cur_title and cur_buf:
                    body = "\n".join(cur_buf).strip()
                    if len(body) >= 1200:
                        arts.append((cur_title, body))
                cur_title = ln.strip(" =")
                cur_buf = [ln]
            elif cur_title:
                cur_buf.append(ln)
        if cur_title and cur_buf:
            body = "\n".join(cur_buf).strip()
            if len(body) >= 1200:
                arts.append((cur_title, body))
        return arts

    train_arts = split_articles(ds["train"]["text"])
    test_arts = split_articles(ds["test"]["text"])
    test_sorted = sorted(test_arts, key=lambda x: len(x[1]), reverse=True)[:max_articles]
    calib_txt = train_arts[0][1][:4000]
    return calib_txt, test_sorted


def load_python_code_modules() -> List[Tuple[str, str]]:
    """Load 10 deterministic real-world Python stdlib source modules (>1,500 tokens each)."""
    import argparse as _ap
    import configparser as _cp
    import csv as _csv
    import difflib as _dl
    import doctest as _dt
    import html.parser as _hp
    import inspect as _ins
    import plistlib as _pl
    import tarfile as _tf
    import zipfile as _zf

    modules = [_dl, _tf, _ins, _ap, _zf, _cp, _dt, _pl, _hp, _csv]
    out: List[Tuple[str, str]] = []
    for mod in modules:
        src = inspect.getsource(mod)
        out.append((mod.__name__, src))
    return out


def load_hotpotqa_subset(
    tokenizer_ref,
    num_examples: int = 100,
    min_context_tokens: int = 900,
) -> List[Dict[str, object]]:
    """
    Load the first `num_examples` deterministic multi-hop items from the official
    `hotpotqa/hotpot_qa` (`distractor` validation split) with `>= min_context_tokens`.
    """
    pq_path = hf_hub_download(
        repo_id="hotpotqa/hotpot_qa",
        filename="distractor/validation-00000-of-00001.parquet",
        repo_type="dataset",
    )
    ds_val = load_dataset("parquet", data_files=pq_path, split="train")

    items: List[Dict[str, object]] = []
    for row in ds_val:
        ctx = row["context"]
        titles: List[str] = list(ctx["title"])
        sents_list: List[List[str]] = list(ctx["sentences"])
        blocks = []
        for t, sents in zip(titles, sents_list):
            para = "".join(sents).strip()
            blocks.append(f"[{t}] {para}")
        doc_text = "\n\n".join(blocks)

        n_tok = len(tokenizer_ref(doc_text, add_special_tokens=False)["input_ids"])
        if n_tok < min_context_tokens:
            continue

        gold_titles = sorted(set(row["supporting_facts"]["title"]))
        items.append(
            {
                "id": str(row["id"]),
                "question": str(row["question"]),
                "answer": str(row["answer"]),
                "q_type": str(row["type"]),
                "level": str(row["level"]),
                "doc_text": doc_text,
                "gold_titles": gold_titles,
                "n_tokens": n_tok,
            }
        )
        if len(items) >= num_examples:
            break
    return items


# ---------------------------------------------------------------------------
# 2. Perplexity & HotpotQA Evaluation Helpers
# ---------------------------------------------------------------------------

def eval_corpus_ppl(
    session: EphemeralSession,
    docs: Sequence[Tuple[str, str]],
    max_tokens: int = 2049,
    window_len: int = 256,
    stride: int = 128,
) -> Dict[str, object]:
    """Evaluate Static vs. Ephemeral v3.2 PPL across a document collection (batched sliding window)."""
    static_nll, ephem_nll = 0.0, 0.0
    total_tokens = 0
    wins = 0
    static_ms_list, ephem_ms_list, rust_ms_list = [], [], []

    # Off-clock 1-doc warmup
    w_ids = session.tokenizer(
        docs[0][1], add_special_tokens=False, truncation=True, max_length=max_tokens
    )["input_ids"][: max(260, min(513, max_tokens))]
    if len(w_ids) > stride + 1:
        _ = session.eval_perplexity(w_ids, window_len=window_len, stride=stride, use_ephemeral=True, batched=True)

    for _, text in docs:
        ids = session.tokenizer(
            text, add_special_tokens=False, truncation=True, max_length=max_tokens
        )["input_ids"][:max_tokens]
        if len(ids) < stride * 2 + 1:
            continue
        r_st = session.eval_perplexity(ids, window_len=window_len, stride=stride, use_ephemeral=False, batched=True)
        r_ep = session.eval_perplexity(ids, window_len=window_len, stride=stride, use_ephemeral=True, batched=True)
        n_t = int(r_st["tokens"])
        static_nll += r_st["nll"] * n_t
        ephem_nll += r_ep["nll"] * n_t
        total_tokens += n_t
        if r_ep["nll"] < r_st["nll"]:
            wins += 1
        static_ms_list.append(r_st["latency_ms"])
        ephem_ms_list.append(r_ep["latency_ms"])
        rust_ms_list.append(r_ep["rust_cpu_ms"])

    n_docs = len(static_ms_list)
    ppl_st = math.exp(static_nll / max(1, total_tokens))
    ppl_ep = math.exp(ephem_nll / max(1, total_tokens))
    rel_drop_pct = 100.0 * (ppl_st - ppl_ep) / max(1e-8, ppl_st)

    return {
        "static_ppl": ppl_st,
        "ephem_ppl": ppl_ep,
        "rel_drop_pct": rel_drop_pct,
        "doc_win_rate": f"{wins}/{n_docs}",
        "wins": wins,
        "n_docs": n_docs,
        "total_tokens": total_tokens,
        "static_ms": float(np.mean(static_ms_list)),
        "ephem_ms": float(np.mean(ephem_ms_list)),
        "rust_cpu_ms": float(np.mean(rust_ms_list)),
    }


@torch.no_grad()
def eval_hotpotqa_arms(
    model: torch.nn.Module,
    tokenizer,
    calib_text: str,
    hotpot_items: Sequence[Dict[str, object]],
    arms: Sequence[str],
    kv_budget: int = 384,
    max_new_tokens: int = 112,
) -> Dict[str, Dict[str, object]]:
    """
    Evaluate HotpotQA arms on a single loaded frozen model:
      - `trunc_384`:       Last `kv_budget` tokens only, static greedy decode
      - `bm25_384`:        Standard Okapi BM25 RAG (`kv_budget` tokens), static greedy decode
      - `ephem_384`:       0-BP Ephemeral v3.2 2-Hop Retrieval + Entropy/Gini Logit Fusion (`kv_budget` tokens)
      - `full_kv_static`:  All 10 paragraphs in KV cache, static greedy decode
      - `full_kv_ephem`:   All 10 paragraphs in KV cache + Entropy/Gini Gated Ephemeral v3.2
    """
    device = next(model.parameters()).device
    results: Dict[str, Dict[str, object]] = {}
    bm25 = StandardBM25Retriever()

    with EphemeralSession(model, tokenizer) as session:
        session.calibrate_means(calib_text)

        for arm in arms:
            em_all, f1_all = [], []
            em_bridge, em_comp = [], []
            gold_both_hits = []
            t0 = time.perf_counter()

            for item in hotpot_items:
                doc_text = str(item["doc_text"])
                q_str = str(item["question"])
                gold_ans = str(item["answer"])
                q_type = str(item["q_type"])
                gold_titles = list(item["gold_titles"])  # type: ignore[arg-type]

                if arm == "trunc_384":
                    doc_ids = tokenizer(doc_text, add_special_tokens=False)["input_ids"]
                    ctx_str = tokenizer.decode(doc_ids[-kv_budget:], skip_special_tokens=True)
                    p_str = format_qa_prompt(tokenizer, ctx_str, q_str)
                    p_ids = torch.tensor(
                        tokenizer(p_str, add_special_tokens=False)["input_ids"],
                        device=device,
                        dtype=torch.long,
                    ).unsqueeze(0)
                    pred = session.generate_from_prompt_ids(
                        p_ids, max_new_tokens=max_new_tokens, enable_logit_fusion=False
                    )
                elif arm == "bm25_384":
                    doc_ids = tokenizer(doc_text, add_special_tokens=False)["input_ids"]
                    bm25.index_document_tokens(doc_ids, tokenizer, span_len=96, stride=48)
                    spans = bm25.retrieve_top_spans(q_str, top_m=3)
                    ret_budget = (kv_budget * 3) // 4
                    rec_txt = "\n---\n".join(tokenizer.decode(sp, skip_special_tokens=True) for sp in spans)
                    rec_ids = tokenizer(rec_txt, add_special_tokens=False)["input_ids"][:ret_budget]
                    rem = max(48, kv_budget - len(rec_ids))
                    ctx_str = (
                        tokenizer.decode(rec_ids, skip_special_tokens=True)
                        + "\n...\n"
                        + tokenizer.decode(doc_ids[-rem:], skip_special_tokens=True)
                    )
                    p_str = format_qa_prompt(tokenizer, ctx_str, q_str)
                    p_ids = torch.tensor(
                        tokenizer(p_str, add_special_tokens=False)["input_ids"],
                        device=device,
                        dtype=torch.long,
                    ).unsqueeze(0)
                    pred = session.generate_from_prompt_ids(
                        p_ids, max_new_tokens=max_new_tokens, enable_logit_fusion=False
                    )
                elif arm == "ephem_384":
                    session.ingest(doc_text, chunk_size=256, span_len=96)
                    pred_out = session.answer(
                        q_str,
                        kv_budget=kv_budget,
                        max_new_tokens=max_new_tokens,
                        top_m_spans=3,
                        enable_logit_fusion=True,
                        return_context=True,
                    )
                    assert isinstance(pred_out, tuple)
                    pred, ctx_str = pred_out
                    session.reset()
                elif arm == "full_kv_static":
                    ctx_str = doc_text
                    p_str = format_qa_prompt(tokenizer, ctx_str, q_str)
                    p_ids = torch.tensor(
                        tokenizer(p_str, add_special_tokens=False)["input_ids"],
                        device=device,
                        dtype=torch.long,
                    ).unsqueeze(0)
                    pred = session.generate_from_prompt_ids(
                        p_ids, max_new_tokens=max_new_tokens, enable_logit_fusion=False
                    )
                elif arm == "full_kv_ephem":
                    session.ingest(doc_text, chunk_size=256, span_len=112)
                    ctx_str = doc_text
                    pred = str(
                        session.answer(
                            q_str,
                            kv_budget=None,
                            max_new_tokens=max_new_tokens,
                            enable_logit_fusion=True,
                        )
                    )
                    session.reset()
                else:
                    raise ValueError(f"Unknown arm: {arm}")

                em, f1 = score_qa_prediction(pred, [gold_ans])
                em_all.append(em)
                f1_all.append(f1)
                if q_type == "bridge":
                    em_bridge.append(em)
                else:
                    em_comp.append(em)

                both_present = all((f"[{gt}]" in ctx_str or gt.lower() in ctx_str.lower()) for gt in gold_titles)
                gold_both_hits.append(1.0 if both_present else 0.0)

            elapsed = time.perf_counter() - t0
            results[arm] = {
                "em": 100.0 * float(np.mean(em_all)),
                "f1": 100.0 * float(np.mean(f1_all)),
                "bridge_em": 100.0 * float(np.mean(em_bridge)) if em_bridge else 0.0,
                "comparison_em": 100.0 * float(np.mean(em_comp)) if em_comp else 0.0,
                "both_hops_recall": 100.0 * float(np.mean(gold_both_hits)),
                "n_questions": len(em_all),
                "seconds": elapsed,
            }
    return results


# ---------------------------------------------------------------------------
# 3. Three-Panel Publication Figure (`results/v02_generalization_hotpotqa.png`)
# ---------------------------------------------------------------------------

def save_v02_figure(
    out_path: Path,
    cross_res: Dict[str, Dict[str, object]],
    sens_res: List[Dict[str, object]],
    hotpot_res: Dict[str, Dict[str, object]],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(19.5, 6.2), dpi=180)

    # Panel 1: Zero-Tuning Cross-Model & Cross-Domain Relative PPL Reduction (%)
    models_order = ["Qwen3-1.7B", "SmolLM2-1.7B", "Pythia-1.4B"]
    m_labels = [
        "Qwen3-1.7B\n(Qwen3, 151K vocab)",
        "SmolLM2-1.7B\n(Llama, 49K vocab)",
        "Pythia-1.4B\n(GPT-NeoX, 50K vocab)",
    ]
    wiki_drop = [float(cross_res[m]["wiki"]["rel_drop_pct"]) for m in models_order]  # type: ignore[index]
    code_drop = [float(cross_res[m]["code"]["rel_drop_pct"]) for m in models_order]  # type: ignore[index]

    x1 = np.arange(len(models_order))
    w1 = 0.34
    b_w = ax1.bar(x1 - w1 / 2, wiki_drop, w1, label="WikiText-2 Prose (% PPL Drop)", color="#2563eb", alpha=0.92)
    b_c = ax1.bar(x1 + w1 / 2, code_drop, w1, label="Python Source Code (% PPL Drop)", color="#10b981", alpha=0.92)
    ax1.set_title("Zero-Tuning Cross-Model & Domain PPL Gain", fontsize=11.2, fontweight="bold")
    ax1.set_ylabel("Relative Perplexity Reduction (% — Higher is Better)", fontsize=9.8)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(m_labels, fontsize=8.8)
    ax1.set_ylim(0, max(wiki_drop + code_drop) * 1.25)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax1.legend(fontsize=8.5, loc="upper right")

    for bars in (b_w, b_c):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"-{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
            )

    # Panel 2: Hyperparameter Sensitivity (+/- 50% Perturbations on Qwen3-1.7B)
    s_lbls = [str(r["label"]) for r in sens_res]
    s_ppls = [float(r["ephem_ppl"]) for r in sens_res]
    static_ref = float(sens_res[0]["static_ppl"])
    default_ep = float(sens_res[0]["ephem_ppl"])

    x2 = np.arange(len(s_lbls))
    cols2 = ["#10b981" if i == 0 else ("#f59e0b" if "No BMA" in s_lbls[i] else "#3b82f6") for i in range(len(s_lbls))]
    bars2 = ax2.bar(x2, s_ppls, width=0.56, color=cols2, alpha=0.90)
    ax2.axhline(static_ref, color="#dc2626", linestyle="--", linewidth=1.7, label=f"Static 1.7B ({static_ref:.2f})")
    ax2.axhline(default_ep, color="#059669", linestyle=":", linewidth=1.5, label=f"Default Config ({default_ep:.2f})")
    ax2.set_title("Hyperparameter Sensitivity (+/-50% Sweep)", fontsize=11.2, fontweight="bold")
    ax2.set_ylabel("WikiText-2 Perplexity (Lower is Better)", fontsize=9.8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(s_lbls, fontsize=7.6, rotation=28, ha="right")
    ax2.set_ylim(min(s_ppls) * 0.90, static_ref * 1.07)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax2.legend(fontsize=8.3, loc="upper right")
    for bar in bars2:
        h = bar.get_height()
        ax2.annotate(
            f"{h:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.4,
            fontweight="bold",
        )

    # Panel 3: Public HotpotQA (N=100, Bounded-KV = 384 tok) Multi-Hop Evaluation
    hp_keys = [
        ("Qwen3-1.7B_trunc_384", "Qwen3-1.7B\nTrunc (384)"),
        ("Qwen3-1.7B_bm25_384", "Qwen3-1.7B\n+ BM25 RAG"),
        ("Qwen3-1.7B_ephem_384", "Qwen3-1.7B\n+ Ephem v3.2"),
        ("Qwen3-4B_bm25_384", "Qwen3-4B\n+ BM25 RAG"),
        ("SmolLM2-1.7B_bm25_384", "SmolLM2-1.7B\n+ BM25 RAG"),
        ("SmolLM2-1.7B_ephem_384", "SmolLM2-1.7B\n+ Ephem v3.2"),
    ]
    hp_em = [float(hotpot_res[k]["em"]) for k, _ in hp_keys]
    hp_f1 = [float(hotpot_res[k]["f1"]) for k, _ in hp_keys]
    hp_rec = [float(hotpot_res[k]["both_hops_recall"]) for k, _ in hp_keys]

    x3 = np.arange(len(hp_keys))
    w3 = 0.26
    r_em = ax3.bar(x3 - w3, hp_em, w3, label="Answer Exact Match (%)", color="#2563eb", alpha=0.92)
    r_f1 = ax3.bar(x3, hp_f1, w3, label="Answer Token F1 (%)", color="#0ea5e9", alpha=0.90)
    r_rc = ax3.bar(x3 + w3, hp_rec, w3, label="2-Hop Gold Recall (%)", color="#f59e0b", alpha=0.90)

    ax3.set_title(f"HotpotQA Validation (N={int(hotpot_res['Qwen3-1.7B_ephem_384']['n_questions'])}, Bounded 384 KV)", fontsize=11.2, fontweight="bold")
    ax3.set_ylabel("Score (%)", fontsize=9.8)
    ax3.set_xticks(x3)
    ax3.set_xticklabels([lbl for _, lbl in hp_keys], fontsize=8.0)
    ax3.set_ylim(0, 108)
    ax3.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax3.legend(fontsize=8.0, loc="upper left")

    for bars in (r_em, r_f1, r_rc):
        for bar in bars:
            h = bar.get_height()
            ax3.annotate(
                f"{h:.0f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
            )

    fig.suptitle(
        "v0.2 Generalization & Public HotpotQA Evaluation (Zero Hyperparameter Tuning, 0-Backprop, 0 Weight Drift)",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Main Benchmark Orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="v0.2 Cross-Model, Sensitivity, and HotpotQA Benchmark")
    parser.add_argument("--wiki_articles", type=int, default=20)
    parser.add_argument("--sens_articles", type=int, default=10)
    parser.add_argument("--hotpot_n", type=int, default=80)
    parser.add_argument("--kv_budget", type=int, default=384)
    parser.add_argument("--only_ephem_qa", action="store_true")
    args = parser.parse_args()

    device, dtype, hw_str = setup_device()
    root_dir = Path(__file__).resolve().parent
    out_json = root_dir / "results" / "v02_generalization_hotpotqa.json"
    out_plot = root_dir / "results" / "v02_generalization_hotpotqa.png"

    if args.only_ephem_qa and out_json.exists():
        cached = json.loads(out_json.read_text(encoding="utf-8"))
        calib_txt, _ = load_wikitext_articles(max_articles=2)
        qwen17, tok_q17 = load_frozen_llm("Qwen/Qwen3-1.7B", device=device, dtype=dtype)
        hotpot_items = load_hotpotqa_subset(tok_q17, num_examples=args.hotpot_n, min_context_tokens=900)
        hp_q17 = eval_hotpotqa_arms(
            qwen17, tok_q17, calib_txt, hotpot_items,
            arms=("ephem_384", "full_kv_ephem"), kv_budget=args.kv_budget,
        )
        for arm_k, rv in hp_q17.items():
            cached["hotpotqa_validation"]["arms"][f"Qwen3-1.7B_{arm_k}"] = rv
            print(
                f"  [Updated] Qwen3-1.7B [{arm_k:<14}] -> EM: {rv['em']:5.1f}% | F1: {rv['f1']:5.1f}% | "
                f"Bridge EM: {rv['bridge_em']:5.1f}% | 2-Hop Gold Recall: {rv['both_hops_recall']:5.1f}%"
            )
        del qwen17
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        smol, tok_smol = load_frozen_llm("HuggingFaceTB/SmolLM2-1.7B-Instruct", device=device, dtype=dtype)
        hp_smol = eval_hotpotqa_arms(
            smol, tok_smol, calib_txt, hotpot_items,
            arms=("ephem_384",), kv_budget=args.kv_budget,
        )
        for arm_k, rv in hp_smol.items():
            cached["hotpotqa_validation"]["arms"][f"SmolLM2-1.7B_{arm_k}"] = rv
            print(
                f"  [Updated] SmolLM2-1.7B [{arm_k:<12}] -> EM: {rv['em']:5.1f}% | F1: {rv['f1']:5.1f}% | "
                f"Bridge EM: {rv['bridge_em']:5.1f}% | 2-Hop Gold Recall: {rv['both_hops_recall']:5.1f}%"
            )
        del smol
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        out_json.write_text(json.dumps(cached, indent=2, ensure_ascii=False), encoding="utf-8")
        save_v02_figure(
            out_plot,
            cached["zero_tuning_cross_model"],
            cached["hyperparameter_sensitivity_qwen3_1_7b"],
            cached["hotpotqa_validation"]["arms"],
        )
        print(f"[Updated JSON & Plot] -> {out_json} | {out_plot}")
        return

    print("=" * 120)
    print(" EPHEMERAL MEMORY v0.2 — ZERO-TUNING CROSS-MODEL, SENSITIVITY & HOTPOTQA VALIDATION BENCHMARK")
    print("=" * 120)
    print(f"Hardware : {hw_str}")

    calib_txt, wiki_docs = load_wikitext_articles(max_articles=args.wiki_articles)
    code_docs = load_python_code_modules()

    cross_res: Dict[str, Dict[str, object]] = {}
    sens_res: List[Dict[str, object]] = []
    hotpot_res: Dict[str, Dict[str, object]] = {}
    drifts: Dict[str, float] = {}

    # =========================================================================
    # MODEL 1: Qwen/Qwen3-1.7B (Cross-Domain PPL + Sensitivity + HotpotQA)
    # =========================================================================
    print("\n[1/4] Loading Qwen/Qwen3-1.7B (Qwen3ForCausalLM, 151,936 vocab)...")
    qwen17, tok_q17 = load_frozen_llm("Qwen/Qwen3-1.7B", device=device, dtype=dtype)
    fp_q17 = fingerprint_model(qwen17)

    # Load deterministic HotpotQA N=100 validation subset (>= 900 Qwen3 tokens)
    hotpot_items = load_hotpotqa_subset(tok_q17, num_examples=args.hotpot_n, min_context_tokens=900)
    mean_hp_toks = float(np.mean([int(x["n_tokens"]) for x in hotpot_items]))
    print(f"  Loaded {len(hotpot_items)} official HotpotQA validation items (avg length: {mean_hp_toks:.0f} tokens)")

    with EphemeralSession(qwen17, tok_q17) as sess_q17:
        sess_q17.calibrate_means(calib_txt)
        w_q17 = eval_corpus_ppl(sess_q17, wiki_docs)
        c_q17 = eval_corpus_ppl(sess_q17, code_docs)
        cross_res["Qwen3-1.7B"] = {
            "model_id": "Qwen/Qwen3-1.7B",
            "arch": "Qwen3ForCausalLM",
            "vocab_size": int(qwen17.config.vocab_size),
            "wiki": w_q17,
            "code": c_q17,
        }
        print(
            f"  [Qwen3-1.7B | WikiText-2] Static: {w_q17['static_ppl']:.3f} -> Ephem: {w_q17['ephem_ppl']:.3f} "
            f"(-{w_q17['rel_drop_pct']:.2f}%, wins {w_q17['doc_win_rate']})"
        )
        print(
            f"  [Qwen3-1.7B | PythonCode] Static: {c_q17['static_ppl']:.3f} -> Ephem: {c_q17['ephem_ppl']:.3f} "
            f"(-{c_q17['rel_drop_pct']:.2f}%, wins {c_q17['doc_win_rate']})"
        )

    print("\n  Running Hyperparameter Sensitivity Sweep (+/-50% Perturbations on WikiText-2)...")
    base_cfg = EphemeralConfig()
    sweep_specs = [
        ("Default", base_cfg),
        ("alpha_c=1.3", replace(base_cfg, py_alpha_cons=1.3)),
        ("alpha_c=4.0", replace(base_cfg, py_alpha_cons=4.0)),
        ("bma_eta=0.10", replace(base_cfg, bma_eta=0.10)),
        ("bma_eta=0.50", replace(base_cfg, bma_eta=0.50)),
        ("No BMA (eta=0)", replace(base_cfg, bma_eta=0.0)),
        ("kwta_k=24", replace(base_cfg, kwta_k=24)),
        ("kwta_k=96", replace(base_cfg, kwta_k=96)),
        ("lr_sp=0.60", replace(base_cfg, lr_sp=0.60)),
        ("lr_sp=1.80", replace(base_cfg, lr_sp=1.80)),
    ]
    sens_docs = wiki_docs[: args.sens_articles]
    for lbl_s, cfg_s in sweep_specs:
        with EphemeralSession(qwen17, tok_q17, config=cfg_s) as s_sw:
            s_sw.calibrate_means(calib_txt)
            r_sw = eval_corpus_ppl(s_sw, sens_docs)
            sens_res.append({"label": lbl_s, **r_sw})
            print(f"    {lbl_s:<16} -> Ephem PPL: {r_sw['ephem_ppl']:.3f} (Static: {r_sw['static_ppl']:.3f})")

    print(f"\n  Running HotpotQA Validation (N={len(hotpot_items)}, kv_budget={args.kv_budget}) on Qwen3-1.7B...")
    hp_q17 = eval_hotpotqa_arms(
        qwen17,
        tok_q17,
        calib_txt,
        hotpot_items,
        arms=("trunc_384", "bm25_384", "ephem_384", "full_kv_static", "full_kv_ephem"),
        kv_budget=args.kv_budget,
    )
    for arm_k, rv in hp_q17.items():
        hotpot_res[f"Qwen3-1.7B_{arm_k}"] = rv
        print(
            f"    Qwen3-1.7B [{arm_k:<14}] -> EM: {rv['em']:5.1f}% | F1: {rv['f1']:5.1f}% | "
            f"Bridge EM: {rv['bridge_em']:5.1f}% | 2-Hop Gold Recall: {rv['both_hops_recall']:5.1f}%"
        )

    drifts["Qwen3-1.7B"] = verify_zero_drift(qwen17, fp_q17)
    assert drifts["Qwen3-1.7B"] == 0.0
    del qwen17
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # =========================================================================
    # MODEL 2: HuggingFaceTB/SmolLM2-1.7B-Instruct (Llama Family, Zero-Tuning!)
    # =========================================================================
    print("\n[2/4] Loading HuggingFaceTB/SmolLM2-1.7B-Instruct (LlamaForCausalLM, 49,152 vocab)...")
    smol, tok_smol = load_frozen_llm("HuggingFaceTB/SmolLM2-1.7B-Instruct", device=device, dtype=dtype)
    fp_smol = fingerprint_model(smol)

    with EphemeralSession(smol, tok_smol) as sess_smol:
        sess_smol.calibrate_means(calib_txt)
        w_smol = eval_corpus_ppl(sess_smol, wiki_docs)
        c_smol = eval_corpus_ppl(sess_smol, code_docs)
        cross_res["SmolLM2-1.7B"] = {
            "model_id": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
            "arch": "LlamaForCausalLM",
            "vocab_size": int(smol.config.vocab_size),
            "wiki": w_smol,
            "code": c_smol,
        }
        print(
            f"  [SmolLM2-1.7B | WikiText-2] Static: {w_smol['static_ppl']:.3f} -> Ephem: {w_smol['ephem_ppl']:.3f} "
            f"(-{w_smol['rel_drop_pct']:.2f}%, wins {w_smol['doc_win_rate']})"
        )
        print(
            f"  [SmolLM2-1.7B | PythonCode] Static: {c_smol['static_ppl']:.3f} -> Ephem: {c_smol['ephem_ppl']:.3f} "
            f"(-{c_smol['rel_drop_pct']:.2f}%, wins {c_smol['doc_win_rate']})"
        )

    print(f"\n  Running HotpotQA Validation (N={len(hotpot_items)}, kv_budget={args.kv_budget}) on SmolLM2-1.7B...")
    hp_smol = eval_hotpotqa_arms(
        smol,
        tok_smol,
        calib_txt,
        hotpot_items,
        arms=("trunc_384", "bm25_384", "ephem_384"),
        kv_budget=args.kv_budget,
    )
    for arm_k, rv in hp_smol.items():
        hotpot_res[f"SmolLM2-1.7B_{arm_k}"] = rv
        print(
            f"    SmolLM2-1.7B [{arm_k:<12}] -> EM: {rv['em']:5.1f}% | F1: {rv['f1']:5.1f}% | "
            f"Bridge EM: {rv['bridge_em']:5.1f}% | 2-Hop Gold Recall: {rv['both_hops_recall']:5.1f}%"
        )

    drifts["SmolLM2-1.7B"] = verify_zero_drift(smol, fp_smol)
    assert drifts["SmolLM2-1.7B"] == 0.0
    del smol
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # =========================================================================
    # MODEL 3: EleutherAI/pythia-1.4b (GPT-NeoX Family, Zero-Tuning!)
    # =========================================================================
    print("\n[3/4] Loading EleutherAI/pythia-1.4b (GPTNeoXForCausalLM, 50,304 vocab)...")
    pythia, tok_pythia = load_frozen_llm("EleutherAI/pythia-1.4b", device=device, dtype=dtype)
    fp_pythia = fingerprint_model(pythia)

    with EphemeralSession(pythia, tok_pythia) as sess_pythia:
        sess_pythia.calibrate_means(calib_txt)
        w_py = eval_corpus_ppl(sess_pythia, wiki_docs)
        c_py = eval_corpus_ppl(sess_pythia, code_docs)
        cross_res["Pythia-1.4B"] = {
            "model_id": "EleutherAI/pythia-1.4b",
            "arch": "GPTNeoXForCausalLM",
            "vocab_size": int(pythia.get_output_embeddings().weight.shape[0]),
            "wiki": w_py,
            "code": c_py,
        }
        print(
            f"  [Pythia-1.4B  | WikiText-2] Static: {w_py['static_ppl']:.3f} -> Ephem: {w_py['ephem_ppl']:.3f} "
            f"(-{w_py['rel_drop_pct']:.2f}%, wins {w_py['doc_win_rate']})"
        )
        print(
            f"  [Pythia-1.4B  | PythonCode] Static: {c_py['static_ppl']:.3f} -> Ephem: {c_py['ephem_ppl']:.3f} "
            f"(-{c_py['rel_drop_pct']:.2f}%, wins {c_py['doc_win_rate']})"
        )

    drifts["Pythia-1.4B"] = verify_zero_drift(pythia, fp_pythia)
    assert drifts["Pythia-1.4B"] == 0.0
    del pythia
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # =========================================================================
    # MODEL 4: Qwen/Qwen3-4B Reference on HotpotQA (BM25 RAG & Truncated)
    # =========================================================================
    print("\n[4/4] Loading Qwen/Qwen3-4B Reference for HotpotQA Bounded-KV Comparison...")
    qwen4, tok_q4 = load_frozen_llm("Qwen/Qwen3-4B", device=device, dtype=dtype)
    hp_q4 = eval_hotpotqa_arms(
        qwen4,
        tok_q4,
        calib_txt,
        hotpot_items,
        arms=("trunc_384", "bm25_384"),
        kv_budget=args.kv_budget,
    )
    for arm_k, rv in hp_q4.items():
        hotpot_res[f"Qwen3-4B_{arm_k}"] = rv
        print(
            f"    Qwen3-4B     [{arm_k:<12}] -> EM: {rv['em']:5.1f}% | F1: {rv['f1']:5.1f}% | "
            f"Bridge EM: {rv['bridge_em']:5.1f}% | 2-Hop Gold Recall: {rv['both_hops_recall']:5.1f}%"
        )

    del qwen4
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # =========================================================================
    # Save Summary JSON & 3-Panel Plot
    # =========================================================================
    out_json = root_dir / "results" / "v02_generalization_hotpotqa.json"
    out_plot = root_dir / "results" / "v02_generalization_hotpotqa.png"
    out_json.parent.mkdir(parents=True, exist_ok=True)

    summary = {
        "hardware": hw_str,
        "zero_tuning_cross_model": cross_res,
        "hyperparameter_sensitivity_qwen3_1_7b": sens_res,
        "hotpotqa_validation": {
            "n_examples": len(hotpot_items),
            "avg_context_tokens": mean_hp_toks,
            "kv_budget": args.kv_budget,
            "arms": hotpot_res,
        },
        "weight_drifts": drifts,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    save_v02_figure(out_plot, cross_res, sens_res, hotpot_res)
    print("\n" + "=" * 120)
    print(f"[Saved JSON] -> {out_json}")
    print(f"[Saved Plot] -> {out_plot}")
    print(f"[Zero-Drift Verified Across All 3 Families] -> {drifts}")
    print("=" * 120)


if __name__ == "__main__":
    main()
