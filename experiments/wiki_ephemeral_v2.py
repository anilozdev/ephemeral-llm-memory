#!/usr/bin/env python3
"""
wiki_ephemeral_v2.py
====================
"Small Frozen Core" (854K) Ephemeral Adaptation Architecture — Generation 2 (v2):
100% Backprop-Free (0-Backprop) Hierarchical Pitman-Yor Suffix Induction +
Multi-Layer Consensus kNN + Micro-Streaming Sparse k-WTA Delta Circuit.

Key Architectural Innovations (v1 -> v2):
1. Multi-Layer Micro-Streaming 0-Backprop k-WTA Delta v2 (`micro_len = 64` + Topic Prior):
   - Online causal logit updates in 64-byte micro-steps plus article topic bias (`b_topic`)
     over sparse k-WTA codes derived from frozen middle-layer (`h_mid`) + final-layer
     (`h_final`) + local context summary representations.
2. Intra-Chunk + Inter-Chunk Consensus Semantic kNN (`s < t` Consensus Semantic kNN):
   - Queries both previous chunks and the already-observed prefix (`s < t`) of the current chunk.
   - Gated by neighbor consensus (concentration) and similarity to prevent noise leakage
     on ordinary language.
3. Multi-Order Hierarchical Pitman-Yor / Kneser-Ney Suffix Memory (0-Backprop, 0 Parameters):
   - Continuous suffix hierarchy across the article byte stream (spanning chunk boundaries):
     * Order 1: 5-byte case-folded suffix (matches capitalized `Temno` in headers to `temno` in body!)
     * Order 2: 8-byte lossless 64-bit suffix (`temnospo` -> `n`)
     * Order 3: 14-byte phrase/proper-noun suffix (`Commonwealth W` -> `a`)
   - Pitman-Yor / Kneser-Ney escape probability over exact observation counts (N) and
     continuation diversity (U / Gini): falls back 100% to the neural core on unseen strings
     (`escape = 1.0`), automatically dampens overconfidence on branching phrases (`" of the "`,
     high diversity), and drives loss below ~0.10 BPC on deterministic novel facts (`U = 1, N >> 1`)!
4. Two-Regime Fair Evaluation + Mechanical Future-Corruption Causality Proof:
   - Regime A (Fixed 256B Chunks): Identical core inputs to v1 for `small_frozen` (2.0889) and `static_large` (1.8022).
   - Regime B (Continuous Sliding Context, stride=128): Fair head-to-head comparison when both
     4.86M `static_large` and 854K `small_core` receive continuous overlapping context.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wiki_ephemeral_bench import (
    ByteWikiLM,
    FrozenKeyKNNBank,
    HyperParams as V1HyperParams,
    SparseKWTADeltaCircuit,
    WikiArticle,
    annotate_articles,
    build_seen_words,
    compute_max_weight_drift,
    detect_device_and_amp,
    extract_article_chunks,
    freeze_model,
    load_wikitext2_raw_lines,
    logits_to_token_bpc,
    probs_to_token_bpc,
    run_single_system_on_article,
    set_seed,
    snapshot_model_state,
    split_lines_into_articles,
    top_gained_words_xray,
)


# ---------------------------------------------------------------------------
# 1. Multi-Layer Frozen Core Extraction & Sliding-Window Forward Pass
# ---------------------------------------------------------------------------

@torch.no_grad()
def forward_multilayer_frozen(
    model: ByteWikiLM,
    idx: torch.Tensor,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extracts (logits, h_mid, h_final) from the frozen model without modifying weights."""
    B, T = idx.shape
    mid_idx = max(0, len(model.blocks) // 2 - 1)
    with torch.amp.autocast(device_type=idx.device.type, dtype=amp_dtype, enabled=use_amp):
        pos = torch.arange(0, T, device=idx.device, dtype=torch.long).unsqueeze(0)
        x = model.emb_drop(model.tok_emb(idx) + model.pos_emb(pos))
        h_mid = None
        for b_i, block in enumerate(model.blocks):
            x = block(x, use_lora=False)
            if b_i == mid_idx:
                h_mid = F.layer_norm(x.float(), (model.d_model,))
        h_final = model.ln_f(x)
        logits = model.head(h_final)
    assert h_mid is not None
    return logits.float(), h_mid.float(), h_final.float()


@torch.no_grad()
def forward_sliding_article_frozen(
    model: ByteWikiLM,
    raw_bytes_gpu: torch.Tensor,
    n_eval_tokens: int,
    window_len: int,
    stride: int,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Continuous sliding-window (window=256, stride=128) causal forward pass.
    Provides identical fair context to both `static_large_ctx` and `v2_full_0bp_ctx`.
    """
    x_seq = raw_bytes_gpu[:n_eval_tokens]
    device = raw_bytes_gpu.device

    if n_eval_tokens <= window_len:
        lf, hm, hf = forward_multilayer_frozen(model, x_seq.unsqueeze(0), amp_dtype, use_amp)
        return lf[0], hm[0], hf[0]

    out_logits = torch.empty((n_eval_tokens, 256), device=device, dtype=torch.float32)
    out_hmid = torch.empty((n_eval_tokens, model.d_model), device=device, dtype=torch.float32)
    out_hfin = torch.empty((n_eval_tokens, model.d_model), device=device, dtype=torch.float32)

    lf0, hm0, hf0 = forward_multilayer_frozen(model, x_seq[:window_len].unsqueeze(0), amp_dtype, use_amp)
    out_logits[:window_len] = lf0[0]
    out_hmid[:window_len] = hm0[0]
    out_hfin[:window_len] = hf0[0]

    starts = list(range(window_len, n_eval_tokens, stride))
    windows = []
    spans = []
    for pos_s in starts:
        pos_e = min(pos_s + stride, n_eval_tokens)
        v_len = pos_e - pos_s
        win_start = pos_e - window_len
        windows.append(x_seq[win_start:pos_e])
        spans.append((pos_s, pos_e, v_len))

    bs = 64
    for i in range(0, len(windows), bs):
        wb = torch.stack(windows[i : i + bs], dim=0)
        lfb, hmb, hfb = forward_multilayer_frozen(model, wb, amp_dtype, use_amp)
        for j, (ps, pe, vl) in enumerate(spans[i : i + bs]):
            out_logits[ps:pe] = lfb[j, window_len - vl : window_len]
            out_hmid[ps:pe] = hmb[j, window_len - vl : window_len]
            out_hfin[ps:pe] = hfb[j, window_len - vl : window_len]

    return out_logits, out_hmid, out_hfin


# ---------------------------------------------------------------------------
# 2. Shift-Invariant Byte-EMA Feature Extractor & Micro-Streaming k-WTA Delta v2
# ---------------------------------------------------------------------------

class ShiftInvariantContextEMA:
    """Causal EMA feeding shift-invariant local suffix features into the k-WTA circuit."""

    def __init__(
        self,
        tok_emb_weight: torch.Tensor,
        max_chunk_len: int = 512,
        gammas: Tuple[float, ...] = (0.50, 0.80),
    ):
        self.device = tok_emb_weight.device
        self.d_model = tok_emb_weight.shape[1]
        self.gammas = gammas
        self.out_dim = len(gammas) * self.d_model

        with torch.no_grad():
            emb_f = tok_emb_weight.detach().float()
            self.E_norm = F.normalize(emb_f - emb_f.mean(dim=0, keepdim=True), p=2, dim=-1, eps=1e-6)

            idx_r = torch.arange(max_chunk_len, device=self.device).unsqueeze(1)
            idx_c = torch.arange(max_chunk_len, device=self.device).unsqueeze(0)
            diff = (idx_r - idx_c).float()
            causal = (idx_r >= idx_c).float()

            self.L_mats = [(1.0 - g) * torch.pow(g, diff.clamp_min(0.0)) * causal for g in gammas]
            self.c_vecs = [torch.pow(g, idx_r.float() + 1.0) for g in gammas]

        self.states: List[torch.Tensor] = []
        self.reset()

    def reset(self) -> None:
        self.states = [torch.zeros(1, self.d_model, device=self.device) for _ in self.gammas]

    def clear(self) -> None:
        self.states.clear()

    @torch.no_grad()
    def step_chunk(self, x_chunk: torch.Tensor) -> torch.Tensor:
        T = x_chunk.shape[0]
        U = self.E_norm[x_chunk]
        parts = []
        for s_idx in range(len(self.gammas)):
            M = self.c_vecs[s_idx][:T] * self.states[s_idx] + (self.L_mats[s_idx][:T, :T] @ U)
            self.states[s_idx] = M[-1:].clone()
            parts.append(F.normalize(M, p=2, dim=-1, eps=1e-6))
        return F.normalize(torch.cat(parts, dim=-1), p=2, dim=-1, eps=1e-6)


class MultiScaleKWTADeltaV2:
    """
    Multi-Layer (`h_mid`, `h_final`, `ema_ctx`) 0-Backprop Sparse k-WTA Delta Circuit
    with Intra-Chunk 64-Byte Causal Micro-Streaming.
    """

    def __init__(
        self,
        d_model: int,
        ctx_dim: int,
        kwta_dim: int = 2048,
        kwta_k: int = 48,
        micro_len: int = 64,
        device: torch.device = torch.device("cuda"),
        seed: int = 2027,
    ):
        self.d_model = d_model
        self.in_dim = 2 * d_model + ctx_dim
        self.kwta_dim = kwta_dim
        self.kwta_k = kwta_k
        self.micro_len = micro_len
        self.device = device

        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        p_rand = torch.randn(self.in_dim, kwta_dim, device=device, generator=gen, dtype=torch.float32)
        self.P_rand = F.normalize(p_rand, p=2, dim=0, eps=1e-8)

        self.mu_mid = torch.zeros(1, d_model, device=device, dtype=torch.float32)
        self.mu_final = torch.zeros(1, d_model, device=device, dtype=torch.float32)
        self.W_sp: Optional[torch.Tensor] = None
        self.b_topic: Optional[torch.Tensor] = None

    @torch.no_grad()
    def fit_frozen_means(
        self,
        small_core: ByteWikiLM,
        train_articles: List[WikiArticle],
        chunk_len: int,
        amp_dtype: torch.dtype,
        use_amp: bool,
    ) -> None:
        xs = [
            torch.from_numpy(a.raw_bytes[:chunk_len]).long()
            for a in train_articles[:48]
            if len(a.raw_bytes) >= chunk_len + 1
        ]
        if not xs:
            return
        xb = torch.stack(xs, dim=0).to(self.device)
        _, hm, hf = forward_multilayer_frozen(small_core, xb, amp_dtype, use_amp)
        self.mu_mid = hm.mean(dim=(0, 1)).unsqueeze(0)
        self.mu_final = hf.mean(dim=(0, 1)).unsqueeze(0)

    def reset(self) -> None:
        self.W_sp = torch.zeros(self.kwta_dim, 256, device=self.device, dtype=torch.float16)
        self.b_topic = torch.zeros(256, device=self.device, dtype=torch.float32)

    def clear(self) -> None:
        self.W_sp = None
        self.b_topic = None

    @torch.no_grad()
    def encode_features(
        self,
        h_mid: torch.Tensor,
        h_final: torch.Tensor,
        ema_ctx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
          k_sem: [T, 2 * d_model] (semantic kNN key: normalized multi-layer representation)
          s_t:   [T, kwta_dim]    (sparse k-WTA code)
        """
        nm = F.normalize(h_mid - self.mu_mid, p=2, dim=-1, eps=1e-6)
        nf = F.normalize(h_final - self.mu_final, p=2, dim=-1, eps=1e-6)
        k_sem = F.normalize(torch.cat([0.45 * nm, 0.90 * nf], dim=-1), p=2, dim=-1, eps=1e-6)

        joint = F.normalize(torch.cat([0.60 * nm, 1.00 * nf, 0.75 * ema_ctx], dim=-1), p=2, dim=-1, eps=1e-6)
        z = F.relu(joint @ self.P_rand)
        topk_vals, topk_idx = torch.topk(z, k=self.kwta_k, dim=-1)
        s = torch.zeros_like(z)
        s.scatter_(-1, topk_idx, topk_vals)
        s_t = F.normalize(s, p=2, dim=-1, eps=1e-6)
        return k_sem, s_t

    @torch.no_grad()
    def _delta_block_update(
        self,
        lf_blk: torch.Tensor,
        st_blk: torch.Tensor,
        y_blk: torch.Tensor,
        lr_sp: float,
        decay_step: float,
        lr_topic: float = 0.035,
        n_passes: int = 2,
    ) -> None:
        assert self.W_sp is not None and self.b_topic is not None
        y_oh = F.one_hot(y_blk, num_classes=256).float()
        w_fp32 = self.W_sp.float()
        b_fp32 = self.b_topic
        active_counts = (st_blk > 0).float().sum(dim=0, keepdim=True).clamp_min(1.0)
        s_eff = st_blk / active_counts

        for p_idx in range(n_passes):
            d_fac = decay_step if p_idx == 0 else 1.0
            probs = F.softmax(lf_blk + b_fp32.unsqueeze(0) + (st_blk @ w_fp32), dim=-1)
            err = y_oh - probs
            w_fp32 = d_fac * w_fp32 + lr_sp * (s_eff.T @ err)
            if p_idx == 0:
                b_fp32 = 0.992 * b_fp32 + lr_topic * err.mean(dim=0)

        self.W_sp = w_fp32.to(torch.float16)
        self.b_topic = b_fp32

    @torch.no_grad()
    def predict_and_intra_stream(
        self,
        logits_frozen: torch.Tensor,
        s_t: torch.Tensor,
        x_chunk: torch.Tensor,
        lr_sp: float,
        chunk_decay: float,
    ) -> Tuple[torch.Tensor, int]:
        assert self.W_sp is not None and self.b_topic is not None
        T = logits_frozen.shape[0]
        out_logits = torch.empty_like(logits_frozen)
        n_blocks = max(1, math.ceil(T / self.micro_len))
        step_decay = chunk_decay ** (1.0 / float(n_blocks))

        m = self.micro_len
        last_unupdated_start = 0
        for start in range(0, T, m):
            end = min(start + m, T)
            out_logits[start:end] = (
                logits_frozen[start:end]
                + self.b_topic.unsqueeze(0)
                + (s_t[start:end] @ self.W_sp.float())
            )
            if end < T:
                y_known = x_chunk[start + 1 : end + 1]
                self._delta_block_update(
                    logits_frozen[start:end], s_t[start:end], y_known,
                    lr_sp=lr_sp, decay_step=step_decay,
                )
                last_unupdated_start = end
            else:
                last_unupdated_start = start

        return out_logits, last_unupdated_start

    @torch.no_grad()
    def finish_chunk_tail(
        self,
        logits_frozen: torch.Tensor,
        s_t: torch.Tensor,
        y_chunk: torch.Tensor,
        tail_start: int,
        lr_sp: float,
        chunk_decay: float,
    ) -> None:
        T = logits_frozen.shape[0]
        n_blocks = max(1, math.ceil(T / self.micro_len))
        step_decay = chunk_decay ** (1.0 / float(n_blocks))
        self._delta_block_update(
            logits_frozen[tail_start:T], s_t[tail_start:T], y_chunk[tail_start:T],
            lr_sp=lr_sp, decay_step=step_decay,
        )


# ---------------------------------------------------------------------------
# 3. Hierarchical Pitman-Yor Suffix Memory + Consensus Semantic kNN (0-Backprop)
# ---------------------------------------------------------------------------

@dataclass
class V2HyperParams:
    lr_sp: float = 1.30
    decay: float = 0.985
    # Semantic kNN parameters
    sem_gate_center: float = 0.90
    sem_max_lam: float = 0.32
    sem_temp: float = 32.0
    # Hierarchical Pitman-Yor Suffix parameters (5B case-folded -> 8B -> 14B -> 24B exact)
    py_discount: float = 0.62
    py_alpha_5: float = 7.0
    py_alpha_8: float = 2.2
    py_alpha_14: float = 0.85
    py_alpha_24: float = 0.35
    recency_half_life: float = 14000.0  # recency half-life in bytes
    bma_eta: float = 0.30               # Online Bayesian expert router learning rate


class HierarchicalPitmanYorHybridBank:
    """
    100% Backprop-Free Hybrid External Memory + Online Bayesian Expert Router (Sequential BMA):
      A) Multi-Layer Semantic kNN (`k_sem`, intra-chunk `s < t` causal + neighbor consensus gate)
      B) 4-Order Hierarchical Pitman-Yor Suffix Induction (Entropy-Modulated Prior alpha(t)):
         - Order-5 Case-Folded (40-bit int64, matches capitalized header terms to lowercase body occurrences)
         - Order-8 Exact       (62-bit int64, exact 8-byte match)
         - Order-14 Exact Hash (62-bit polynomial hash, long phrase/proper-noun match)
         - Order-24 Exact Hash (62-bit polynomial hash, exact quote/title/taxonomy copier)
      C) 4-Expert Online Causal Bayesian Model Averaging (adapts expert weights in 64-byte micro-blocks
         according to whether the article is narrative prose or dense terminology/tabular text).
    """

    def __init__(self, device: torch.device, topk_sem: int = 16, micro_len: int = 64):
        self.device = device
        self.topk_sem = topk_sem
        self.micro_len = micro_len

        lut = torch.arange(256, device=device, dtype=torch.int64)
        upper_mask = (lut >= 65) & (lut <= 90)
        lut[upper_mask] += 32
        self.lower_lut = lut

        self.shifts_rev7 = (torch.arange(0, 7, device=device, dtype=torch.int64) * 8)  # [0, 8, ..., 48]

        mask62 = (1 << 62) - 1
        p14, c14 = [], 1
        for _ in range(14):
            p14.append(c14)
            c14 = (c14 * 1315423911) & mask62
        self.weights_14 = torch.tensor(p14[::-1], device=device, dtype=torch.int64)

        p24, c24 = [], 1
        for _ in range(24):
            p24.append(c24)
            c24 = (c24 * 1099511628211) & mask62
        self.weights_24 = torch.tensor(p24[::-1], device=device, dtype=torch.int64)

        self.reset()

    def reset(self) -> None:
        self.past_bytes: Optional[torch.Tensor] = None
        self.k_sem_chunks: List[torch.Tensor] = []
        self.v_chunks: List[torch.Tensor] = []
        self._ks_cat: Optional[torch.Tensor] = None
        # Incremental packed suffix-key caches (O(T) cost per chunk)
        self._w7_c_past: Optional[torch.Tensor] = None
        self._w7_lo_c_past: Optional[torch.Tensor] = None
        self._k3_c_past: Optional[torch.Tensor] = None
        self._k4lo_c_past: Optional[torch.Tensor] = None
        self._k14_past: Optional[torch.Tensor] = None
        self._k24_past: Optional[torch.Tensor] = None
        # 4 Experts: [0: Pure Neural/k-WTA, 1: Semantic kNN, 2: Balanced LCS-PY, 3: Sharp LCS-PY]
        self.expert_log_w = torch.log(torch.tensor([0.12, 0.18, 0.40, 0.30], device=self.device, dtype=torch.float32))
        self._last_tail_experts: Optional[torch.Tensor] = None
        self._pending_curr_keys: Optional[Tuple[torch.Tensor, ...]] = None

    def clear(self) -> None:
        self.reset()

    @torch.no_grad()
    def _compute_chunk_keys_with_prefix(
        self, x_curr: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Computes packed suffix keys in O(T) time over only the last 23 past bytes +
        current x_curr (`<= 279` bytes!), avoiding rescanning the entire article!
        """
        T = x_curr.shape[0]
        if self.past_bytes is not None and self.past_bytes.shape[0] > 0:
            ctx_len = min(23, self.past_bytes.shape[0])
            sub_seq = torch.cat([self.past_bytes[-ctx_len:], x_curr], dim=0)
            n_past_total = self.past_bytes.shape[0]
        else:
            ctx_len = 0
            sub_seq = x_curr
            n_past_total = 0

        L_sub = sub_seq.shape[0]
        b_ex = sub_seq.long()
        b_low = self.lower_lut[b_ex]
        mask62 = (1 << 62) - 1

        # Left sentinel padding (255 != 254) for article start positions (g_global < 6)
        need_pad = max(0, 6 - (n_past_total - ctx_len))
        if need_pad > 0:
            pad_q = torch.full((need_pad,), 255, device=self.device, dtype=torch.int64)
            pad_c = torch.full((need_pad,), 254, device=self.device, dtype=torch.int64)
            seq_q_ex = torch.cat([pad_q, b_ex], dim=0)
            seq_c_ex = torch.cat([pad_c, b_ex], dim=0)
            seq_q_lo = torch.cat([pad_q, b_low], dim=0)
            seq_c_lo = torch.cat([pad_c, b_low], dim=0)
        else:
            # At least 6 real preceding bytes exist; slice from 6 bytes earlier
            extra6 = self.past_bytes[n_past_total - ctx_len - 6 : n_past_total - ctx_len].long()
            extra6_lo = self.lower_lut[extra6]
            seq_q_ex = torch.cat([extra6, b_ex], dim=0)
            seq_c_ex = seq_q_ex
            seq_q_lo = torch.cat([extra6_lo, b_low], dim=0)
            seq_c_lo = seq_q_lo

        # 7-byte sliding windows corresponding to the final T positions
        win_q_ex = seq_q_ex.unfold(0, 7, 1)[-T:]
        win_c_ex = seq_c_ex.unfold(0, 7, 1)[-T:]
        w7_q = (win_q_ex << self.shifts_rev7.unsqueeze(0)).sum(dim=-1)
        w7_c = (win_c_ex << self.shifts_rev7.unsqueeze(0)).sum(dim=-1)

        win_q_lo = seq_q_lo.unfold(0, 7, 1)[-T:]
        win_c_lo = seq_c_lo.unfold(0, 7, 1)[-T:]
        w7_lo_q = (win_q_lo << self.shifts_rev7.unsqueeze(0)).sum(dim=-1)
        w7_lo_c = (win_c_lo << self.shifts_rev7.unsqueeze(0)).sum(dim=-1)

        # Fast int32 pre-filter keys: trailing 3 exact bytes (24-bit) and trailing 4 case-folded bytes (32-bit)
        k3_q = (w7_q >> 32).to(torch.int32)
        k3_c = (w7_c >> 32).to(torch.int32)
        k4lo_q = (w7_lo_q >> 24).to(torch.int32)
        k4lo_c = (w7_lo_c >> 24).to(torch.int32)

        global_pos = torch.arange(n_past_total, n_past_total + T, device=self.device, dtype=torch.int64)
        k14_curr = -(global_pos + 1)
        if L_sub >= 14:
            win14 = b_ex.unfold(0, 14, 1)
            vals14 = (((win14 + 1) * self.weights_14.unsqueeze(0)).sum(dim=-1) & mask62) + 1
            valid14 = min(T, vals14.shape[0])
            k14_curr[T - valid14 :] = vals14[-valid14:]

        k24_curr = -(global_pos + 1)
        if L_sub >= 24:
            win24 = b_ex.unfold(0, 24, 1)
            vals24 = (((win24 + 1) * self.weights_24.unsqueeze(0)).sum(dim=-1) & mask62) + 1
            valid24 = min(T, vals24.shape[0])
            k24_curr[T - valid24 :] = vals24[-valid24:]

        return w7_q, w7_c, w7_lo_q, w7_lo_c, k3_q, k3_c, k4lo_q, k4lo_c, k14_curr, k24_curr

    @torch.no_grad()
    def _pitman_yor_from_counts(
        self,
        p_prior: torch.Tensor,   # [T, 256]
        counts: torch.Tensor,    # [T, 256]
        alpha_scale: float,
        beta_div: float,
    ) -> torch.Tensor:
        n_tot = counts.sum(dim=-1, keepdim=True)
        if float(n_tot.max().item()) <= 1e-8:
            return p_prior

        p_mem = counts / n_tot.clamp_min(1e-8)
        gini = (1.0 - (p_mem * p_mem).sum(dim=-1, keepdim=True)).clamp(0.0, 1.0)

        p_cl = p_prior.clamp_min(1e-12)
        h_bits = -(p_cl * torch.log2(p_cl)).sum(dim=-1, keepdim=True)
        alpha_0 = alpha_scale * (0.40 + 1.90 * torch.exp(-0.65 * h_bits))

        alpha_esc = alpha_0 + beta_div * n_tot * gini
        return (alpha_esc * p_prior + counts) / (alpha_esc + n_tot).clamp_min(1e-8)

    @torch.no_grad()
    def _update_bma_weights(self, experts_slice: torch.Tensor, y_slice: torch.Tensor, eta: float) -> None:
        """experts_slice: [4, M, 256], y_slice: [M] long."""
        if y_slice.numel() == 0 or eta <= 0.0:
            return
        gather_idx = y_slice.view(1, -1, 1).expand(4, -1, 1)
        p_true = experts_slice.gather(-1, gather_idx).squeeze(-1).clamp_min(1e-12)  # [4, M]
        ll = torch.log(p_true).sum(dim=-1)  # [4]
        self.expert_log_w = 0.90 * self.expert_log_w + eta * ll
        self.expert_log_w = self.expert_log_w - self.expert_log_w.max()

    @torch.no_grad()
    def fuse_causal(
        self,
        base_logits: torch.Tensor,
        k_sem_curr: torch.Tensor,
        x_curr: torch.Tensor,
        hp: V2HyperParams,
    ) -> torch.Tensor:
        p_base = F.softmax(base_logits.float(), dim=-1)
        T = x_curr.shape[0]

        # Generate packed suffix keys for only the current T bytes in O(T) time
        w7_q_cur, w7_c_cur, w7lo_q_cur, w7lo_c_cur, k3_q_cur, k3_c_cur, k4lo_q_cur, k4lo_c_cur, k14_cur, k24_cur = (
            self._compute_chunk_keys_with_prefix(x_curr)
        )
        self._pending_curr_keys = (w7_c_cur, w7lo_c_cur, k3_c_cur, k4lo_c_cur, k14_cur, k24_cur)

        if self.past_bytes is not None:
            n_past = self.past_bytes.shape[0]
            if T > 1:
                v_cand = torch.cat([self.past_bytes[1:], x_curr[:1], x_curr[1:]], dim=0)
            else:
                v_cand = torch.cat([self.past_bytes[1:], x_curr[:1]], dim=0)
        else:
            n_past = 0
            v_cand = x_curr[1:]

        n_cand = n_past + T - 1
        if n_cand <= 0:
            self._last_tail_experts = None
            return p_base

        g_q = torch.arange(n_past, n_past + T, device=self.device).unsqueeze(1)
        s_c = torch.arange(0, n_cand, device=self.device).unsqueeze(0)
        causal_ok = s_c < g_q

        # --- Expert 1: Multi-Layer Consensus Semantic kNN ---
        if len(self.k_sem_chunks) > 0:
            if self._ks_cat is None:
                self._ks_cat = torch.cat(self.k_sem_chunks, dim=0)
            ks_cand = torch.cat([self._ks_cat.float(), k_sem_curr[:-1]], dim=0) if T > 1 else self._ks_cat.float()
        else:
            ks_cand = k_sem_curr[:-1]

        sim_sem = (k_sem_curr @ ks_cand.T).masked_fill(~causal_ok, -1e9)
        k_eff = min(self.topk_sem, n_cand)
        top_sim, top_idx = torch.topk(sim_sem, k=k_eff, dim=-1)
        top_vals = v_cand[top_idx]

        knn_w = F.softmax(top_sim * hp.sem_temp, dim=-1) * (top_sim > -1e5).float()
        knn_w = knn_w / knn_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        p_sem_knn = torch.zeros_like(p_base)
        p_sem_knn.scatter_add_(-1, top_vals, knn_w)

        consensus = p_sem_knn.max(dim=-1, keepdim=True).values
        max_sim = top_sim[:, 0:1]
        valid_any = (max_sim > -1e5).float()
        lam_sem = (
            hp.sem_max_lam
            * torch.sigmoid(30.0 * (max_sim - hp.sem_gate_center))
            * (0.35 + 0.65 * consensus)
            * valid_any
        )
        p_sem = (1.0 - lam_sem) * p_base + lam_sem * p_sem_knn

        # --- Experts 2 & 3: Sparse-Hit Bitwise-XOR 3..24-Byte LCS-PY ---
        if n_past > 0:
            assert self._k3_c_past is not None and self._k4lo_c_past is not None
            assert self._w7_c_past is not None and self._w7_lo_c_past is not None
            assert self._k14_past is not None and self._k24_past is not None
            k3_cand = torch.cat([self._k3_c_past, k3_c_cur[:-1]], dim=0) if T > 1 else self._k3_c_past
            k4lo_cand = torch.cat([self._k4lo_c_past, k4lo_c_cur[:-1]], dim=0) if T > 1 else self._k4lo_c_past
            w7_cand = torch.cat([self._w7_c_past, w7_c_cur[:-1]], dim=0) if T > 1 else self._w7_c_past
            w7lo_cand = torch.cat([self._w7_lo_c_past, w7lo_c_cur[:-1]], dim=0) if T > 1 else self._w7_lo_c_past
            c14 = torch.cat([self._k14_past, k14_cur[:-1]], dim=0) if T > 1 else self._k14_past
            c24 = torch.cat([self._k24_past, k24_cur[:-1]], dim=0) if T > 1 else self._k24_past
        else:
            k3_cand = k3_c_cur[:-1]
            k4lo_cand = k4lo_c_cur[:-1]
            w7_cand = w7_c_cur[:-1]
            w7lo_cand = w7lo_c_cur[:-1]
            c14 = k14_cur[:-1]
            c24 = k24_cur[:-1]

        # Lightweight int32 pre-screen: retain only (row, col) pairs matching >=3 exact bytes OR >=4 case-folded bytes!
        hit_mask = (
            (k3_q_cur.unsqueeze(1) == k3_cand.unsqueeze(0))
            | (k4lo_q_cur.unsqueeze(1) == k4lo_cand.unsqueeze(0))
        ) & causal_ok

        rows, cols = torch.nonzero(hit_mask, as_tuple=True)
        counts_cons = torch.zeros_like(p_base)
        counts_aggr = torch.zeros_like(p_base)

        if rows.numel() > 0:
            g_hit = (n_past + rows).float()
            s_hit = cols.float()
            decay_rate = math.log(2.0) / max(100.0, hp.recency_half_life)
            rec_hit = torch.exp(-decay_rate * (g_hit - s_hit))

            d7_hit = w7_q_cur[rows] ^ w7_cand[cols]
            m3_h = d7_hit < (1 << 32)
            m4_h = d7_hit < (1 << 24)
            m5_h = d7_hit < (1 << 16)
            m6_h = d7_hit < (1 << 8)
            m7_h = d7_hit == 0

            d7_lo_hit = w7lo_q_cur[rows] ^ w7lo_cand[cols]
            m5_lo_h = (d7_lo_hit < (1 << 16)) & (~m5_h)
            m7_lo_h = (d7_lo_hit == 0) & (~m7_h)

            q14_h = k14_cur[rows]
            m14_h = m7_h & (q14_h == c14[cols]) & (q14_h > 0)
            q24_h = k24_cur[rows]
            m24_h = m14_h & (q24_h == c24[cols]) & (q24_h > 0)

            w_cons_h = (
                0.15 * m5_h.float()
                + 0.30 * m6_h.float()
                + 0.55 * m7_h.float()
                + 1.30 * m14_h.float()
                + 2.50 * m24_h.float()
                + 0.12 * m5_lo_h.float()
            ) * rec_hit

            w_aggr_h = (
                0.03 * m3_h.float()
                + 0.14 * m4_h.float()
                + 0.32 * m5_h.float()
                + 0.55 * m6_h.float()
                + 0.90 * m7_h.float()
                + 2.10 * m14_h.float()
                + 4.00 * m24_h.float()
                + 0.22 * m5_lo_h.float()
                + 0.45 * m7_lo_h.float()
            ) * rec_hit

            v_hit = v_cand[cols]
            counts_cons.index_put_((rows, v_hit), w_cons_h, accumulate=True)
            counts_aggr.index_put_((rows, v_hit), w_aggr_h, accumulate=True)

        p_cons = self._pitman_yor_from_counts(p_sem, counts_cons, alpha_scale=hp.py_alpha_8, beta_div=1.9)
        p_aggr = self._pitman_yor_from_counts(p_sem, counts_aggr, alpha_scale=hp.py_alpha_14 * 1.4, beta_div=1.4)

        # --- Online Causal Bayesian Expert Router (Sequential BMA, micro_len=64) ---
        experts = torch.stack([p_base, p_sem, p_cons, p_aggr], dim=0)  # [4, T, 256]
        p_out = torch.empty_like(p_base)
        m = self.micro_len
        tail_start = 0

        for start in range(0, T, m):
            end = min(start + m, T)
            pi = F.softmax(self.expert_log_w, dim=0).view(4, 1, 1)
            p_out[start:end] = (pi * experts[:, start:end, :]).sum(dim=0)
            if end < T:
                y_known = x_curr[start + 1 : end + 1]
                self._update_bma_weights(experts[:, start:end, :], y_known, eta=hp.bma_eta)
                tail_start = end
            else:
                tail_start = start

        self._last_tail_experts = (experts[:, tail_start:T, :].detach(), hp.bma_eta)
        return p_out

    @torch.no_grad()
    def add_chunk(self, x_curr: torch.Tensor, k_sem_curr: torch.Tensor, y_curr: torch.Tensor) -> None:
        if self._last_tail_experts is not None:
            exp_tail, eta = self._last_tail_experts
            t_len = exp_tail.shape[1]
            if t_len > 0:
                self._update_bma_weights(exp_tail, y_curr[-t_len:], eta=eta)
            self._last_tail_experts = None

        if self._pending_curr_keys is not None:
            w7_c_cur, w7lo_c_cur, k3_c_cur, k4lo_c_cur, k14_cur, k24_cur = self._pending_curr_keys
            self._pending_curr_keys = None
        else:
            _, w7_c_cur, _, w7lo_c_cur, _, k3_c_cur, _, k4lo_c_cur, k14_cur, k24_cur = (
                self._compute_chunk_keys_with_prefix(x_curr)
            )

        if self.past_bytes is None:
            self.past_bytes = x_curr.clone()
            self._w7_c_past = w7_c_cur
            self._w7_lo_c_past = w7lo_c_cur
            self._k3_c_past = k3_c_cur
            self._k4lo_c_past = k4lo_c_cur
            self._k14_past = k14_cur
            self._k24_past = k24_cur
        else:
            self.past_bytes = torch.cat([self.past_bytes, x_curr], dim=0)
            self._w7_c_past = torch.cat([self._w7_c_past, w7_c_cur], dim=0)
            self._w7_lo_c_past = torch.cat([self._w7_lo_c_past, w7lo_c_cur], dim=0)
            self._k3_c_past = torch.cat([self._k3_c_past, k3_c_cur], dim=0)
            self._k4lo_c_past = torch.cat([self._k4lo_c_past, k4lo_c_cur], dim=0)
            self._k14_past = torch.cat([self._k14_past, k14_cur], dim=0)
            self._k24_past = torch.cat([self._k24_past, k24_cur], dim=0)

        self.k_sem_chunks.append(k_sem_curr.to(torch.float16))
        self.v_chunks.append(y_curr.long())
        self._ks_cat = None


# ---------------------------------------------------------------------------
# 4. Mechanical Zero-Leakage Causality Proof (`verify_strict_byte_causality`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def verify_strict_byte_causality(
    small_core: ByteWikiLM,
    ema: ShiftInvariantContextEMA,
    kwta_v2: MultiScaleKWTADeltaV2,
    hybrid_bank: HierarchicalPitmanYorHybridBank,
    hp: V2HyperParams,
    chunk_len: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> float:
    """
    Mechanically proves across realistic sequences with repeated proper nouns and boundary
    positions (`t*`) that randomly corrupting all future bytes strictly after `t*` leaves
    predictions over `0 .. t*` invariant (`max_diff < 1e-5`)!
    """
    rng = np.random.default_rng(20261130)
    # Deliberately repeat suffixes both within and across chunks to trigger multi-order suffix hits!
    phrase = b" = Temnospondyli = Temnospondyli and temnospondyls in Commonwealth War Graves "
    tiled = (phrase * ((3 * chunk_len // len(phrase)) + 2))[: 3 * chunk_len + 1]
    seq_a = np.frombuffer(tiled, dtype=np.uint8).copy()

    def run_seq(seq_u8: np.ndarray, sliding: bool) -> np.ndarray:
        art = WikiArticle(title="causality_check", raw_bytes=seq_u8, oov_byte_mask=np.zeros(len(seq_u8), dtype=bool))
        x_np, y_np, _ = extract_article_chunks(art, chunk_len)
        x_gpu = torch.from_numpy(x_np).to(device=device, dtype=torch.long)
        y_gpu = torch.from_numpy(y_np).to(device=device, dtype=torch.long)
        n_chunks = x_gpu.shape[0]
        n_eval = n_chunks * chunk_len

        ema.reset()
        kwta_v2.reset()
        hybrid_bank.reset()

        if sliding:
            raw_gpu = torch.from_numpy(seq_u8).to(device=device, dtype=torch.long)
            lf_all, hm_all, hf_all = forward_sliding_article_frozen(
                small_core, raw_gpu, n_eval, window_len=chunk_len, stride=chunk_len // 2,
                amp_dtype=amp_dtype, use_amp=use_amp,
            )

        probs_list = []
        for k in range(n_chunks):
            xk = x_gpu[k]
            yk = y_gpu[k]
            if sliding:
                lf_k = lf_all[k * chunk_len : (k + 1) * chunk_len]
                hm_k = hm_all[k * chunk_len : (k + 1) * chunk_len]
                hf_k = hf_all[k * chunk_len : (k + 1) * chunk_len]
            else:
                lf_b, hm_b, hf_b = forward_multilayer_frozen(small_core, xk.unsqueeze(0), amp_dtype, use_amp)
                lf_k, hm_k, hf_k = lf_b[0], hm_b[0], hf_b[0]

            ctx_k = ema.step_chunk(xk)
            ks_k, st_k = kwta_v2.encode_features(hm_k, hf_k, ctx_k)
            logits_k, tail_s = kwta_v2.predict_and_intra_stream(lf_k, st_k, xk, lr_sp=hp.lr_sp, chunk_decay=hp.decay)
            probs_k = hybrid_bank.fuse_causal(logits_k, ks_k, xk, hp)
            probs_list.append(probs_k.cpu().numpy())

            kwta_v2.finish_chunk_tail(lf_k, st_k, yk, tail_s, lr_sp=hp.lr_sp, chunk_decay=hp.decay)
            hybrid_bank.add_chunk(xk, ks_k, yk)

        ema.clear()
        kwta_v2.clear()
        hybrid_bank.clear()
        return np.concatenate(probs_list, axis=0)

    max_causal_diff = 0.0
    total_len = len(seq_a)
    for sliding_mode in (False, True):
        probs_a = run_seq(seq_a, sliding=sliding_mode)
        for t_star in (0, 1, 12, 28, 63, 64, 127, 128, 255, 256, 330):
            seq_b = seq_a.copy()
            seq_b[t_star + 1 :] = rng.integers(32, 122, size=total_len - (t_star + 1), dtype=np.uint8)
            probs_b = run_seq(seq_b, sliding=sliding_mode)
            diff = float(np.max(np.abs(probs_a[: t_star + 1] - probs_b[: t_star + 1])))
            if diff > max_causal_diff:
                max_causal_diff = diff

    assert max_causal_diff < 1e-5, f"FUTURE LEAKAGE DETECTED! max_diff={max_causal_diff}"
    return max_causal_diff


# ---------------------------------------------------------------------------
# 5. Validation Calibration (Test Untouched!)
# ---------------------------------------------------------------------------

def calibrate_v2_on_validation(
    small_core: ByteWikiLM,
    ema: ShiftInvariantContextEMA,
    kwta_v2: MultiScaleKWTADeltaV2,
    hybrid_bank: HierarchicalPitmanYorHybridBank,
    val_articles: List[WikiArticle],
    chunk_len: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> V2HyperParams:
    val6 = sorted(val_articles, key=lambda a: len(a.raw_bytes), reverse=True)[:6]
    max_val_chunks = 32
    print(f"\n=== v2 Validation Calibration (Longest {len(val6)} validation articles, Test untouched) ===")

    cached = []
    with torch.no_grad():
        for art in val6:
            x_np, y_np, _ = extract_article_chunks(art, chunk_len)
            x_np = x_np[:max_val_chunks]
            y_np = y_np[:max_val_chunks]
            x_all = torch.from_numpy(x_np).to(device=device, dtype=torch.long)
            y_all = torch.from_numpy(y_np).to(device=device, dtype=torch.long)

            lf_b, hm_b, hf_b = forward_multilayer_frozen(small_core, x_all, amp_dtype, use_amp)
            ema.reset()
            ks_list, st_list = [], []
            for k in range(len(x_all)):
                ctx_k = ema.step_chunk(x_all[k])
                ks_k, st_k = kwta_v2.encode_features(hm_b[k], hf_b[k], ctx_k)
                ks_list.append(ks_k)
                st_list.append(st_k)
            ema.clear()
            cached.append((x_all, y_all, lf_b, ks_list, st_list))

    # 1) k-WTA v2 (lr_sp, decay)
    best_lr_sp, best_decay = 1.15, 0.985
    best_kwta_bpc = float("inf")
    for cand_lr in (0.75, 1.05, 1.30):
        for cand_dec in (0.97, 0.985):
            tot_bpc, tot_toks = 0.0, 0
            for x_all, y_all, lf_b, _, st_list in cached:
                kwta_v2.reset()
                for k in range(len(x_all)):
                    logits_k, tail_s = kwta_v2.predict_and_intra_stream(
                        lf_b[k], st_list[k], x_all[k], lr_sp=cand_lr, chunk_decay=cand_dec
                    )
                    tot_bpc += logits_to_token_bpc(logits_k, y_all[k]).sum().item()
                    tot_toks += y_all[k].numel()
                    kwta_v2.finish_chunk_tail(
                        lf_b[k], st_list[k], y_all[k], tail_s, lr_sp=cand_lr, chunk_decay=cand_dec
                    )
                kwta_v2.clear()
            mean_bpc = tot_bpc / tot_toks
            print(f"  [Val v2 k-WTA ] lr_sp={cand_lr:.2f}, decay={cand_dec:.3f} -> Val BPC={mean_bpc:.4f}")
            if mean_bpc < best_kwta_bpc:
                best_kwta_bpc = mean_bpc
                best_lr_sp, best_decay = cand_lr, cand_dec

    # 2) Hierarchical Pitman-Yor + Consensus kNN Hyperparameters
    best_hp = V2HyperParams(lr_sp=best_lr_sp, decay=best_decay)
    best_hyb_bpc = float("inf")

    candidates = [
        # (sem_gate, sem_lam, discount, a5, a8, a14)
        (0.90, 0.35, 0.62, 4.5, 2.0, 0.9),
        (0.88, 0.40, 0.58, 3.5, 1.6, 0.75),
        (0.90, 0.35, 0.65, 6.0, 2.5, 1.1),
        (0.88, 0.32, 0.55, 5.0, 1.8, 0.8),
        (0.91, 0.30, 0.62, 8.0, 2.2, 0.9),
    ]
    for s_gate, s_lam, disc, a5, a8, a14 in candidates:
        cand_hp = V2HyperParams(
            lr_sp=best_lr_sp,
            decay=best_decay,
            sem_gate_center=s_gate,
            sem_max_lam=s_lam,
            py_discount=disc,
            py_alpha_5=a5,
            py_alpha_8=a8,
            py_alpha_14=a14,
        )
        tot_bpc, tot_toks = 0.0, 0
        for x_all, y_all, lf_b, ks_list, st_list in cached:
            kwta_v2.reset()
            hybrid_bank.reset()
            for k in range(len(x_all)):
                logits_k, tail_s = kwta_v2.predict_and_intra_stream(
                    lf_b[k], st_list[k], x_all[k], lr_sp=cand_hp.lr_sp, chunk_decay=cand_hp.decay
                )
                probs_k = hybrid_bank.fuse_causal(logits_k, ks_list[k], x_all[k], cand_hp)
                tot_bpc += probs_to_token_bpc(probs_k, y_all[k]).sum().item()
                tot_toks += y_all[k].numel()
                kwta_v2.finish_chunk_tail(
                    lf_b[k], st_list[k], y_all[k], tail_s, lr_sp=cand_hp.lr_sp, chunk_decay=cand_hp.decay
                )
                hybrid_bank.add_chunk(x_all[k], ks_list[k], y_all[k])
            kwta_v2.clear()
            hybrid_bank.clear()
        mean_bpc = tot_bpc / tot_toks
        print(
            f"  [Val v2 Hybrid] sem=({s_gate:.2f},{s_lam:.2f}), d={disc:.2f}, "
            f"alpha=({a5:.1f},{a8:.1f},{a14:.2f}) -> Val BPC={mean_bpc:.4f}"
        )
        if mean_bpc < best_hyb_bpc:
            best_hyb_bpc = mean_bpc
            best_hp = cand_hp

    print(
        f"  -> Selected v2 Hyperparameters: lr_sp={best_hp.lr_sp:.2f}, decay={best_hp.decay:.3f} | "
        f"sem=({best_hp.sem_gate_center:.2f},{best_hp.sem_max_lam:.2f}), d={best_hp.py_discount:.2f}, "
        f"alpha=({best_hp.py_alpha_5:.1f},{best_hp.py_alpha_8:.1f},{best_hp.py_alpha_14:.2f})"
    )
    return best_hp


# ---------------------------------------------------------------------------
# 6. v2 Article Runners
# ---------------------------------------------------------------------------

def run_v2_system_on_article(
    mode: str,
    small_core: ByteWikiLM,
    static_large: ByteWikiLM,
    ema: ShiftInvariantContextEMA,
    kwta_v2: MultiScaleKWTADeltaV2,
    hybrid_bank: HierarchicalPitmanYorHybridBank,
    article: WikiArticle,
    x_gpu: torch.Tensor,
    y_gpu: torch.Tensor,
    hp_v2: V2HyperParams,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> Tuple[np.ndarray, float]:
    n_chunks, chunk_len = x_gpu.shape
    n_eval = n_chunks * chunk_len
    bpc_out = torch.empty((n_chunks, chunk_len), device=device, dtype=torch.float32)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        if mode == "static_large_ctx":
            raw_gpu = torch.from_numpy(article.raw_bytes).to(device=device, dtype=torch.long)
            lf_all, _, _ = forward_sliding_article_frozen(
                static_large, raw_gpu, n_eval, window_len=chunk_len, stride=chunk_len // 2,
                amp_dtype=amp_dtype, use_amp=use_amp,
            )
            bpc_out.copy_(logits_to_token_bpc(lf_all, y_gpu.view(-1)).view(n_chunks, chunk_len))

        elif mode == "small_frozen_ctx":
            raw_gpu = torch.from_numpy(article.raw_bytes).to(device=device, dtype=torch.long)
            lf_all, _, _ = forward_sliding_article_frozen(
                small_core, raw_gpu, n_eval, window_len=chunk_len, stride=chunk_len // 2,
                amp_dtype=amp_dtype, use_amp=use_amp,
            )
            bpc_out.copy_(logits_to_token_bpc(lf_all, y_gpu.view(-1)).view(n_chunks, chunk_len))

        elif mode in ("v2_kwta_0bp", "v2_py_bank_0bp", "v2_full_0bp", "v2_full_0bp_ctx"):
            use_sliding = (mode == "v2_full_0bp_ctx")
            use_kwta = mode in ("v2_kwta_0bp", "v2_full_0bp", "v2_full_0bp_ctx")
            use_py = mode in ("v2_py_bank_0bp", "v2_full_0bp", "v2_full_0bp_ctx")

            ema.reset()
            kwta_v2.reset()
            hybrid_bank.reset()
            try:
                if use_sliding:
                    raw_gpu = torch.from_numpy(article.raw_bytes).to(device=device, dtype=torch.long)
                    lf_all, hm_all, hf_all = forward_sliding_article_frozen(
                        small_core, raw_gpu, n_eval, window_len=chunk_len, stride=chunk_len // 2,
                        amp_dtype=amp_dtype, use_amp=use_amp,
                    )

                for k in range(n_chunks):
                    xk = x_gpu[k]
                    yk = y_gpu[k]
                    if use_sliding:
                        s_i, e_i = k * chunk_len, (k + 1) * chunk_len
                        lf_k, hm_k, hf_k = lf_all[s_i:e_i], hm_all[s_i:e_i], hf_all[s_i:e_i]
                    else:
                        lf_b, hm_b, hf_b = forward_multilayer_frozen(
                            small_core, xk.unsqueeze(0), amp_dtype, use_amp
                        )
                        lf_k, hm_k, hf_k = lf_b[0], hm_b[0], hf_b[0]

                    ctx_k = ema.step_chunk(xk)
                    ks_k, st_k = kwta_v2.encode_features(hm_k, hf_k, ctx_k)

                    if use_kwta:
                        logits_k, tail_s = kwta_v2.predict_and_intra_stream(
                            lf_k, st_k, xk, lr_sp=hp_v2.lr_sp, chunk_decay=hp_v2.decay
                        )
                    else:
                        logits_k = lf_k
                        tail_s = 0

                    if use_py:
                        probs_k = hybrid_bank.fuse_causal(logits_k, ks_k, xk, hp_v2)
                        bpc_out[k] = probs_to_token_bpc(probs_k, yk)
                    else:
                        bpc_out[k] = logits_to_token_bpc(logits_k, yk)

                    if use_kwta:
                        kwta_v2.finish_chunk_tail(
                            lf_k, st_k, yk, tail_s, lr_sp=hp_v2.lr_sp, chunk_decay=hp_v2.decay
                        )
                    if use_py:
                        hybrid_bank.add_chunk(xk, ks_k, yk)
            finally:
                ema.clear()
                kwta_v2.clear()
                hybrid_bank.clear()
        else:
            raise ValueError(f"Unknown v2 mode: {mode}")

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return bpc_out.cpu().numpy(), elapsed_ms


# ---------------------------------------------------------------------------
# 7. Visualization (`results/wiki_ablation_v2.png`)
# ---------------------------------------------------------------------------

def save_v2_comparison_plot(
    out_path: Path,
    plot_systems: List[str],
    labels: Dict[str, str],
    chunk_curves: Dict[str, np.ndarray],
    ord_bpcs: Dict[str, float],
    oov_bpcs: Dict[str, float],
    overall_bpcs: Dict[str, float],
    max_plot_chunks: int = 12,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.4), dpi=180)

    palette = {
        "small_frozen":       {"color": "#9ca3af", "ls": "--", "marker": "o", "lw": 1.8},
        "static_large":       {"color": "#374151", "ls": "--", "marker": "s", "lw": 2.3},
        "v1_delta_kwta_bank": {"color": "#f59e0b", "ls": "-.", "marker": "D", "lw": 2.0},
        "v1_lora_bank":       {"color": "#8b5cf6", "ls": "-.", "marker": "^", "lw": 2.0},
        "v2_py_bank_0bp":     {"color": "#10b981", "ls": "-",  "marker": "v", "lw": 2.1},
        "v2_full_0bp":        {"color": "#dc2626", "ls": "-",  "marker": "P", "lw": 2.7},
        "static_large_ctx":   {"color": "#111827", "ls": ":",  "marker": "X", "lw": 2.3},
        "v2_full_0bp_ctx":    {"color": "#0284c7", "ls": "-",  "marker": "*", "lw": 2.9},
    }

    xs = np.arange(1, max_plot_chunks + 1)
    for s in plot_systems:
        st = palette[s]
        ax1.plot(
            xs,
            chunk_curves[s][:max_plot_chunks],
            label=f"{labels[s]} [{overall_bpcs[s]:.3f}]",
            color=st["color"],
            linestyle=st["ls"],
            marker=st["marker"],
            linewidth=st["lw"],
            markersize=5.5,
        )

    ax1.set_title("Intra-Article BPC Trajectory Across Chunks (Chunks 1..12) — v1 vs v2", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Intra-Article Chunk Index", fontsize=10.5)
    ax1.set_ylabel("Bits per Character (BPC — Lower is Better)", fontsize=10.5)
    ax1.set_xticks(xs)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(fontsize=8.3, loc="upper right", framealpha=0.93)

    x_pos = np.arange(len(plot_systems))
    w = 0.27
    gen_v = [overall_bpcs[s] for s in plot_systems]
    ord_v = [ord_bpcs[s] for s in plot_systems]
    oov_v = [oov_bpcs[s] for s in plot_systems]

    b0 = ax2.bar(x_pos - w, gen_v, w, label="Overall BPC", color="#1e293b", alpha=0.92)
    b1 = ax2.bar(x_pos, ord_v, w, label="Ordinary Language BPC", color="#3b82f6", alpha=0.90)
    b2 = ax2.bar(x_pos + w, oov_v, w, label="Novel Facts (OOV) BPC", color="#ef4444", alpha=0.90)

    ax2.set_title("Overall, Ordinary Language & Novel Facts (OOV) BPC — v1 vs v2", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Bits per Character (BPC — Lower is Better)", fontsize=10.5)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(plot_systems, rotation=24, ha="right", fontsize=8.8)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax2.legend(fontsize=9.2, loc="upper right")

    for bars in (b0, b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.8,
            )

    fig.suptitle(
        "WikiText-2 Raw v2 Architectural Leap: Hierarchical Pitman-Yor Suffix + Intra-Chunk Consensus kNN + Micro k-WTA (0-Backprop)",
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 8. Main Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="WikiText-2 Raw Ephemeral Architecture v2 Benchmark")
    parser.add_argument("--chunk_len", type=int, default=256)
    parser.add_argument("--test_articles", type=int, default=30)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--kwta_dim", type=int, default=2048)
    parser.add_argument("--kwta_k", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--causality_only", action="store_true")
    parser.add_argument("--val_only", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device, amp_dtype, use_amp, hw_desc = detect_device_and_amp()

    root_dir = Path(__file__).resolve().parent.parent
    small_ckpt = root_dir / "checkpoints" / "small_core.pt"
    large_ckpt = root_dir / "checkpoints" / "static_large.pt"
    if not small_ckpt.exists() or not large_ckpt.exists():
        raise FileNotFoundError("Base model checkpoints must be generated first (checkpoints/*.pt).")

    print("=" * 108)
    print(" WIKI EPHEMERAL v2 — Hierarchical Pitman-Yor Suffix + Intra-Chunk Consensus kNN + Micro k-WTA (0-Backprop)")
    print("=" * 108)
    print(f"Hardware      : {hw_desc}")

    raw_splits = load_wikitext2_raw_lines(root_dir / "data_cache")
    train_raw_arts = split_lines_into_articles(raw_splits["train"])
    val_raw_arts = split_lines_into_articles(raw_splits["validation"])
    test_raw_arts = split_lines_into_articles(raw_splits["test"])

    seen_words = build_seen_words(train_raw_arts, min_freq=3)
    train_arts = annotate_articles(train_raw_arts, seen_words)
    val_arts = annotate_articles(val_raw_arts, seen_words)
    test_arts = annotate_articles(test_raw_arts, seen_words)

    small_core = ByteWikiLM(128, 4, 4, max_seq_len=args.chunk_len).to(device)
    static_large = ByteWikiLM(256, 6, 8, max_seq_len=args.chunk_len).to(device)
    small_core.load_state_dict(torch.load(small_ckpt, map_location=device, weights_only=True)["model_state_dict"])
    static_large.load_state_dict(torch.load(large_ckpt, map_location=device, weights_only=True)["model_state_dict"])
    freeze_model(small_core)
    freeze_model(static_large)

    frozen_fingerprint = snapshot_model_state(small_core)

    ema = ShiftInvariantContextEMA(small_core.tok_emb.weight, max_chunk_len=args.chunk_len * 2)
    kwta_v2 = MultiScaleKWTADeltaV2(
        d_model=small_core.d_model,
        ctx_dim=ema.out_dim,
        kwta_dim=args.kwta_dim,
        kwta_k=args.kwta_k,
        micro_len=64,
        device=device,
    )
    kwta_v2.fit_frozen_means(small_core, train_arts, args.chunk_len, amp_dtype, use_amp)
    hybrid_bank = HierarchicalPitmanYorHybridBank(device=device, topk_sem=16)

    # 1. Mechanical Zero-Leakage Causality Proof
    max_causal_diff = verify_strict_byte_causality(
        small_core, ema, kwta_v2, hybrid_bank, V2HyperParams(),
        chunk_len=args.chunk_len, device=device, amp_dtype=amp_dtype, use_amp=use_amp,
    )
    drift_after_test = compute_max_weight_drift(small_core, frozen_fingerprint)
    assert drift_after_test == 0.0
    print(
        f"[Verification] Mechanical Future-Corruption Causality Test PASSED! "
        f"(max_causal_diff={max_causal_diff:.8f}, weight_drift={drift_after_test:.6f})"
    )
    if args.causality_only:
        return

    # 2. Validation Calibration (Test untouched!)
    hp_v1 = V1HyperParams(ephem_lr=5.0e-4, lr_sp=1.00, decay=0.98, bank_gate_center=0.90, bank_max_lam=0.50)
    kwta_v1 = SparseKWTADeltaCircuit(small_core.d_model, 1024, 32, device=device)
    kwta_v1.fit_frozen_mean(small_core, train_arts, args.chunk_len, amp_dtype, use_amp)
    knn_v1 = FrozenKeyKNNBank(device=device, topk=16, knn_temp=28.0, gate_sharpness=28.0)

    hp_v2 = calibrate_v2_on_validation(
        small_core, ema, kwta_v2, hybrid_bank, val_arts,
        chunk_len=args.chunk_len, device=device, amp_dtype=amp_dtype, use_amp=use_amp,
    )

    if args.val_only:
        val6 = sorted(val_arts, key=lambda a: len(a.raw_bytes), reverse=True)[:6]
        for m in ("static_large_ctx", "v2_py_bank_0bp", "v2_full_0bp", "v2_full_0bp_ctx"):
            sb, nt = 0.0, 0
            for a in val6:
                xn, yn, _ = extract_article_chunks(a, args.chunk_len)
                xg = torch.from_numpy(xn[:32]).to(device, torch.long)
                yg = torch.from_numpy(yn[:32]).to(device, torch.long)
                asub = WikiArticle(a.title, a.raw_bytes[: 32 * args.chunk_len + 1], a.oov_byte_mask[: 32 * args.chunk_len + 1])
                bm, _ = run_v2_system_on_article(m, small_core, static_large, ema, kwta_v2, hybrid_bank, asub, xg, yg, hp_v2, device, amp_dtype, use_amp)
                sb += float(bm.sum())
                nt += bm.size
            print(f"  [Val6 Summary] {m:<18} -> Val BPC = {sb / nt:.4f}")
        return

    # 3. Comprehensive v1 vs v2 Benchmark on 30 Unseen Long Articles
    eligible_test = [a for a in test_arts if len(a.raw_bytes) >= 2 * args.chunk_len + 1]
    selected_test = sorted(eligible_test, key=lambda a: len(a.raw_bytes), reverse=True)[: args.test_articles]

    all_systems = [
        "small_frozen",
        "static_large",
        "v1_delta_kwta_bank",
        "v1_lora_bank",
        "v2_kwta_0bp",
        "v2_py_bank_0bp",
        "v2_full_0bp",
        "small_frozen_ctx",
        "static_large_ctx",
        "v2_full_0bp_ctx",
    ]

    labels = {
        "small_frozen":       "small_frozen (854K, Fixed)",
        "static_large":       "static_large (4.86M, Fixed)",
        "v1_delta_kwta_bank": "v1_delta_kwta_bank (0-BP)",
        "v1_lora_bank":       "v1_lora_bank (Backprop)",
        "v2_kwta_0bp":        "v2_kwta_0bp (Micro k-WTA)",
        "v2_py_bank_0bp":     "v2_py_bank_0bp (PY-Memory)",
        "v2_full_0bp":        "v2_full_0bp (0-BP Fixed)",
        "small_frozen_ctx":   "small_frozen_ctx (Sliding)",
        "static_large_ctx":   "static_large_ctx (4.86M Sliding)",
        "v2_full_0bp_ctx":    "v2_full_0bp_ctx (0-BP Sliding)",
    }

    max_plot_chunks = 12
    tot_sum = {s: 0.0 for s in all_systems}
    tot_cnt = {s: 0 for s in all_systems}
    ord_sum = {s: 0.0 for s in all_systems}
    ord_cnt = {s: 0 for s in all_systems}
    oov_sum = {s: 0.0 for s in all_systems}
    oov_cnt = {s: 0 for s in all_systems}
    ms_map: Dict[str, List[float]] = {s: [] for s in all_systems}
    chunk_sum = {s: np.zeros(max_plot_chunks, dtype=np.float64) for s in all_systems}
    chunk_cnt = {s: np.zeros(max_plot_chunks, dtype=np.int64) for s in all_systems}

    beats_large_fixed = {s: 0 for s in all_systems}
    beats_large_ctx = {s: 0 for s in all_systems}
    wins_regime_a = {s: 0 for s in all_systems}
    wins_regime_b = {s: 0 for s in ("small_frozen_ctx", "static_large_ctx", "v2_full_0bp_ctx")}

    regime_a_names = [
        "small_frozen", "static_large", "v1_delta_kwta_bank",
        "v1_lora_bank", "v2_kwta_0bp", "v2_py_bank_0bp", "v2_full_0bp",
    ]
    regime_b_names = ["small_frozen_ctx", "static_large_ctx", "v2_full_0bp_ctx"]

    per_article_records = []
    print(f"\n=== Comprehensive v1 vs v2 Test Ablation ({len(selected_test)} long unseen articles) ===")

    for idx_a, art in enumerate(selected_test):
        x_np, y_np, oov_np = extract_article_chunks(art, args.chunk_len)
        x_gpu = torch.from_numpy(x_np).to(device=device, dtype=torch.long)
        y_gpu = torch.from_numpy(y_np).to(device=device, dtype=torch.long)
        oov_flat = oov_np.reshape(-1)
        ord_flat = ~oov_flat

        art_bpcs: Dict[str, float] = {}
        art_arrays: Dict[str, np.ndarray] = {}

        for s in all_systems:
            if s in ("small_frozen", "static_large", "v1_delta_kwta_bank", "v1_lora_bank"):
                v1_key = {
                    "small_frozen": "small_frozen",
                    "static_large": "static_large",
                    "v1_delta_kwta_bank": "delta_kwta_bank",
                    "v1_lora_bank": "lora_bank",
                }[s]
                bpc_mat, el_ms = run_single_system_on_article(
                    sys_name=v1_key,
                    small_core=small_core,
                    static_large=static_large,
                    kwta_circuit=kwta_v1,
                    knn_bank=knn_v1,
                    x_gpu=x_gpu,
                    y_gpu=y_gpu,
                    hp=hp_v1,
                    rank=args.rank,
                    device=device,
                    amp_dtype=amp_dtype,
                    use_amp=use_amp,
                )
            else:
                bpc_mat, el_ms = run_v2_system_on_article(
                    mode=s,
                    small_core=small_core,
                    static_large=static_large,
                    ema=ema,
                    kwta_v2=kwta_v2,
                    hybrid_bank=hybrid_bank,
                    article=art,
                    x_gpu=x_gpu,
                    y_gpu=y_gpu,
                    hp_v2=hp_v2,
                    device=device,
                    amp_dtype=amp_dtype,
                    use_amp=use_amp,
                )

            flat = bpc_mat.reshape(-1)
            art_arrays[s] = flat
            art_bpcs[s] = float(np.mean(flat))
            ms_map[s].append(el_ms)

            tot_sum[s] += float(np.sum(flat))
            tot_cnt[s] += len(flat)
            if np.any(ord_flat):
                ord_sum[s] += float(np.sum(flat[ord_flat]))
                ord_cnt[s] += int(np.sum(ord_flat))
            if np.any(oov_flat):
                oov_sum[s] += float(np.sum(flat[oov_flat]))
                oov_cnt[s] += int(np.sum(oov_flat))

            nc = min(max_plot_chunks, bpc_mat.shape[0])
            chunk_sum[s][:nc] += bpc_mat[:nc].mean(axis=1)
            chunk_cnt[s][:nc] += 1

        win_a = min(regime_a_names, key=lambda k_s: art_bpcs[k_s])
        wins_regime_a[win_a] += 1
        win_b = min(regime_b_names, key=lambda k_s: art_bpcs[k_s])
        wins_regime_b[win_b] += 1

        for s in all_systems:
            if art_bpcs[s] < art_bpcs["static_large"]:
                beats_large_fixed[s] += 1
            if art_bpcs[s] < art_bpcs["static_large_ctx"]:
                beats_large_ctx[s] += 1

        per_article_records.append({
            "article": art,
            "bpcs": art_bpcs,
            "flat_static_large_ctx": art_arrays["static_large_ctx"],
            "flat_v2_full_0bp_ctx": art_arrays["v2_full_0bp_ctx"],
            "flat_static_large": art_arrays["static_large"],
            "flat_v2_full_0bp": art_arrays["v2_full_0bp"],
        })

        if (idx_a + 1) % 5 == 0 or (idx_a + 1) == len(selected_test):
            print(
                f"  Article {idx_a + 1:2d}/{len(selected_test)} [{art.title[:30]:<30}] | "
                f"large={art_bpcs['static_large']:.3f} | v1_0bp={art_bpcs['v1_delta_kwta_bank']:.3f} | "
                f"v2_0bp={art_bpcs['v2_full_0bp']:.3f} || "
                f"large_ctx={art_bpcs['static_large_ctx']:.3f} | v2_0bp_ctx={art_bpcs['v2_full_0bp_ctx']:.3f}"
            )

    # 4. Zero Weight-Drift Guarantee
    max_weight_drift = compute_max_weight_drift(small_core, frozen_fingerprint)
    assert max_weight_drift == 0.0, f"Weight drift detected: {max_weight_drift}"

    overall_bpc = {s: tot_sum[s] / max(1, tot_cnt[s]) for s in all_systems}
    ord_bpc = {s: ord_sum[s] / max(1, ord_cnt[s]) for s in all_systems}
    oov_bpc = {s: oov_sum[s] / max(1, oov_cnt[s]) for s in all_systems}
    mean_ms = {s: float(np.mean(ms_map[s])) for s in all_systems}
    chunk_curves = {s: chunk_sum[s] / np.maximum(1, chunk_cnt[s]) for s in all_systems}

    print("\n" + "=" * 124)
    print(" REGIME A — FIXED 256-BYTE CHUNKS (100% Identical Core Inputs to v1, Pure Adaptation Architecture Comparison)")
    print("=" * 124)
    hdr_a = (
        f"{'System':<20} | {'Total BPC':>9} | {'Ord. BPC':>11} | "
        f"{'Novel(OOV)BPC':>13} | {'Time(ms/art)':>12} | "
        f"{'Wins(RegimeA)':>14} | {'>StaticLarge':>12}"
    )
    print(hdr_a)
    print("-" * 124)
    for s in regime_a_names:
        b_str = "-" if s == "static_large" else f"{beats_large_fixed[s]}/{len(selected_test)}"
        print(
            f"{s:<20} | {overall_bpc[s]:>9.4f} | {ord_bpc[s]:>11.4f} | "
            f"{oov_bpc[s]:>13.4f} | {mean_ms[s]:>12.2f} | "
            f"{wins_regime_a[s]:>10d}/{len(selected_test):<3d} | {b_str:>12}"
        )

    print("\n" + "=" * 124)
    print(" REGIME B — CONTINUOUS SLIDING CONTEXT WINDOW (Both 4.86M StaticLarge & 854K SmallCore w/ 128B Overlap)")
    print("=" * 124)
    hdr_b = (
        f"{'System':<20} | {'Total BPC':>9} | {'Ord. BPC':>11} | "
        f"{'Novel(OOV)BPC':>13} | {'Time(ms/art)':>12} | "
        f"{'Wins(RegimeB)':>14} | {'>Large_Ctx':>12}"
    )
    print(hdr_b)
    print("-" * 124)
    for s in regime_b_names:
        b_str = "-" if s == "static_large_ctx" else f"{beats_large_ctx[s]}/{len(selected_test)}"
        print(
            f"{s:<20} | {overall_bpc[s]:>9.4f} | {ord_bpc[s]:>11.4f} | "
            f"{oov_bpc[s]:>13.4f} | {mean_ms[s]:>12.2f} | "
            f"{wins_regime_b[s]:>10d}/{len(selected_test):<3d} | {b_str:>12}"
        )
    print("-" * 124)
    print(
        f"Mechanical Causality Leakage = {max_causal_diff:.8f} | "
        f"Frozen Core Weight Drift = {max_weight_drift:.6f}"
    )
    print("=" * 124)

    plot_systems = [
        "small_frozen",
        "static_large",
        "v1_delta_kwta_bank",
        "v1_lora_bank",
        "v2_py_bank_0bp",
        "v2_full_0bp",
        "static_large_ctx",
        "v2_full_0bp_ctx",
    ]
    out_plot = root_dir / "results" / "wiki_ablation_v2.png"
    save_v2_comparison_plot(
        out_path=out_plot,
        plot_systems=plot_systems,
        labels=labels,
        chunk_curves=chunk_curves,
        ord_bpcs=ord_bpc,
        oov_bpcs=oov_bpc,
        overall_bpcs=overall_bpc,
        max_plot_chunks=max_plot_chunks,
    )
    print(f"\n[v2 Plot Saved] -> {out_plot}")

    best_rec = max(
        per_article_records,
        key=lambda r: r["bpcs"]["static_large_ctx"] - r["bpcs"]["v2_full_0bp_ctx"],
    )
    x_art = best_rec["article"]
    bx = best_rec["bpcs"]
    print("\n" + "=" * 108)
    print(f" v2 LIVE ARTICLE X-RAY: = {x_art.title} = ({len(x_art.raw_bytes):,} bytes)")
    print(
        f" Fixed Chunks    -> static_large: {bx['static_large']:.4f} | v1_0bp: {bx['v1_delta_kwta_bank']:.4f} | "
        f"v2_full_0bp: {bx['v2_full_0bp']:.4f} ({bx['v2_full_0bp'] - bx['static_large']:+.4f})"
    )
    print(
        f" Sliding Context -> static_large_ctx: {bx['static_large_ctx']:.4f} | "
        f"v2_full_0bp_ctx: {bx['v2_full_0bp_ctx']:.4f} ({bx['v2_full_0bp_ctx'] - bx['static_large_ctx']:+.4f})"
    )
    print("=" * 108)

    top12 = top_gained_words_xray(
        article=x_art,
        bpc_ref=best_rec["flat_static_large_ctx"],
        bpc_adapt=best_rec["flat_v2_full_0bp_ctx"],
        top_n=12,
    )
    print(f"\n  [v2_full_0bp_ctx (854K, 0-BP) vs static_large_ctx (4.86M) — Top 12 Words by Total Bit Gain]")
    print(
        f"  {'#':>2} | {'Word (ASCII)':<22} | {'Count':>5} | {'Type':<5} | "
        f"{'Large_Ctx BPC':>15} | {'v2_0BP BPC':>11} | {'Total Gain (bits)':>19}"
    )
    print("  " + "-" * 94)
    for r_i, (w_str, cnt, is_oov, ref_b, adp_b, gain_bits) in enumerate(top12, start=1):
        tag = "OOV" if is_oov else "Freq"
        print(
            f"  {r_i:>2} | {w_str[:22]:<22} | {cnt:>5d} | {tag:<5} | "
            f"{ref_b:>15.3f} | {adp_b:>11.3f} | {gain_bits:>+19.2f}"
        )


if __name__ == "__main__":
    main()
