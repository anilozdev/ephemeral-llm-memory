"""
Unified zero-backpropagation Rust (`PyO3`) + Subspace GPU Ephemeral Memory Engine (`v3.2`).

Unifies:
- `ActiveVocabKWTA`: <16 MB sparse subspace analytical delta-rule fast weights (`O(M_act)`).
- `RustEphemeralCore`: O(1) `FxHashMap` inverted-index `1, 2, 3, 5`-token LCS Pitman-Yor +
  multi-layer consensus kNN + online 4-expert Sequential BMA.
- Subspace Log-Sum-Exp & exact subspace Shannon entropy (`0` full-vocab `[T, V]` clones).
- Frozen-key 2-Hop entity-bridge episodic retrieval + Entropy/Gini safety-gated decoding.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

import ephemeral_rust


@dataclass
class EphemeralConfig:
    """Default zero-tuning hyperparameters for `EphemeralEngine` and `EphemeralSession`."""

    kwta_dim: int = 2048
    kwta_k: int = 48
    micro_len: int = 64
    max_active_vocab: int = 4096
    max_sem_tokens: int = 8192
    lr_sp: float = 1.20
    decay: float = 0.985
    py_alpha_cons: float = 2.6
    py_alpha_aggr: float = 1.25
    recency_half_life: float = 2500.0
    bma_eta: float = 0.28
    # Decoding safety gate thresholds (preserves low-entropy reasoning & multi-branch logic)
    decode_min_entropy_bits: float = 0.75
    decode_max_gini: float = 0.22
    seed: int = 2029


class EphemeralEngine:
    """
    Hybrid GPU (`bfloat16/float32` subspace k-WTA) + Native Rust (`RustEphemeralCore` PyO3)
    zero-backpropagation ephemeral memory engine for any frozen CausalLM.
    """

    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        device: torch.device,
        cfg: Optional[EphemeralConfig] = None,
    ):
        self.d_model = int(d_model)
        self.vocab_size = int(vocab_size)
        self.device = device
        self.cfg = cfg or EphemeralConfig()

        gen = torch.Generator(device=device)
        gen.manual_seed(self.cfg.seed)
        proj_kwta = torch.randn(
            2 * self.d_model,
            self.cfg.kwta_dim,
            device=device,
            generator=gen,
            dtype=torch.float32,
        )
        self.proj_dtype = (
            torch.bfloat16
            if (device.type == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float32
        )
        self.P_kwta = F.normalize(proj_kwta, p=2, dim=0, eps=1e-8).to(self.proj_dtype)

        self.mu_mid = torch.zeros(1, self.d_model, device=device, dtype=torch.float32)
        self.mu_final = torch.zeros(1, self.d_model, device=device, dtype=torch.float32)

        self.rust_core = ephemeral_rust.RustEphemeralCore(
            vocab_size=self.vocab_size,
            max_act=self.cfg.max_active_vocab,
            micro_len=self.cfg.micro_len,
            py_alpha_cons=self.cfg.py_alpha_cons,
            py_alpha_aggr=self.cfg.py_alpha_aggr,
            recency_half_life=self.cfg.recency_half_life,
            bma_eta=self.cfg.bma_eta,
        )

        # Preallocated GPU subspace buffers (zero per-document malloc churn)
        self.W_sp = torch.zeros(
            self.cfg.kwta_dim, self.cfg.max_active_vocab, device=device, dtype=torch.float32
        )
        self.b_act = torch.zeros(self.cfg.max_active_vocab, device=device, dtype=torch.float32)
        self.active_ids_buf = torch.empty(
            (self.cfg.max_active_vocab,), device=device, dtype=torch.long
        )
        self.active_ids_gpu = self.active_ids_buf[:0]
        self.k_sem_buf = torch.empty(
            (self.cfg.max_sem_tokens, self.d_model), device=device, dtype=self.proj_dtype
        )
        self.n_sem_past = 0

        # Episodic spans for Bounded-KV 2-hop retrieval: (mean_vec, fine_vecs, token_ids)
        self.episodic_spans: List[Tuple[torch.Tensor, torch.Tensor, List[int]]] = []
        self.rust_cpu_time_ms = 0.0

    def reset(self) -> None:
        """Clear all session-local fast weights, semantic buffers, episodic spans, and Rust state."""
        m_prev = self.active_ids_gpu.numel()
        if m_prev > 0:
            self.W_sp[:, :m_prev].zero_()
            self.b_act[:m_prev].zero_()
        self.active_ids_gpu = self.active_ids_buf[:0]
        self.n_sem_past = 0
        self.episodic_spans.clear()
        self.rust_core.reset()

    def clear(self) -> None:
        self.reset()

    @torch.no_grad()
    def encode_dual_states(
        self, h_mid: torch.Tensor, h_final: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode `(h_mid, h_final)` into normalized semantic keys `k_sem` and sparse cones `s_t`."""
        nm = F.layer_norm(h_mid.float(), (self.d_model,))
        nf = F.normalize(h_final.float() - self.mu_final, p=2, dim=-1, eps=1e-6)
        nm = F.normalize(nm - self.mu_mid, p=2, dim=-1, eps=1e-6)
        joint = F.normalize(
            torch.cat([0.55 * nm, 1.00 * nf], dim=-1), p=2, dim=-1, eps=1e-6
        ).to(self.proj_dtype)

        z = F.relu(joint @ self.P_kwta).float()
        k_eff = min(self.cfg.kwta_k, z.shape[-1])
        topv, topi = torch.topk(z, k=k_eff, dim=-1)
        s = torch.zeros_like(z)
        s.scatter_(-1, topi, topv)
        s_t = F.normalize(s, p=2, dim=-1, eps=1e-6)
        return nf.to(self.proj_dtype), s_t

    @torch.no_grad()
    def _update_kwta_subspace(
        self,
        lf_blk: torch.Tensor,
        lse_blk: torch.Tensor,
        st_blk: torch.Tensor,
        y_blk_np: np.ndarray,
        step_decay: float,
    ) -> None:
        """Exact V-vocabulary analytical Softmax Delta rule restricted to `M_act` active columns."""
        t_r0 = time.perf_counter()
        act_np, loc_y_np = self.rust_core.register_and_map_tokens(y_blk_np)
        self.rust_cpu_time_ms += (time.perf_counter() - t_r0) * 1000.0

        m_act = len(act_np)
        if m_act == 0:
            return

        prev_m = self.active_ids_gpu.numel()
        if m_act > prev_m:
            new_slice = torch.from_numpy(act_np[prev_m:m_act]).to(
                device=self.device, dtype=torch.long
            )
            self.active_ids_buf[prev_m:m_act].copy_(new_slice)
            self.active_ids_gpu = self.active_ids_buf[:m_act]

        local_y = torch.from_numpy(loc_y_np).to(device=self.device, dtype=torch.long)
        z_act0 = lf_blk.index_select(-1, self.active_ids_gpu).float()
        m0 = lse_blk
        s_inact = (1.0 - torch.exp(z_act0 - m0).sum(dim=-1, keepdim=True)).clamp_min(0.0)

        # Cone-count normalization guarantees spectral radius <= 1.0
        active_counts = (st_blk > 0).float().sum(dim=0, keepdim=True).clamp_min(1.0)
        s_eff = st_blk / active_counts

        w_sub = self.W_sp[:, :m_act]
        b_sub = self.b_act[:m_act]
        y_oh = torch.zeros((len(y_blk_np), m_act), device=self.device, dtype=torch.float32)
        y_oh.scatter_(
            1,
            local_y.clamp_min(0).unsqueeze(1),
            (local_y >= 0).to(torch.float32).unsqueeze(1),
        )

        for p_idx in range(2):
            if p_idx == 0 and step_decay < 1.0:
                w_sub.mul_(step_decay)
            z_act = z_act0 + b_sub.unsqueeze(0) + (st_blk @ w_sub)
            m_new = torch.maximum(m0, z_act.max(dim=-1, keepdim=True).values)
            exp_act = torch.exp(z_act - m_new)
            denom = s_inact * torch.exp(m0 - m_new) + exp_act.sum(dim=-1, keepdim=True)
            p_act = exp_act / denom.clamp_min(1e-12)

            err_act = y_oh - p_act
            w_sub.addmm_(s_eff.T, err_act, beta=1.0, alpha=self.cfg.lr_sp)
            if p_idx == 0:
                b_sub.mul_(0.992).add_(err_act.mean(dim=0), alpha=0.04)

    def _ensure_sem_capacity(self, needed: int) -> None:
        if needed <= self.k_sem_buf.shape[0]:
            return
        new_cap = max(needed, self.k_sem_buf.shape[0] * 2)
        new_buf = torch.empty(
            (new_cap, self.d_model), device=self.device, dtype=self.proj_dtype
        )
        if self.n_sem_past > 0:
            new_buf[: self.n_sem_past].copy_(self.k_sem_buf[: self.n_sem_past])
        self.k_sem_buf = new_buf

    @torch.no_grad()
    def step_chunk_nll_and_update(
        self,
        logits_raw: torch.Tensor,
        h_mid: torch.Tensor,
        h_final: torch.Tensor,
        x_np: np.ndarray,
        y_np: np.ndarray,
        x_gpu: torch.Tensor,
        y_gpu: torch.Tensor,
        record_spans: bool = False,
        span_len: int = 112,
    ) -> np.ndarray:
        """
        Strictly causal streaming evaluation + online update for a token chunk `[T]`:
        1. Evaluates subspace k-WTA predictions and streams observed intra-chunk prefixes `x_np[1:]`
           while withholding `y_np[-1]`.
        2. Computes exact subspace Shannon entropy and causal semantic top-64 neighbors.
        3. Runs Rust `fuse_chunk` (`O(1)` inverted index) without passing `y_np`.
        4. Evaluates target NLL first, then commits trailing targets and tokens into memory.
        """
        T = logits_raw.shape[0]
        k_sem_proj, s_t = self.encode_dual_states(h_mid, h_final)

        lse_raw = torch.logsumexp(logits_raw.float(), dim=-1, keepdim=True)
        p_raw = F.softmax(logits_raw, dim=-1)
        ez_raw = (p_raw * logits_raw).sum(dim=-1, keepdim=True).float()

        m = self.cfg.micro_len
        n_blocks = max(1, math.ceil(T / m))
        step_decay = self.cfg.decay ** (1.0 / float(n_blocks))

        p_base_y_blocks = []
        p_base_next_blocks = []
        h_bits_blocks = []

        tail_start = 0
        for start in range(0, T, m):
            end = min(start + m, T)
            lf_sub = logits_raw[start:end]
            lse_sub = lse_raw[start:end]
            ez_sub = ez_raw[start:end]
            st_sub = s_t[start:end]
            m_act = self.active_ids_gpu.numel()

            if m_act > 0:
                delta_act = self.b_act[:m_act].unsqueeze(0) + (st_sub @ self.W_sp[:, :m_act])
                z_act0 = lf_sub.index_select(-1, self.active_ids_gpu).float()
                z_act_new = z_act0 + delta_act
                p_act0 = torch.exp(z_act0 - lse_sub)
                s_inact = (1.0 - p_act0.sum(dim=-1, keepdim=True)).clamp_min(0.0)
                m_new = torch.maximum(lse_sub, z_act_new.max(dim=-1, keepdim=True).values)
                lse_adp = m_new + torch.log(
                    (
                        s_inact * torch.exp(lse_sub - m_new)
                        + torch.exp(z_act_new - m_new).sum(dim=-1, keepdim=True)
                    ).clamp_min(1e-12)
                )

                ez_inact = torch.exp(lse_sub - lse_adp) * (
                    ez_sub - (p_act0 * z_act0).sum(dim=-1, keepdim=True)
                )
                p_act_new = torch.exp(z_act_new - lse_adp)
                ez_adp = ez_inact + (p_act_new * z_act_new).sum(dim=-1, keepdim=True)
                h_sub = ((lse_adp - ez_adp) / math.log(2.0)).clamp_min(0.0).squeeze(-1)

                y_sub = y_gpu[start:end]
                z_y = lf_sub.gather(-1, y_sub.unsqueeze(-1)).float()
                act_match_y = y_sub.unsqueeze(1) == self.active_ids_gpu.unsqueeze(0)
                z_y = z_y + (act_match_y.float() * delta_act).sum(dim=-1, keepdim=True)
                p_y_sub = torch.exp(z_y - lse_adp).squeeze(-1)

                nx_sub = x_gpu[start + 1 : end + 1] if end < T else x_gpu[start + 1 : end]
                if nx_sub.numel() > 0:
                    b_nx = nx_sub.numel()
                    z_nx = lf_sub[:b_nx].gather(-1, nx_sub.unsqueeze(-1)).float()
                    act_match_nx = nx_sub.unsqueeze(1) == self.active_ids_gpu.unsqueeze(0)
                    z_nx = z_nx + (act_match_nx.float() * delta_act[:b_nx]).sum(
                        dim=-1, keepdim=True
                    )
                    p_nx_sub = torch.exp(z_nx - lse_adp[:b_nx]).squeeze(-1)
                    p_base_next_blocks.append(p_nx_sub)
            else:
                h_sub = ((lse_sub - ez_sub) / math.log(2.0)).clamp_min(0.0).squeeze(-1)
                y_sub = y_gpu[start:end]
                z_y = lf_sub.gather(-1, y_sub.unsqueeze(-1)).float()
                p_y_sub = torch.exp(z_y - lse_sub).squeeze(-1)
                nx_sub = x_gpu[start + 1 : end + 1] if end < T else x_gpu[start + 1 : end]
                if nx_sub.numel() > 0:
                    b_nx = nx_sub.numel()
                    z_nx = lf_sub[:b_nx].gather(-1, nx_sub.unsqueeze(-1)).float()
                    p_base_next_blocks.append(torch.exp(z_nx - lse_sub[:b_nx]).squeeze(-1))

            p_base_y_blocks.append(p_y_sub)
            h_bits_blocks.append(h_sub)

            if end < T:
                self._update_kwta_subspace(
                    lf_sub, lse_sub, st_sub, x_np[start + 1 : end + 1], step_decay
                )
                tail_start = end
            else:
                tail_start = start

        p_base_y_all = torch.cat(p_base_y_blocks, dim=0)
        h_bits_all = torch.cat(h_bits_blocks, dim=0)
        p_base_next_all = (
            torch.cat(p_base_next_blocks, dim=0)
            if p_base_next_blocks
            else torch.empty((0,), device=self.device, dtype=torch.float32)
        )

        # Causal Semantic kNN top-64
        n_past = self.n_sem_past
        n_cand = n_past + T - 1
        if n_cand > 0:
            if n_past > 0:
                ks_cand = (
                    torch.cat([self.k_sem_buf[:n_past], k_sem_proj[:-1]], dim=0)
                    if T > 1
                    else self.k_sem_buf[:n_past]
                )
            else:
                ks_cand = k_sem_proj[:-1]

            g_q = torch.arange(n_past, n_past + T, device=self.device).unsqueeze(1)
            s_c = torch.arange(0, n_cand, device=self.device).unsqueeze(0)
            sim_sem = (k_sem_proj @ ks_cand.T).float().masked_fill(s_c >= g_q, -1e9)
            k_eff = min(64, n_cand)
            top_sim, top_idx = torch.topk(sim_sem, k=k_eff, dim=-1)
        else:
            top_sim = torch.full((T, 1), -1e9, device=self.device, dtype=torch.float32)
            top_idx = torch.zeros((T, 1), device=self.device, dtype=torch.long)

        # Single concatenated host transfer + Rust O(1) fusion
        n_nx = p_base_next_all.numel()
        k_cols = top_sim.shape[1]
        packed_f32 = (
            torch.cat(
                [h_bits_all, p_base_y_all, p_base_next_all, top_sim.reshape(-1)], dim=0
            )
            .cpu()
            .numpy()
        )
        h_cpu = np.ascontiguousarray(packed_f32[:T], dtype=np.float32)
        py_cpu = np.ascontiguousarray(packed_f32[T : 2 * T], dtype=np.float32)
        pnx_cpu = np.ascontiguousarray(packed_f32[2 * T : 2 * T + n_nx], dtype=np.float32)
        sim_cpu = np.ascontiguousarray(
            packed_f32[2 * T + n_nx :].reshape(T, k_cols), dtype=np.float32
        )
        idx_cpu = np.ascontiguousarray(top_idx.cpu().numpy(), dtype=np.int64)
        x_contig = np.ascontiguousarray(x_np, dtype=np.int64)

        t_r1 = time.perf_counter()
        beta_out, sp_rows, sp_toks, sp_probs = self.rust_core.fuse_chunk(
            x_contig, h_cpu, sim_cpu, idx_cpu, pnx_cpu, True
        )

        # 1) Measure target NLL BEFORE committing targets (0 future leakage)
        p_true = beta_out * py_cpu
        if len(sp_rows) > 0:
            hit_y = sp_toks == y_np[sp_rows]
            if np.any(hit_y):
                np.add.at(p_true, sp_rows[hit_y], sp_probs[hit_y])
        nll_vec = -np.log(np.clip(p_true, 1e-12, None)).astype(np.float32)

        # 2) Commit trailing block & append tokens into O(1) Rust inverted index
        y_tail_contig = np.ascontiguousarray(y_np[tail_start:T], dtype=np.int64)
        py_tail_contig = np.ascontiguousarray(py_cpu[tail_start:T], dtype=np.float32)
        self.rust_core.commit_chunk(x_contig, y_tail_contig, py_tail_contig)
        self.rust_cpu_time_ms += (time.perf_counter() - t_r1) * 1000.0

        self._update_kwta_subspace(
            logits_raw[tail_start:T],
            lse_raw[tail_start:T],
            s_t[tail_start:T],
            y_tail_contig,
            step_decay,
        )

        self._ensure_sem_capacity(n_past + T)
        self.k_sem_buf[n_past : n_past + T].copy_(k_sem_proj)
        self.n_sem_past += T

        if record_spans:
            self._record_episodic_spans(k_sem_proj, x_contig, span_len=span_len)

        return nll_vec

    @torch.no_grad()
    def ingest_chunk(
        self,
        logits_raw: torch.Tensor,
        h_mid: torch.Tensor,
        h_final: torch.Tensor,
        x_np: np.ndarray,
        y_np: np.ndarray,
        span_len: int = 112,
    ) -> None:
        """Fast ingestion of a known context chunk into k-WTA fast weights, Rust LCS, and episodic spans."""
        T = logits_raw.shape[0]
        k_sem_proj, s_t = self.encode_dual_states(h_mid, h_final)
        lse_raw = torch.logsumexp(logits_raw.float(), dim=-1, keepdim=True)

        m = self.cfg.micro_len
        n_blocks = max(1, math.ceil(T / m))
        step_decay = self.cfg.decay ** (1.0 / float(n_blocks))

        for start in range(0, T, m):
            end = min(start + m, T)
            self._update_kwta_subspace(
                logits_raw[start:end],
                lse_raw[start:end],
                s_t[start:end],
                np.ascontiguousarray(y_np[start:end], dtype=np.int64),
                step_decay,
            )

        x_contig = np.ascontiguousarray(x_np, dtype=np.int64)
        self.rust_core.commit_chunk(x_contig, None, None)

        self._ensure_sem_capacity(self.n_sem_past + T)
        self.k_sem_buf[self.n_sem_past : self.n_sem_past + T].copy_(k_sem_proj)
        self.n_sem_past += T

    @torch.no_grad()
    def rebuild_episodic_spans(self, all_tokens_np: np.ndarray, span_len: int = 112) -> None:
        """Build seamless overlapping episodic spans across the full contiguous stream (zero chunk seams)."""
        self.episodic_spans.clear()
        n_tok = min(self.n_sem_past, len(all_tokens_np))
        if n_tok < 8:
            return
        stride_sp = max(32, span_len // 2)
        ks_f32 = self.k_sem_buf[:n_tok].float()
        for s_i in range(0, n_tok, stride_sp):
            e_i = min(s_i + span_len, n_tok)
            if e_i - s_i >= 16 or s_i == 0:
                sub_sem = ks_f32[s_i:e_i]
                mean_vec = F.normalize(sub_sem.mean(dim=0), p=2, dim=-1, eps=1e-6)
                fine_vecs = sub_sem[::3].to(torch.float16)
                self.episodic_spans.append(
                    (mean_vec, fine_vecs, all_tokens_np[s_i:e_i].tolist())
                )
            if e_i >= n_tok:
                break

    def _record_episodic_spans(
        self, k_sem_proj: torch.Tensor, x_np: np.ndarray, span_len: int = 112
    ) -> None:
        T = len(x_np)
        stride_sp = max(32, span_len // 2)
        ks_f32 = k_sem_proj.float()
        for s_i in range(0, T, stride_sp):
            e_i = min(s_i + span_len, T)
            if e_i - s_i >= 16:
                sub_sem = ks_f32[s_i:e_i]
                mean_vec = F.normalize(sub_sem.mean(dim=0), p=2, dim=-1, eps=1e-6)
                fine_vecs = sub_sem[::4].to(torch.float16)
                self.episodic_spans.append((mean_vec, fine_vecs, x_np[s_i:e_i].tolist()))

    @torch.no_grad()
    def retrieve_two_hop_spans(
        self,
        q_token_vecs: torch.Tensor,
        q_token_ids: List[int],
        top_m: int = 3,
    ) -> List[Tuple[int, List[int]]]:
        """
        Frozen-key 2-Hop entity-bridge episodic retrieval (zero external embedder, zero backprop):
        - Hop 1: ColBERT-style fine-grained MaxSim (`q_token_vecs @ span_fine_vecs.T`) + rare-token IDF.
        - Hop 2: Extracts discriminative rare bridge entities from Hop-1 and expands the query
          to capture secondary rule/value spans with zero direct lexical overlap to the user question.
        """
        if not self.episodic_spans:
            return []
        n_sp = len(self.episodic_spans)

        df_counts: Dict[int, int] = {}
        span_sets: List[set] = []
        for _, _, sp_toks in self.episodic_spans:
            st = set(sp_toks)
            span_sets.append(st)
            for t in st:
                df_counts[t] = df_counts.get(t, 0) + 1

        q_norm = F.normalize(q_token_vecs.float(), p=2, dim=-1, eps=1e-6)
        q_mean = F.normalize(q_norm.mean(dim=0), p=2, dim=-1, eps=1e-6)

        sem_scores = torch.zeros(n_sp, device=self.device, dtype=torch.float32)
        for i, (m_vec, f_vecs, _) in enumerate(self.episodic_spans):
            mean_s = float((m_vec @ q_mean).item())
            max_s = float((q_norm @ f_vecs.float().T).max(dim=-1).values.mean().item())
            sem_scores[i] = 0.45 * mean_s + 0.55 * max_s

        if float(sem_scores.max().item()) > float(sem_scores.min().item()):
            sem_norm = (sem_scores - sem_scores.min()) / (
                sem_scores.max() - sem_scores.min() + 1e-6
            )
        else:
            sem_norm = sem_scores

        def idf_overlap_score(token_set: set, power: float = 2.0) -> torch.Tensor:
            vals = []
            max_df = max(2, (n_sp * 2) // 5)
            for st in span_sets:
                ov = token_set & st
                sc = sum(
                    math.log(1.0 + n_sp / float(df_counts[t])) ** power
                    for t in ov
                    if df_counts[t] <= max_df
                )
                vals.append(sc)
            vt = torch.tensor(vals, device=self.device, dtype=torch.float32)
            if float(vt.max().item()) > 0:
                vt = vt / vt.max().clamp_min(1e-6)
            return vt

        q_set = set(q_token_ids)
        lex_hop1 = idf_overlap_score(q_set, power=1.8)
        hop1_scores = 0.50 * sem_norm + 0.50 * lex_hop1
        best_hop1_idx = int(torch.argmax(hop1_scores).item())

        max_bridge_df = max(4, n_sp // 3)
        bridge_tokens = {
            t
            for t in span_sets[best_hop1_idx]
            if 2 <= df_counts.get(t, 999) <= max_bridge_df and t not in q_set
        }
        # Weight rare bridge entities (df=2..3) sharply so proper-noun links beat generic words
        bridge_only_lex = idf_overlap_score(bridge_tokens, power=2.8) if bridge_tokens else lex_hop1
        bridge_all_lex = idf_overlap_score(q_set | bridge_tokens, power=2.0)

        hop1_mean_vec, hop1_fine_vecs, _ = self.episodic_spans[best_hop1_idx]
        hop1_f32 = hop1_fine_vecs.float()
        bridge_sem = torch.zeros(n_sp, device=self.device, dtype=torch.float32)
        q_hop1_blend = F.normalize(0.55 * q_mean + 0.45 * hop1_mean_vec, p=2, dim=-1, eps=1e-6)
        for i, (m_vec, f_vecs, _) in enumerate(self.episodic_spans):
            ms = float((m_vec @ q_hop1_blend).item())
            f_max = float((hop1_f32 @ f_vecs.float().T).max(dim=-1).values.mean().item())
            bridge_sem[i] = 0.50 * ms + 0.50 * f_max

        if float(bridge_sem.max().item()) > float(bridge_sem.min().item()):
            bridge_sem = (bridge_sem - bridge_sem.min()) / (
                bridge_sem.max() - bridge_sem.min() + 1e-6
            )

        hop2_scores = (
            0.25 * hop1_scores
            + 0.40 * bridge_only_lex
            + 0.15 * bridge_all_lex
            + 0.20 * bridge_sem
        )

        # Select distinct non-overlapping spans: Slot 1 = Hop-1 anchor, Slot 2 = Hop-2 bridge, Slot 3+ = combined
        selected: List[int] = [best_hop1_idx]
        k = min(top_m, n_sp)

        def overlaps_selected(cand_idx: int) -> bool:
            st_c = span_sets[cand_idx]
            if not st_c:
                return False
            for s_idx in selected:
                if abs(cand_idx - s_idx) <= 1:
                    return True
                st_s = span_sets[s_idx]
                inter = len(st_c & st_s)
                union = max(1, len(st_c | st_s))
                if inter / union > 0.55:
                    return True
            return False

        order_hop2 = torch.argsort(hop2_scores, descending=True).tolist()
        for idx_c in order_hop2:
            if len(selected) >= k:
                break
            if int(idx_c) not in selected and not overlaps_selected(int(idx_c)):
                selected.append(int(idx_c))

        # Fallback if strict Jaccard NMS left slots unfilled
        if len(selected) < k:
            for idx_c in order_hop2:
                if len(selected) >= k:
                    break
                if int(idx_c) not in selected:
                    selected.append(int(idx_c))

        return [(idx_s, self.episodic_spans[idx_s][2]) for idx_s in selected]

    @torch.no_grad()
    def decode_step_probs(
        self,
        raw_next_logits: torch.Tensor,
        st_step: torch.Tensor,
        gen_history: List[int],
        in_final_answer: bool = True,
        stop_ids: Tuple[int, ...] = (),
        allowed_token_set: Optional[set] = None,
    ) -> torch.Tensor:
        """
        Entropy + Gini safety-gated token probability fusion during autoregressive generation:
        - Never intervenes during `Reasoning:` (`in_final_answer=False`) or when confident (`H < 1.35` or `p_max > 0.65`).
        - Never copies suffixes from single-occurrence `N=1` bigrams or ambiguous continuations (`Gini > decode_max_gini`).
        - Locks multi-token identifiers/codes inside `Final Answer:` when base entropy is high and continuation is unique.
        """
        logits_f32 = raw_next_logits.float()
        lse_raw = torch.logsumexp(logits_f32, dim=-1, keepdim=True)
        p_raw = torch.exp(logits_f32 - lse_raw)

        # Never interfere with chain-of-thought reasoning steps or stop tokens
        if not in_final_answer:
            return p_raw

        top_prob, top_tok = torch.max(p_raw[0], dim=-1)
        if int(top_tok.item()) in stop_ids:
            return p_raw

        ez_raw = (p_raw * logits_f32).sum(dim=-1, keepdim=True)
        h_bits = float(((lse_raw - ez_raw) / math.log(2.0)).clamp_min(0.0).item())

        min_h = max(1.35, self.cfg.decode_min_entropy_bits)
        if h_bits < min_h or float(top_prob.item()) > 0.65:
            return p_raw

        m_act = self.active_ids_gpu.numel()
        if m_act > 0 and allowed_token_set is None:
            gate = 0.55 / (1.0 + math.exp(-3.0 * (h_bits - 1.65)))
            delta_act = gate * (
                self.b_act[:m_act].unsqueeze(0) + (st_step @ self.W_sp[:, :m_act])
            )
            adp_logits = logits_f32.clone()
            adp_logits.index_add_(-1, self.active_ids_gpu, delta_act)
            p_base = F.softmax(adp_logits, dim=-1)
        else:
            p_base = p_raw

        if self.rust_core.past_len() < 4 or len(gen_history) < 2:
            return p_base

        tail_np = np.ascontiguousarray(gen_history[-3:], dtype=np.int64)
        scale_base, gini_step, cont_toks, cont_probs = self.rust_core.query_decode_suffix(
            tail_np, float(h_bits), 1.2, 1.5
        )
        if len(cont_toks) == 0 or gini_step > self.cfg.decode_max_gini:
            return p_base

        if allowed_token_set is not None:
            keep_mask = np.array([int(t) in allowed_token_set for t in cont_toks], dtype=bool)
            if not np.all(keep_mask):
                return p_base

        p_fused = p_base * float(scale_base)
        toks_gpu = torch.from_numpy(cont_toks).to(device=self.device, dtype=torch.long)
        probs_gpu = torch.from_numpy(cont_probs).to(device=self.device, dtype=torch.float32)
        p_fused[0].index_add_(0, toks_gpu, probs_gpu)

        for sid in stop_ids:
            if 0 <= sid < p_fused.shape[-1]:
                p_fused[0, sid] = torch.maximum(p_fused[0, sid], p_raw[0, sid])
        return p_fused / p_fused.sum(dim=-1, keepdim=True).clamp_min(1e-8)
