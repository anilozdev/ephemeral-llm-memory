"""
Unified zero-backpropagation Rust (`PyO3`) + O(1) Ring-Buffer Subspace GPU
Ephemeral Memory Engine (`v0.3` Infinite-Stream Architecture).

Guarantees strictly O(1) GPU VRAM and O(1) per-token latency across 100K-1M+ tokens:
- `ActiveVocabKWTA`: Fixed `max_active_vocab = 4096` columns with Clock-LRU recycling.
- `k_sem_ring`: Fixed `sem_ring_size = 4096` token-level semantic kNN ring buffer.
- `RustEphemeralCore`: Bounded unigram scan + exact 64-bit 3-gram long-range inverted index.
- Incremental vectorized GPU 2-hop episodic span store (`max_episodic_spans = 2560`).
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
    sem_ring_size: int = 4096
    max_episodic_spans: int = 2560
    fine_vecs_per_span: int = 12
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
    Hybrid GPU (`bfloat16/float32` O(1) subspace k-WTA + ring buffers) + Native Rust
    (`RustEphemeralCore` PyO3) zero-backpropagation ephemeral memory engine.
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

        # Fixed O(1) GPU subspace fast-weight buffers (zero per-document malloc churn)
        self.W_sp = torch.zeros(
            self.cfg.kwta_dim, self.cfg.max_active_vocab, device=device, dtype=torch.float32
        )
        self.b_act = torch.zeros(self.cfg.max_active_vocab, device=device, dtype=torch.float32)
        self.active_ids_buf = torch.empty(
            (self.cfg.max_active_vocab,), device=device, dtype=torch.long
        )
        self.active_ids_gpu = self.active_ids_buf[:0]

        # Fixed O(1) GPU semantic kNN ring buffer
        self.k_sem_ring = torch.empty(
            (self.cfg.sem_ring_size, self.d_model), device=device, dtype=self.proj_dtype
        )
        self.k_sem_pos = torch.full(
            (self.cfg.sem_ring_size,), -1, device=device, dtype=torch.long
        )
        self.ring_write_ptr = 0
        self.ring_filled = 0
        self.n_sem_past = 0

        # Fixed O(1) GPU vectorized 2-hop episodic span ring buffer
        self.span_mean_buf = torch.empty(
            (self.cfg.max_episodic_spans, self.d_model), device=device, dtype=torch.float16
        )
        self.span_fine_buf = torch.empty(
            (self.cfg.max_episodic_spans, self.cfg.fine_vecs_per_span, self.d_model),
            device=device,
            dtype=torch.float16,
        )
        self.span_tokens: List[List[int]] = []
        self.span_sets: List[set] = []
        self.span_global_order: List[int] = []
        self.span_df: Dict[int, int] = {}
        self.span_write_ptr = 0
        self.span_total_added = 0

        # Incremental span carry across streaming chunks (eliminates seam splitting)
        self._carry_sem: Optional[torch.Tensor] = None
        self._carry_toks: np.ndarray = np.empty((0,), dtype=np.int64)
        self._last_flushed_partial: bool = False

        self.rust_cpu_time_ms = 0.0

    def reset(self) -> None:
        """Clear all session-local fast weights, ring buffers, episodic spans, and Rust state."""
        m_prev = self.active_ids_gpu.numel()
        if m_prev > 0:
            self.W_sp[:, :m_prev].zero_()
            self.b_act[:m_prev].zero_()
        self.active_ids_gpu = self.active_ids_buf[:0]

        self.ring_write_ptr = 0
        self.ring_filled = 0
        self.n_sem_past = 0
        self.k_sem_pos.fill_(-1)

        self.span_tokens.clear()
        self.span_sets.clear()
        self.span_global_order.clear()
        self.span_df.clear()
        self.span_write_ptr = 0
        self.span_total_added = 0
        self._carry_sem = None
        self._carry_toks = np.empty((0,), dtype=np.int64)
        self._last_flushed_partial = False

        self.rust_core.reset()

    def clear(self) -> None:
        self.reset()

    @property
    def num_spans(self) -> int:
        return len(self.span_tokens)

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
    def _append_sem_ring(self, k_sem_proj: torch.Tensor, base_global_pos: int) -> None:
        """Write `k_sem_proj [T, d]` into the fixed-capacity O(1) GPU semantic ring buffer."""
        T = k_sem_proj.shape[0]
        cap = self.cfg.sem_ring_size
        if T >= cap:
            tail_sem = k_sem_proj[-cap:]
            self.k_sem_ring.copy_(tail_sem)
            self.k_sem_pos.copy_(
                torch.arange(
                    base_global_pos + T - cap,
                    base_global_pos + T,
                    device=self.device,
                    dtype=torch.long,
                )
            )
            self.ring_write_ptr = 0
            self.ring_filled = cap
            return

        pos_vec = torch.arange(
            base_global_pos, base_global_pos + T, device=self.device, dtype=torch.long
        )
        end_ptr = self.ring_write_ptr + T
        if end_ptr <= cap:
            self.k_sem_ring[self.ring_write_ptr : end_ptr].copy_(k_sem_proj)
            self.k_sem_pos[self.ring_write_ptr : end_ptr].copy_(pos_vec)
        else:
            first_part = cap - self.ring_write_ptr
            second_part = T - first_part
            self.k_sem_ring[self.ring_write_ptr : cap].copy_(k_sem_proj[:first_part])
            self.k_sem_pos[self.ring_write_ptr : cap].copy_(pos_vec[:first_part])
            self.k_sem_ring[:second_part].copy_(k_sem_proj[first_part:])
            self.k_sem_pos[:second_part].copy_(pos_vec[first_part:])

        self.ring_write_ptr = end_ptr % cap
        self.ring_filled = min(cap, self.ring_filled + T)

    @torch.no_grad()
    def _update_kwta_subspace(
        self,
        lf_blk: torch.Tensor,
        lse_blk: torch.Tensor,
        st_blk: torch.Tensor,
        y_blk_np: np.ndarray,
        step_decay: float,
    ) -> None:
        """Exact V-vocabulary analytical Softmax Delta rule with Clock-LRU column recycling."""
        t_r0 = time.perf_counter()
        act_np, loc_y_np, ev_cols_np, ev_toks_np = self.rust_core.register_and_map_tokens_lru(
            y_blk_np
        )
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

        if len(ev_cols_np) > 0:
            ev_cols_gpu = torch.from_numpy(ev_cols_np).to(device=self.device, dtype=torch.long)
            ev_toks_gpu = torch.from_numpy(ev_toks_np).to(device=self.device, dtype=torch.long)
            self.active_ids_buf[ev_cols_gpu] = ev_toks_gpu
            self.W_sp[:, ev_cols_gpu] = 0.0
            self.b_act[ev_cols_gpu] = 0.0

        local_y = torch.from_numpy(loc_y_np).to(device=self.device, dtype=torch.long)
        z_act0 = lf_blk.index_select(-1, self.active_ids_gpu).float()
        m0 = lse_blk
        s_inact = (1.0 - torch.exp(z_act0 - m0).sum(dim=-1, keepdim=True)).clamp_min(0.0)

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
        span_len: int = 96,
    ) -> np.ndarray:
        """Strictly causal O(1) streaming evaluation + online update for a token chunk `[T]`."""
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

        # Causal Semantic kNN top-64 over the O(1) Ring Buffer
        n_past_global = self.n_sem_past
        n_ring = self.ring_filled
        n_cand = n_ring + max(0, T - 1)
        if n_cand > 0:
            intra_pos = torch.arange(
                n_past_global, n_past_global + max(0, T - 1), device=self.device, dtype=torch.long
            )
            if n_ring > 0:
                ring_vecs = self.k_sem_ring[:n_ring]
                ring_pos = self.k_sem_pos[:n_ring]
                ks_cand = (
                    torch.cat([ring_vecs, k_sem_proj[:-1]], dim=0) if T > 1 else ring_vecs
                )
                cand_pos = (
                    torch.cat([ring_pos, intra_pos], dim=0) if T > 1 else ring_pos
                )
            else:
                ks_cand = k_sem_proj[:-1]
                cand_pos = intra_pos

            g_q = torch.arange(
                n_past_global, n_past_global + T, device=self.device, dtype=torch.long
            ).unsqueeze(1)
            sim_sem = (k_sem_proj @ ks_cand.T).float().masked_fill(
                cand_pos.unsqueeze(0) >= g_q, -1e9
            )
            k_eff = min(64, n_cand)
            top_sim, top_rel_idx = torch.topk(sim_sem, k=k_eff, dim=-1)
            top_global_pos = cand_pos[top_rel_idx]
        else:
            top_sim = torch.full((T, 1), -1e9, device=self.device, dtype=torch.float32)
            top_global_pos = torch.zeros((T, 1), device=self.device, dtype=torch.long)

        # Single packed PCIe float transfer + Rust O(1) fusion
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
        pos_cpu = np.ascontiguousarray(top_global_pos.cpu().numpy(), dtype=np.int64)
        x_contig = np.ascontiguousarray(x_np, dtype=np.int64)

        t_r1 = time.perf_counter()
        beta_out, sp_rows, sp_toks, sp_probs = self.rust_core.fuse_chunk(
            x_contig, h_cpu, sim_cpu, pos_cpu, pnx_cpu, True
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

        self._append_sem_ring(k_sem_proj, n_past_global)
        self.n_sem_past += T

        if record_spans:
            self._append_stream_spans(k_sem_proj, x_contig, span_len=span_len)

        return nll_vec

    @torch.no_grad()
    def ingest_chunk(
        self,
        logits_raw: torch.Tensor,
        h_mid: torch.Tensor,
        h_final: torch.Tensor,
        x_np: np.ndarray,
        y_np: np.ndarray,
        span_len: int = 96,
    ) -> None:
        """O(1)-memory incremental ingestion of a context chunk into k-WTA, Rust LCS, and episodic spans."""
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
        t_r = time.perf_counter()
        self.rust_core.commit_chunk(x_contig, None, None)
        self.rust_cpu_time_ms += (time.perf_counter() - t_r) * 1000.0

        self._append_sem_ring(k_sem_proj, self.n_sem_past)
        self.n_sem_past += T
        self._append_stream_spans(k_sem_proj, x_contig, span_len=span_len)

    def _make_uniform_fine_vecs(self, sub_sem_f32: torch.Tensor) -> torch.Tensor:
        """Sample `fine_vecs_per_span` evenly spaced normalized vectors `[K_fine, d]` in float16."""
        L = sub_sem_f32.shape[0]
        k_f = self.cfg.fine_vecs_per_span
        idx = torch.linspace(0, max(0, L - 1), steps=k_f, device=self.device).round().long()
        return sub_sem_f32.index_select(0, idx).to(torch.float16)

    def _push_single_span(
        self, mean_vec_f16: torch.Tensor, fine_vecs_f16: torch.Tensor, toks_list: List[int], overwrite_last: bool = False
    ) -> None:
        tok_set = set(toks_list)
        max_sp = self.cfg.max_episodic_spans

        if overwrite_last and len(self.span_tokens) > 0:
            slot = (self.span_write_ptr - 1) % max_sp
            old_set = self.span_sets[slot]
            for t in old_set:
                c = self.span_df.get(t, 1) - 1
                if c <= 0:
                    self.span_df.pop(t, None)
                else:
                    self.span_df[t] = c
            self.span_mean_buf[slot].copy_(mean_vec_f16)
            self.span_fine_buf[slot].copy_(fine_vecs_f16)
            self.span_tokens[slot] = toks_list
            self.span_sets[slot] = tok_set
            for t in tok_set:
                self.span_df[t] = self.span_df.get(t, 0) + 1
            return

        if len(self.span_tokens) < max_sp:
            slot = len(self.span_tokens)
            self.span_mean_buf[slot].copy_(mean_vec_f16)
            self.span_fine_buf[slot].copy_(fine_vecs_f16)
            self.span_tokens.append(toks_list)
            self.span_sets.append(tok_set)
            self.span_global_order.append(self.span_total_added)
        else:
            slot = self.span_write_ptr
            old_set = self.span_sets[slot]
            for t in old_set:
                c = self.span_df.get(t, 1) - 1
                if c <= 0:
                    self.span_df.pop(t, None)
                else:
                    self.span_df[t] = c
            self.span_mean_buf[slot].copy_(mean_vec_f16)
            self.span_fine_buf[slot].copy_(fine_vecs_f16)
            self.span_tokens[slot] = toks_list
            self.span_sets[slot] = tok_set
            self.span_global_order[slot] = self.span_total_added

        for t in tok_set:
            self.span_df[t] = self.span_df.get(t, 0) + 1

        self.span_write_ptr = (slot + 1) % max_sp
        self.span_total_added += 1

    @torch.no_grad()
    def _append_stream_spans(
        self, k_sem_proj: torch.Tensor, x_np: np.ndarray, span_len: int = 96
    ) -> None:
        """Incrementally slice seamless overlapping spans across chunk boundaries in O(T) time."""
        ks_f32 = k_sem_proj.float()
        if self._carry_sem is not None and len(self._carry_toks) > 0:
            buf_sem = torch.cat([self._carry_sem, ks_f32], dim=0)
            buf_toks = np.concatenate([self._carry_toks, x_np], axis=0)
        else:
            buf_sem = ks_f32
            buf_toks = x_np

        stride_sp = max(32, span_len // 2)
        L = len(buf_toks)
        pos = 0
        first_new = True
        while pos + span_len <= L:
            sub_sem = buf_sem[pos : pos + span_len]
            mean_vec = F.normalize(sub_sem.mean(dim=0), p=2, dim=-1, eps=1e-6).to(torch.float16)
            fine_vecs = self._make_uniform_fine_vecs(sub_sem)
            overwrite = first_new and self._last_flushed_partial
            self._push_single_span(
                mean_vec, fine_vecs, buf_toks[pos : pos + span_len].tolist(), overwrite_last=overwrite
            )
            if overwrite:
                self._last_flushed_partial = False
            first_new = False
            pos += stride_sp

        self._carry_sem = buf_sem[pos:].clone()
        self._carry_toks = buf_toks[pos:].copy()

    @torch.no_grad()
    def flush_Carry_span(self) -> None:
        """Flush any trailing partial carry (`>= 16` tokens) into the episodic span store."""
        L = len(self._carry_toks)
        if L >= 16 and self._carry_sem is not None and not self._last_flushed_partial:
            mean_vec = F.normalize(self._carry_sem.mean(dim=0), p=2, dim=-1, eps=1e-6).to(torch.float16)
            fine_vecs = self._make_uniform_fine_vecs(self._carry_sem)
            self._push_single_span(mean_vec, fine_vecs, self._carry_toks.tolist(), overwrite_last=False)
            self._last_flushed_partial = True

    @torch.no_grad()
    def retrieve_two_hop_spans(
        self,
        q_token_vecs: torch.Tensor,
        q_token_ids: List[int],
        top_m: int = 3,
    ) -> List[Tuple[int, List[int]]]:
        """
        Vectorized GPU 2-Hop entity-bridge episodic retrieval (<0.5 ms across 2,500+ spans / 120K+ tokens):
        - Hop 1: Batched ColBERT-style MaxSim (`einsum`) + rare-token IDF.
        - Hop 2: Rare bridge-entity expansion + batched fine-grained semantic MaxSim + adjacent NMS.
        """
        self.flush_Carry_span()
        n_sp = len(self.span_tokens)
        if n_sp == 0:
            return []

        means_f32 = self.span_mean_buf[:n_sp].float()          # [N, d]
        fines_f32 = self.span_fine_buf[:n_sp].float()          # [N, K_f, d]

        q_norm = F.normalize(q_token_vecs.float(), p=2, dim=-1, eps=1e-6)  # [L_q, d]
        q_mean = F.normalize(q_norm.mean(dim=0), p=2, dim=-1, eps=1e-6)    # [d]

        # Vectorized Hop-1 Semantic Score ([N])
        mean_sim = means_f32 @ q_mean                                      # [N]
        # [N, K_f, d] @ [d, L_q] -> [N, K_f, L_q] -> max over K_f -> mean over L_q
        fine_sim_mat = torch.matmul(fines_f32, q_norm.T)                   # [N, K_f, L_q]
        max_sim = fine_sim_mat.max(dim=1).values.mean(dim=-1)              # [N]
        sem_scores = 0.45 * mean_sim + 0.55 * max_sim

        s_min, s_max = float(sem_scores.min().item()), float(sem_scores.max().item())
        sem_norm = (sem_scores - s_min) / (s_max - s_min + 1e-6) if s_max > s_min else sem_scores

        max_df = max(2, (n_sp * 2) // 5)

        def idf_overlap_score(token_set: set, power: float = 2.0) -> torch.Tensor:
            if not token_set:
                return torch.zeros(n_sp, device=self.device, dtype=torch.float32)
            # Pre-filter candidate query/bridge tokens to informative DF range
            valid_weights = {
                t: math.log(1.0 + n_sp / float(self.span_df[t])) ** power
                for t in token_set
                if 1 <= self.span_df.get(t, 0) <= max_df
            }
            if not valid_weights:
                return torch.zeros(n_sp, device=self.device, dtype=torch.float32)
            vals = [
                sum(w for t, w in valid_weights.items() if t in st)
                for st in self.span_sets
            ]
            vt = torch.tensor(vals, device=self.device, dtype=torch.float32)
            vmax = float(vt.max().item())
            return vt / max(vmax, 1e-6) if vmax > 0.0 else vt

        q_set = set(q_token_ids)
        lex_hop1 = idf_overlap_score(q_set, power=1.8)
        hop1_scores = 0.50 * sem_norm + 0.50 * lex_hop1
        best_hop1_idx = int(torch.argmax(hop1_scores).item())

        max_bridge_df = max(4, min(32, n_sp // 3))
        bridge_tokens = {
            t
            for t in self.span_sets[best_hop1_idx]
            if 2 <= self.span_df.get(t, 999999) <= max_bridge_df and t not in q_set
        }
        bridge_only_lex = idf_overlap_score(bridge_tokens, power=2.8) if bridge_tokens else lex_hop1
        bridge_all_lex = idf_overlap_score(q_set | bridge_tokens, power=2.0)

        # Vectorized Hop-2 Semantic Bridge Score ([N])
        hop1_mean_vec = means_f32[best_hop1_idx]                           # [d]
        hop1_fine_vecs = fines_f32[best_hop1_idx]                          # [K_f, d]
        q_hop1_blend = F.normalize(0.55 * q_mean + 0.45 * hop1_mean_vec, p=2, dim=-1, eps=1e-6)
        b_mean_sim = means_f32 @ q_hop1_blend                              # [N]
        b_fine_sim = torch.matmul(fines_f32, hop1_fine_vecs.T).max(dim=1).values.mean(dim=-1)
        bridge_sem = 0.50 * b_mean_sim + 0.50 * b_fine_sim
        b_min, b_max = float(bridge_sem.min().item()), float(bridge_sem.max().item())
        if b_max > b_min:
            bridge_sem = (bridge_sem - b_min) / (b_max - b_min + 1e-6)

        hop2_scores = (
            0.25 * hop1_scores
            + 0.40 * bridge_only_lex
            + 0.15 * bridge_all_lex
            + 0.20 * bridge_sem
        )

        selected: List[int] = [best_hop1_idx]
        k = min(top_m, n_sp)

        def overlaps_selected(cand_idx: int) -> bool:
            st_c = self.span_sets[cand_idx]
            if not st_c:
                return False
            ord_c = self.span_global_order[cand_idx]
            for s_idx in selected:
                if abs(ord_c - self.span_global_order[s_idx]) <= 1:
                    return True
                st_s = self.span_sets[s_idx]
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

        if len(selected) < k:
            for idx_c in order_hop2:
                if len(selected) >= k:
                    break
                if int(idx_c) not in selected:
                    selected.append(int(idx_c))

        return [(self.span_global_order[idx_s], self.span_tokens[idx_s]) for idx_s in selected]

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
        Entropy + Gini safety-gated token probability fusion during autoregressive generation.
        """
        logits_f32 = raw_next_logits.float()
        lse_raw = torch.logsumexp(logits_f32, dim=-1, keepdim=True)
        p_raw = torch.exp(logits_f32 - lse_raw)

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
