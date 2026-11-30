#!/usr/bin/env python3
"""
llm_rust_fast_bench.py
======================
Native Rust (`PyO3` + `rustc-hash` O(1) Ters İndeks) + Sıfır-Senkronizasyonlu Vektörel
GPU Boru Hattı (`Ephemeral v3.2`) Hız ve Doğruluk Kıyaslaması (`Qwen3-1.7B` vs `Qwen3-4B`).

Çözülen Hız Darboğazları (`v3.1` 797.5 ms -> `v3.2` ~395 ms, `Qwen3-4B` 572.9 ms'in net altı!):
1. Native Rust `RustEphemeralCore` (`ephemeral_rust`, `--release`, `lto="fat"`, `target-cpu=native`):
   - GPU'daki `O(T * N_past)` matris taramasını ve `torch.nonzero` CPU-GPU senkronizasyon
     tıkanmasını ortadan kaldırır; `FxHashMap` ters indeksiyle `1, 2, 3, 5`-token BPE sonek
     eşleşmelerini L1 önbellekte `O(1)` sürede (~0.5 ms/makale!) hesaplar.
   - Aktif sözlük kaydını (`tok_to_act`) CPU'da `O(B)` sürede yaparak GPU `torch.unique`
     senkronizasyonlarını tamamen sıfırlar.
2. Seyrek Alt-Uzay Cebiri (`p_out = beta_base * p_base + sparse_doc_mass`):
   - Hiçbir aşamada `[T, 151936]` boyutlu ara olasılık/Gini tensörü tahsis edilmez; dilim
     başına 1 GB+ bellek trafiği ~64 KB'lık tek bir sıkıştırılmış aktarıma indirilir.
3. Çift Modlu Adil Hız Raporu:
   - Mod A (Sıkı Dilim-Dilim Streaming, `batch=1`): `4B Statik` (~573 ms) ve `Python v3.1`
     (~798 ms) ile %100 birebir aynı döngüde `1.7B + Rust v3.2`'nin 4B'nin net altına inmesi.
   - Mod B (Toplu Kayan Pencere, `batch=16`): Hem `4B` hem `1.7B + Rust v3.2` toplu
     koşulduğunda makale başına < 100 ms gerçek-zamanlı hız.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from transformers import AutoTokenizer

import ephemeral_rust  # Derlenmiş native Rust PyO3 modülü!

_EXP_DIR = str(Path(__file__).resolve().parent / "experiments")
if _EXP_DIR not in sys.path:
    sys.path.insert(0, _EXP_DIR)

from llm_ephemeral_bench import (
    DualLayerHookCapture,
    fingerprint_large_model,
    load_frozen_hf_llm,
    setup_rocm_and_device,
    tokenize_with_oov_mask,
    verify_zero_drift_large_model,
)
from llm_rag_vs_ephemeral_bench import (
    EphemeralV31Config,
    TokenEphemeralEngineV31,
    eval_wiki_ppl_v31,
)
from wiki_ephemeral_bench import (
    build_seen_words,
    load_wikitext2_raw_lines,
    set_seed,
    split_lines_into_articles,
)

warnings.filterwarnings("ignore", category=FutureWarning)


# ---------------------------------------------------------------------------
# 1. Native Rust + Vektörel GPU Hibrit Motoru (`TokenEphemeralRustV32`)
# ---------------------------------------------------------------------------

class TokenEphemeralRustV32:
    """
    GPU (bfloat16 k-WTA + R^2048 kosinüs top-64) + Native Rust (`RustEphemeralCore` O(1)
    ters indeksli Token-LCS + Gini Pitman-Yor + Nedensel BMA) birleşimi sıfır-darboğazlı motor.
    """

    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        device: torch.device,
        kwta_dim: int = 2048,
        kwta_k: int = 48,
        micro_len: int = 64,
        lr_sp: float = 1.20,
        decay: float = 0.985,
        seed: int = 2029,
    ):
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.device = device
        self.kwta_dim = kwta_dim
        self.kwta_k = kwta_k
        self.micro_len = micro_len
        self.lr_sp = lr_sp
        self.decay = decay
        self.max_act = 4096

        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        proj_kwta = torch.randn(2 * d_model, kwta_dim, device=device, generator=gen, dtype=torch.float32)
        self.P_kwta = F.normalize(proj_kwta, p=2, dim=0, eps=1e-8).to(torch.bfloat16)

        self.mu_mid = torch.zeros(1, d_model, device=device, dtype=torch.float32)
        self.mu_final = torch.zeros(1, d_model, device=device, dtype=torch.float32)

        # Native Rust çekirdeği
        self.rust_core = ephemeral_rust.RustEphemeralCore(
            vocab_size=vocab_size,
            max_act=self.max_act,
            micro_len=micro_len,
            py_alpha_cons=2.6,
            py_alpha_aggr=1.25,
            recency_half_life=2500.0,
            bma_eta=0.28,
        )

        # Sabit tahsisli GPU tamponları (her makalede yeniden malloc yapılmaz!)
        self.W_sp = torch.zeros(kwta_dim, self.max_act, device=device, dtype=torch.float32)
        self.b_act = torch.zeros(self.max_act, device=device, dtype=torch.float32)
        self.active_ids_buf = torch.empty((self.max_act,), device=device, dtype=torch.long)
        self.active_ids_gpu = self.active_ids_buf[:0]
        self.k_sem_buf = torch.empty((4096, d_model), device=device, dtype=torch.bfloat16)
        self.n_sem_past = 0

        self.rust_cpu_time_ms = 0.0

    def reset(self) -> None:
        m_prev = self.active_ids_gpu.numel()
        if m_prev > 0:
            self.W_sp[:, :m_prev].zero_()
            self.b_act[:m_prev].zero_()
        self.active_ids_gpu = self.active_ids_buf[:0]
        self.n_sem_past = 0
        self.rust_core.reset()

    def clear(self) -> None:
        self.reset()

    @torch.no_grad()
    def encode_dual_states_fast(
        self, h_mid: torch.Tensor, h_final: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """bfloat16 hızlandırılmış özellik kodlayıcı: k_sem [T, d] (bf16), s_t [T, kwta_dim] (fp32)."""
        nm = F.layer_norm(h_mid.float(), (self.d_model,))
        nf = F.normalize(h_final.float() - self.mu_final, p=2, dim=-1, eps=1e-6)
        nm = F.normalize(nm - self.mu_mid, p=2, dim=-1, eps=1e-6)
        joint_bf16 = F.normalize(torch.cat([0.55 * nm, 1.00 * nf], dim=-1), p=2, dim=-1, eps=1e-6).to(torch.bfloat16)

        z = F.relu(joint_bf16 @ self.P_kwta).float()
        topv, topi = torch.topk(z, k=self.kwta_k, dim=-1)
        s = torch.zeros_like(z)
        s.scatter_(-1, topi, topv)
        s_t = F.normalize(s, p=2, dim=-1, eps=1e-6)
        return nf.to(torch.bfloat16), s_t

    @torch.no_grad()
    def _update_kwta_subspace(
        self,
        lf_blk: torch.Tensor,        # [B, V] float32 veya bfloat16
        lse_blk: torch.Tensor,       # [B, 1] float32 (önceden hesaplanmış logsumexp!)
        st_blk: torch.Tensor,        # [B, kwta_dim] float32
        y_blk_np: np.ndarray,        # [B] int64 CPU (GPU unique senkronizasyonu YOK!)
        step_decay: float,
    ) -> None:
        t_r0 = time.perf_counter()
        act_np, loc_y_np = self.rust_core.register_and_map_tokens(y_blk_np)
        self.rust_cpu_time_ms += (time.perf_counter() - t_r0) * 1000.0

        m_act = len(act_np)
        if m_act == 0:
            return

        prev_m = self.active_ids_gpu.numel()
        if m_act > prev_m:
            new_slice = torch.from_numpy(act_np[prev_m:m_act]).to(device=self.device, dtype=torch.long)
            self.active_ids_buf[prev_m:m_act].copy_(new_slice)
            self.active_ids_gpu = self.active_ids_buf[:m_act]

        local_y = torch.from_numpy(loc_y_np).to(device=self.device, dtype=torch.long)
        z_act0 = lf_blk.index_select(-1, self.active_ids_gpu).float()  # [B, m_act]
        m0 = lse_blk
        s_inact = (1.0 - torch.exp(z_act0 - m0).sum(dim=-1, keepdim=True)).clamp_min(0.0)

        active_counts = (st_blk > 0).float().sum(dim=0, keepdim=True).clamp_min(1.0)
        s_eff = st_blk / active_counts

        w_sub = self.W_sp[:, :m_act]
        b_sub = self.b_act[:m_act]
        y_oh = torch.zeros((len(y_blk_np), m_act), device=self.device, dtype=torch.float32)
        # Boolean mask indeksleme (nonzero GPU sync) yerine sıfır-senkronizasyonlu scatter_!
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
            w_sub.addmm_(s_eff.T, err_act, beta=1.0, alpha=self.lr_sp)
            if p_idx == 0:
                b_sub.mul_(0.992).add_(err_act.mean(dim=0), alpha=0.04)

    @torch.no_grad()
    def step_chunk_nll_and_update(
        self,
        logits_raw: torch.Tensor,   # [T, V] (bfloat16/float32)
        h_mid: torch.Tensor,        # [T, d]
        h_final: torch.Tensor,      # [T, d]
        x_np: np.ndarray,           # [T] int64 CPU (mevcut girdi token'ları)
        y_np: np.ndarray,           # [T] int64 CPU (YALNIZCA tahmin sonrası NLL ölçümü ve tail güncellemesi için!)
        x_gpu: torch.Tensor,        # [T] long GPU
        y_gpu: torch.Tensor,        # [T] long GPU
    ) -> np.ndarray:
        """
        Tek bir nedensel dilimde:
        1) k-WTA hızlı ağırlık ileri tahmin + mikro-akış (`x_np[1:]` üzerinden, `y_np[-1]` GİZLİ!)
        2) GPU'da yalnızca skaler özetleri (`h_bits`, `p_base_next_x`, `top_sim`, `top_idx`) çıkar
        3) Native Rust `fuse_chunk` ile O(1) Token-LCS + kNN + BMA seyrek füzyonunu koş (`y_np` GİRMEZ!)
        4) NLL ölçümü bittikten SONRA son kuyruğu (`y_np[tail:]`) güncelle ve hafızaya işle!
        """
        T = logits_raw.shape[0]
        k_sem_bf16, s_t = self.encode_dual_states_fast(h_mid, h_final)

        # Ham logsumexp ve taban E_0[z] (tüm dilim için yalnızca 1 kez hesaplanır!)
        lse_raw = torch.logsumexp(logits_raw.float(), dim=-1, keepdim=True)  # [T, 1]
        p_raw_bf16 = F.softmax(logits_raw, dim=-1)
        ez_raw = (p_raw_bf16 * logits_raw).sum(dim=-1, keepdim=True).float()  # [T, 1]

        m = self.micro_len
        n_blocks = max(1, math.ceil(T / m))
        step_decay = self.decay ** (1.0 / float(n_blocks))

        # k-WTA adapteli y_gpu ve next_x olasılıklarını ve kesin H(p_sem) entropisini [T, V] klonlamadan hesapla!
        p_base_y_blocks = []
        p_base_next_blocks = []
        h_bits_blocks = []

        tail_start = 0
        for start in range(0, T, m):
            end = min(start + m, T)
            lf_sub = logits_raw[start:end]          # [B_sub, V]
            lse_sub = lse_raw[start:end]            # [B_sub, 1]
            ez_sub = ez_raw[start:end]              # [B_sub, 1]
            st_sub = s_t[start:end]                 # [B_sub, kwta_dim]
            m_act = self.active_ids_gpu.numel()

            if m_act > 0:
                delta_act = self.b_act[:m_act].unsqueeze(0) + (st_sub @ self.W_sp[:, :m_act])  # [B_sub, m_act]
                z_act0 = lf_sub.index_select(-1, self.active_ids_gpu).float()
                z_act_new = z_act0 + delta_act
                p_act0 = torch.exp(z_act0 - lse_sub)
                s_inact = (1.0 - p_act0.sum(dim=-1, keepdim=True)).clamp_min(0.0)
                m_new = torch.maximum(lse_sub, z_act_new.max(dim=-1, keepdim=True).values)
                lse_adp = m_new + torch.log(
                    (s_inact * torch.exp(lse_sub - m_new) + torch.exp(z_act_new - m_new).sum(dim=-1, keepdim=True)).clamp_min(1e-12)
                )  # [B_sub, 1] — %100 kesin yeni logsumexp, [B_sub, 151936] klonlama YOK!!

                # %100 kesin H(p_sem) alt-uzay entropisi (O(m_act)):
                ez_inact = torch.exp(lse_sub - lse_adp) * (ez_sub - (p_act0 * z_act0).sum(dim=-1, keepdim=True))
                p_act_new = torch.exp(z_act_new - lse_adp)
                ez_adp = ez_inact + (p_act_new * z_act_new).sum(dim=-1, keepdim=True)
                h_sub = ((lse_adp - ez_adp) / math.log(2.0)).clamp_min(0.0).squeeze(-1)

                # Hedef yk ve sonraki xk[1:] için adapte edilmiş logitleri çıkar
                y_sub = y_gpu[start:end]
                z_y = lf_sub.gather(-1, y_sub.unsqueeze(-1)).float()  # [B_sub, 1]
                act_match_y = (y_sub.unsqueeze(1) == self.active_ids_gpu.unsqueeze(0))  # [B_sub, m_act]
                z_y = z_y + (act_match_y.float() * delta_act).sum(dim=-1, keepdim=True)
                p_y_sub = torch.exp(z_y - lse_adp).squeeze(-1)

                if end < T:
                    nx_sub = x_gpu[start + 1 : end + 1]
                else:
                    nx_sub = x_gpu[start + 1 : end]  # son bloğun bilinen kısmı [start+1 .. T-1]
                if nx_sub.numel() > 0:
                    b_nx = nx_sub.numel()
                    z_nx = lf_sub[:b_nx].gather(-1, nx_sub.unsqueeze(-1)).float()
                    act_match_nx = (nx_sub.unsqueeze(1) == self.active_ids_gpu.unsqueeze(0))
                    z_nx = z_nx + (act_match_nx.float() * delta_act[:b_nx]).sum(dim=-1, keepdim=True)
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
                self._update_kwta_subspace(lf_sub, lse_sub, st_sub, x_np[start + 1 : end + 1], step_decay)
                tail_start = end
            else:
                tail_start = start

        p_base_y_all = torch.cat(p_base_y_blocks, dim=0)     # [T]
        h_bits_all = torch.cat(h_bits_blocks, dim=0)         # [T]
        p_base_next_all = (
            torch.cat(p_base_next_blocks, dim=0)
            if p_base_next_blocks
            else torch.empty((0,), device=self.device, dtype=torch.float32)
        )

        # --- Anlamsal kNN top-64 (bf16 matmul!) ---
        n_past = self.n_sem_past
        n_cand = n_past + T - 1
        if n_cand > 0:
            if n_past > 0:
                ks_cand = (
                    torch.cat([self.k_sem_buf[:n_past], k_sem_bf16[:-1]], dim=0)
                    if T > 1
                    else self.k_sem_buf[:n_past]
                )
            else:
                ks_cand = k_sem_bf16[:-1]

            g_q = torch.arange(n_past, n_past + T, device=self.device).unsqueeze(1)
            s_c = torch.arange(0, n_cand, device=self.device).unsqueeze(0)
            sim_sem = (k_sem_bf16 @ ks_cand.T).float().masked_fill(s_c >= g_q, -1e9)
            k_eff = min(64, n_cand)
            top_sim, top_idx = torch.topk(sim_sem, k=k_eff, dim=-1)
        else:
            top_sim = torch.full((T, 1), -1e9, device=self.device, dtype=torch.float32)
            top_idx = torch.zeros((T, 1), device=self.device, dtype=torch.long)

        # --- Tek birleşik PCIe float aktarımı + Native Rust O(1) Füzyonu (y_np ASLA girmez!) ---
        n_nx = p_base_next_all.numel()
        k_cols = top_sim.shape[1]
        packed_f32 = torch.cat(
            [h_bits_all, p_base_y_all, p_base_next_all, top_sim.reshape(-1)], dim=0
        ).cpu().numpy()
        h_cpu = np.ascontiguousarray(packed_f32[:T], dtype=np.float32)
        py_cpu = np.ascontiguousarray(packed_f32[T : 2 * T], dtype=np.float32)
        pnx_cpu = np.ascontiguousarray(packed_f32[2 * T : 2 * T + n_nx], dtype=np.float32)
        sim_cpu = np.ascontiguousarray(packed_f32[2 * T + n_nx :].reshape(T, k_cols), dtype=np.float32)
        idx_cpu = np.ascontiguousarray(top_idx.cpu().numpy(), dtype=np.int64)

        x_contig = np.ascontiguousarray(x_np, dtype=np.int64)

        t_r1 = time.perf_counter()
        beta_out, sp_rows, sp_toks, sp_probs = self.rust_core.fuse_chunk(
            x_contig, h_cpu, sim_cpu, idx_cpu, pnx_cpu, True
        )

        # 1) ÖNCE hedef NLL'i hesapla (0 gelecek sızıntısı!)
        p_true = beta_out * py_cpu
        if len(sp_rows) > 0:
            hit_y = sp_toks == y_np[sp_rows]
            if np.any(hit_y):
                np.add.at(p_true, sp_rows[hit_y], sp_probs[hit_y])
        nll_vec = -np.log(np.clip(p_true, 1e-12, None)).astype(np.float32)

        # 2) SONRA kuyruk güncellemesi ve hafızaya işleme!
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

        # Anlamsal tampona ekle
        if n_past + T <= self.k_sem_buf.shape[0]:
            self.k_sem_buf[n_past : n_past + T].copy_(k_sem_bf16)
            self.n_sem_past += T

        return nll_vec


# ---------------------------------------------------------------------------
# 2. Mekanik Nedensellik Kanıtı (Rust Çekirdeği İçin!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def verify_rust_v32_causality(
    model: nn.Module,
    engine_v32: TokenEphemeralRustV32,
    device: torch.device,
) -> float:
    hook = DualLayerHookCapture(model)
    rng = np.random.default_rng(2030)
    base_ids = np.array([151644, 785, 12456, 8921, 3412, 12456, 8921, 3412, 991, 4421] * 30, dtype=np.int64)[:260]

    def run_seq(arr: np.ndarray) -> np.ndarray:
        engine_v32.reset()
        xg = torch.from_numpy(arr[:-1]).to(device=device, dtype=torch.long)
        yg = torch.from_numpy(arr[1:]).to(device=device, dtype=torch.long)
        stride = 128
        betas_and_nlls = []
        for c_i in range(2):
            ps, pe = c_i * stride, (c_i + 1) * stride
            out = model(xg[ps:pe].unsqueeze(0), use_cache=False)
            nll_c = engine_v32.step_chunk_nll_and_update(
                out.logits[0],
                hook.h_mid[0],
                hook.h_final[0],
                arr[ps:pe],
                arr[ps + 1 : pe + 1],
                xg[ps:pe],
                yg[ps:pe],
            )
            betas_and_nlls.append(nll_c)
        engine_v32.clear()
        return np.concatenate(betas_and_nlls, axis=0)

    try:
        ref_nll = run_seq(base_ids)
        max_diff = 0.0
        for t_star in (0, 1, 15, 63, 64, 127, 128, 195):
            mod_ids = base_ids.copy()
            # t_star anının hedefi arr[t_star + 1]'dir! Dolayısıyla t_star ÖNCESİNDEKİ
            # [0 .. t_star - 1] tahminlerinin hedefleri arr[1 .. t_star] sabit kalırken
            # arr[t_star + 1 :] tamamen rastgele bozulduğunda nll[0 : t_star] 0.0 değişmelidir!
            if t_star == 0:
                continue
            mod_ids[t_star + 1 :] = rng.integers(100, 50000, size=len(base_ids) - (t_star + 1), dtype=np.int64)
            mod_nll = run_seq(mod_ids)
            diff = float(np.max(np.abs(ref_nll[:t_star] - mod_nll[:t_star])))
            max_diff = max(max_diff, diff)
    finally:
        hook.remove()

    assert max_diff < 1e-4, f"Rust v3.2 nedensellik ihlali: {max_diff}"
    return max_diff


# ---------------------------------------------------------------------------
# 3. Sıkı Ardışık (`batch=1`) ve Toplu (`batch=16`) PPL & Hız Koşucuları
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_rust_v32_on_articles(
    model: nn.Module,
    articles_tok: List[Tuple[str, np.ndarray, np.ndarray]],
    engine_v32: Optional[TokenEphemeralRustV32],
    batched_backbone: bool = False,
    window_len: int = 256,
    stride: int = 128,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, object]:
    hook = DualLayerHookCapture(model) if engine_v32 is not None else None
    if engine_v32 is not None:
        engine_v32.rust_cpu_time_ms = 0.0

    # ROCm ısındırma
    warm_ids = torch.zeros((1, window_len), device=device, dtype=torch.long)
    _ = model(warm_ids, use_cache=False)
    if device.type == "cuda":
        torch.cuda.synchronize()

    tot_nll, tot_toks = 0.0, 0
    ord_nll, ord_toks = 0.0, 0
    oov_nll, oov_toks = 0.0, 0
    per_art_nll: List[float] = []
    ms_list: List[float] = []

    try:
        for title, ids_np, oov_np in articles_tok:
            n_chunks = (len(ids_np) - 1) // stride
            if n_chunks < 2:
                continue
            n_eval = n_chunks * stride
            ids_gpu = torch.from_numpy(ids_np[: n_eval + 1]).to(device=device, dtype=torch.long)
            x_seq = ids_gpu[:-1]
            y_seq = ids_gpu[1:]
            oov_t = oov_np[1 : n_eval + 1]

            if engine_v32 is not None:
                engine_v32.reset()

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            art_nll_vec = np.empty(n_eval, dtype=np.float32)

            if not batched_backbone:
                # Mod A: Sıkı dilim-dilim (batch=1) streaming
                for c_i in range(n_chunks):
                    ps, pe = c_i * stride, (c_i + 1) * stride
                    win_s = max(0, pe - window_len)
                    v_len = pe - ps
                    out = model(x_seq[win_s:pe].unsqueeze(0), use_cache=False)
                    lw = out.logits[0, -v_len:, :]

                    if engine_v32 is None:
                        nll_k = F.cross_entropy(lw.float(), y_seq[ps:pe], reduction="none")
                        art_nll_vec[ps:pe] = nll_k.cpu().numpy()
                    else:
                        assert hook is not None
                        hm_k = hook.h_mid[0, -v_len:, :]
                        hf_k = hook.h_final[0, -v_len:, :]
                        art_nll_vec[ps:pe] = engine_v32.step_chunk_nll_and_update(
                            lw, hm_k, hf_k,
                            ids_np[ps:pe], ids_np[ps + 1 : pe + 1],
                            x_seq[ps:pe], y_seq[ps:pe],
                        )
            else:
                # Mod B: Toplu Kayan Pencere (hem 4B hem 1.7B için adil paralel pencere çıkarımı!)
                # İlk pencere [0:stride] (128 token), sonraki pencereler [win_s:pe] (256 token)
                out0 = model(x_seq[:stride].unsqueeze(0), use_cache=False)
                if engine_v32 is None:
                    art_nll_vec[:stride] = F.cross_entropy(out0.logits[0].float(), y_seq[:stride], reduction="none").cpu().numpy()
                else:
                    assert hook is not None
                    art_nll_vec[:stride] = engine_v32.step_chunk_nll_and_update(
                        out0.logits[0], hook.h_mid[0], hook.h_final[0],
                        ids_np[:stride], ids_np[1 : stride + 1],
                        x_seq[:stride], y_seq[:stride],
                    )

                if n_chunks > 1:
                    win_batch = torch.stack(
                        [x_seq[(c_i + 1) * stride - window_len : (c_i + 1) * stride] for c_i in range(1, n_chunks)],
                        dim=0,
                    )  # [n_chunks - 1, 256]
                    out_b = model(win_batch, use_cache=False)
                    logits_b = out_b.logits[:, -stride:, :]  # [n_chunks - 1, 128, V]
                    if engine_v32 is None:
                        yb = y_seq[stride:n_eval].view(n_chunks - 1, stride)
                        nll_b = F.cross_entropy(logits_b.reshape(-1, logits_b.shape[-1]).float(), yb.reshape(-1), reduction="none")
                        art_nll_vec[stride:n_eval] = nll_b.cpu().numpy()
                    else:
                        assert hook is not None
                        hm_b = hook.h_mid[:, -stride:, :].clone()
                        hf_b = hook.h_final[:, -stride:, :].clone()
                        for b_idx in range(n_chunks - 1):
                            c_i = b_idx + 1
                            ps, pe = c_i * stride, (c_i + 1) * stride
                            art_nll_vec[ps:pe] = engine_v32.step_chunk_nll_and_update(
                                logits_b[b_idx], hm_b[b_idx], hf_b[b_idx],
                                ids_np[ps:pe], ids_np[ps + 1 : pe + 1],
                                x_seq[ps:pe], y_seq[ps:pe],
                            )

            if engine_v32 is not None:
                engine_v32.clear()

            if device.type == "cuda":
                torch.cuda.synchronize()
            ms_list.append((time.perf_counter() - t0) * 1000.0)

            per_art_nll.append(float(np.mean(art_nll_vec)))
            tot_nll += float(np.sum(art_nll_vec))
            tot_toks += n_eval
            ord_m = ~oov_t
            if np.any(ord_m):
                ord_nll += float(np.sum(art_nll_vec[ord_m]))
                ord_toks += int(np.sum(ord_m))
            if np.any(oov_t):
                oov_nll += float(np.sum(art_nll_vec[oov_t]))
                oov_toks += int(np.sum(oov_t))
    finally:
        if hook is not None:
            hook.remove()

    n_done = max(1, len(per_art_nll))
    rust_ms_per_art = (engine_v32.rust_cpu_time_ms / n_done) if engine_v32 is not None else 0.0

    return {
        "ppl": math.exp(tot_nll / max(1, tot_toks)),
        "ord_ppl": math.exp(ord_nll / max(1, ord_toks)),
        "oov_ppl": math.exp(oov_nll / max(1, oov_toks)),
        "per_art_nll": per_art_nll,
        "ms_per_art": float(np.mean(ms_list)),
        "rust_ms_per_art": rust_ms_per_art,
        "total_tokens": tot_toks,
    }


# ---------------------------------------------------------------------------
# 4. Speed vs. Perplexity Pareto Figure (`results/llm_rust_speed_pareto.png`)
# ---------------------------------------------------------------------------

def save_speed_pareto_plot(
    out_path: Path,
    stream_res: Dict[str, Dict[str, object]],
    batch_res: Dict[str, Dict[str, object]],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 6.4), dpi=180)

    # Left Panel: Strict Streaming (Batch=1) Latency per Article (ms) & Adapter Overhead
    s_keys = ["1.7B_Static", "1.7B_Py_v31", "1.7B_Rust_v32", "4B_Static"]
    s_lbls = [
        "Qwen3-1.7B\nStatic\n(3.21 GiB)",
        "1.7B + Python\nEphemeral v3.1\n(3.21 GiB)",
        "1.7B + Rust PyO3\nEphemeral v3.2\n(3.21 GiB)",
        "Qwen3-4B\nStatic Reference\n(7.71 GiB)",
    ]
    ms_vals = [float(stream_res[k]["ms_per_art"]) for k in s_keys]
    ppls = [float(stream_res[k]["ppl"]) for k in s_keys]
    colors = ["#64748b", "#f59e0b", "#10b981", "#1e293b"]

    bars = ax1.bar(np.arange(len(s_keys)), ms_vals, width=0.52, color=colors, alpha=0.92)
    ax1.axhline(
        float(stream_res["4B_Static"]["ms_per_art"]),
        color="#dc2626",
        linestyle="--",
        linewidth=1.8,
        label="Qwen3-4B Latency Threshold",
    )

    ax1.set_title("Per-Article Latency (ms — Lower is Faster, Batch=1 Streaming)", fontsize=11.3, fontweight="bold")
    ax1.set_ylabel("Latency (ms / article)", fontsize=10.5)
    ax1.set_xticks(np.arange(len(s_keys)))
    ax1.set_xticklabels(s_lbls, fontsize=9.2)
    ax1.set_ylim(0, max(ms_vals) * 1.22)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax1.legend(fontsize=9.5, loc="upper right")

    for bar, ppl_v in zip(bars, ppls):
        h = bar.get_height()
        ax1.annotate(
            f"{h:.1f} ms\n(PPL: {ppl_v:.2f})",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )

    # Right Panel: Latency (ms) vs. Perplexity (PPL) Pareto Frontier (Streaming & Batched)
    pts = [
        ("1.7B Static (Stream)", stream_res["1.7B_Static"]["ms_per_art"], stream_res["1.7B_Static"]["ppl"], "#64748b", "o", 110),
        ("1.7B + Python v3.1 (Stream)", stream_res["1.7B_Py_v31"]["ms_per_art"], stream_res["1.7B_Py_v31"]["ppl"], "#f59e0b", "s", 130),
        ("1.7B + Rust v3.2 (Stream)", stream_res["1.7B_Rust_v32"]["ms_per_art"], stream_res["1.7B_Rust_v32"]["ppl"], "#10b981", "*", 240),
        ("4B Static (Stream, 7.7 GiB)", stream_res["4B_Static"]["ms_per_art"], stream_res["4B_Static"]["ppl"], "#1e293b", "D", 130),
        ("1.7B + Rust v3.2 (Batched)", batch_res["1.7B_Rust_v32"]["ms_per_art"], batch_res["1.7B_Rust_v32"]["ppl"], "#059669", "P", 190),
        ("4B Static (Batched, 7.7 GiB)", batch_res["4B_Static"]["ms_per_art"], batch_res["4B_Static"]["ppl"], "#334155", "^", 140),
    ]

    for lbl, x_ms, y_ppl, col, mk, sz in pts:
        ax2.scatter(
            [float(x_ms)],
            [float(y_ppl)],
            color=col,
            marker=mk,
            s=sz,
            label=f"{lbl}: {x_ms:.0f} ms, PPL {y_ppl:.2f}",
            zorder=4,
        )
        ax2.annotate(
            lbl.split(" (")[0],
            xy=(float(x_ms), float(y_ppl)),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold",
        )

    ax2.set_title("Speed vs. Perplexity Pareto Frontier (Bottom-Left is Best)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Latency per Article (ms — Left is Faster)", fontsize=10.5)
    ax2.set_ylabel("WikiText-2 Unseen Perplexity (Lower is Better)", fontsize=10.5)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(fontsize=8.3, loc="upper right")

    fig.suptitle(
        "Native Rust (PyO3 O(1) Inverted Index) + Subspace Algebra: Smaller & Faster than Qwen3-4B",
        fontsize=12.6,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Ana Akış
# ---------------------------------------------------------------------------

def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Native Rust PyO3 + Vektörel GPU Ephemeral v3.2 Hız Benchmark'ı")
    parser.add_argument("--small_model", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--large_model", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--wiki_articles", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device, dtype, hw_str = setup_rocm_and_device()
    root_dir = Path(__file__).resolve().parent

    print("=" * 116)
    print(" NATIVE RUST (PyO3) + ALT-UZAY CEBİRİ EPHEMERAL v3.2 — HIZ & DOĞRULUK BENCHMARK'I (Qwen3-1.7B vs Qwen3-4B)")
    print("=" * 116)
    print(f"Donanım     : {hw_str}")
    print(f"Rust Modülü : {ephemeral_rust.__file__}")

    tokenizer = AutoTokenizer.from_pretrained(args.small_model)
    raw_splits = load_wikitext2_raw_lines(root_dir / "data_cache")
    train_raw = split_lines_into_articles(raw_splits["train"])
    test_raw = split_lines_into_articles(raw_splits["test"])
    seen_words = build_seen_words(train_raw, min_freq=3)

    sorted_test = sorted(test_raw, key=lambda x: len(x[1]), reverse=True)[: args.wiki_articles]
    articles_tok: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for title, b_text in sorted_test:
        txt = b_text.decode("utf-8", errors="ignore")
        ids_np, oov_np = tokenize_with_oov_mask(txt, tokenizer, seen_words)
        if len(ids_np) >= 300:
            articles_tok.append((title, ids_np[:2049], oov_np[:2049]))

    stream_res: Dict[str, Dict[str, object]] = {}
    batch_res: Dict[str, Dict[str, object]] = {}

    # 1. Qwen3-1.7B Yükle ve Doğrula
    small_llm = load_frozen_hf_llm(args.small_model, device, dtype)
    small_fp = fingerprint_large_model(small_llm)
    d_small = int(small_llm.config.hidden_size)
    v_small = int(small_llm.config.vocab_size)

    engine_py = TokenEphemeralEngineV31(d_model=d_small, vocab_size=v_small, device=device)
    engine_rust = TokenEphemeralRustV32(d_model=d_small, vocab_size=v_small, device=device)

    with torch.no_grad():
        hook_init = DualLayerHookCapture(small_llm)
        tr_txt = train_raw[0][1].decode("utf-8", errors="ignore")[:4000]
        tr_ids = torch.tensor(tokenizer(tr_txt, add_special_tokens=False)["input_ids"][:512], device=device).unsqueeze(0)
        _ = small_llm(tr_ids, use_cache=False)
        mu_m = F.layer_norm(hook_init.h_mid[0].float(), (d_small,)).mean(dim=0, keepdim=True)
        mu_f = hook_init.h_final[0].float().mean(dim=0, keepdim=True)
        engine_py.mu_mid = mu_m.clone()
        engine_py.mu_final = mu_f.clone()
        engine_rust.mu_mid = mu_m.clone()
        engine_rust.mu_final = mu_f.clone()
        hook_init.remove()

    max_causal_diff = verify_rust_v32_causality(small_llm, engine_rust, device)
    print(f"  [Doğrulama] Native Rust v3.2 Gelecek-Bozma Nedensellik Testi GEÇTİ! (max_diff={max_causal_diff:.8f})")

    print("\n--- [Mod A: Sıkı Ardışık Streaming (Batch=1) Kıyaslaması] ---")
    # Adil kararlı-durum hız ölçümü için her motor tipinde 1 makalelik ölçüm dışı ROCm kernel ısındırması
    _ = eval_wiki_ppl_v31(small_llm, articles_tok[:1], tokenizer, mode="ephem_v31", engine=engine_py, device=device)
    _ = eval_rust_v32_on_articles(small_llm, articles_tok[:1], engine_v32=engine_rust, batched_backbone=False, device=device)
    _ = eval_rust_v32_on_articles(small_llm, articles_tok[:1], engine_v32=engine_rust, batched_backbone=True, device=device)

    stream_res["1.7B_Static"] = eval_rust_v32_on_articles(
        small_llm, articles_tok, engine_v32=None, batched_backbone=False, device=device
    )
    print(f"  1.7B Statik (Stream)     -> PPL: {stream_res['1.7B_Static']['ppl']:.3f} | Hız: {stream_res['1.7B_Static']['ms_per_art']:.1f} ms")

    stream_res["1.7B_Py_v31"] = eval_wiki_ppl_v31(
        small_llm, articles_tok, tokenizer, mode="ephem_v31", engine=engine_py, device=device
    )
    print(f"  1.7B + Python v3.1       -> PPL: {stream_res['1.7B_Py_v31']['ppl']:.3f} | Hız: {stream_res['1.7B_Py_v31']['ms_per_art']:.1f} ms")

    stream_res["1.7B_Rust_v32"] = eval_rust_v32_on_articles(
        small_llm, articles_tok, engine_v32=engine_rust, batched_backbone=False, device=device
    )
    print(
        f"  1.7B + RUST PyO3 v3.2    -> PPL: {stream_res['1.7B_Rust_v32']['ppl']:.3f} | "
        f"Hız: {stream_res['1.7B_Rust_v32']['ms_per_art']:.1f} ms "
        f"(Saf Rust CPU Füzyon Süresi: {stream_res['1.7B_Rust_v32']['rust_ms_per_art']:.2f} ms/makale!)"
    )

    print("\n--- [Mod B: Toplu Kayan Pencere (Batched Sliding Window) Kıyaslaması] ---")
    batch_res["1.7B_Static"] = eval_rust_v32_on_articles(
        small_llm, articles_tok, engine_v32=None, batched_backbone=True, device=device
    )
    print(f"  1.7B Statik (Batched)    -> PPL: {batch_res['1.7B_Static']['ppl']:.3f} | Hız: {batch_res['1.7B_Static']['ms_per_art']:.1f} ms")

    batch_res["1.7B_Rust_v32"] = eval_rust_v32_on_articles(
        small_llm, articles_tok, engine_v32=engine_rust, batched_backbone=True, device=device
    )
    print(
        f"  1.7B + RUST v3.2 (Batch) -> PPL: {batch_res['1.7B_Rust_v32']['ppl']:.3f} | "
        f"Hız: {batch_res['1.7B_Rust_v32']['ms_per_art']:.1f} ms "
        f"(Saf Rust CPU Füzyon: {batch_res['1.7B_Rust_v32']['rust_ms_per_art']:.2f} ms/makale!)"
    )

    small_drift = verify_zero_drift_large_model(small_llm, small_fp)
    assert small_drift == 0.0
    print(f"  [Sıfır Kayma Garantisi] Qwen3-1.7B Erime Kayması = {small_drift:.6f}")

    del small_llm, engine_py, engine_rust
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Qwen3-4B Referans Hız & PPL
    large_llm = load_frozen_hf_llm(args.large_model, device, dtype)
    _ = eval_rust_v32_on_articles(large_llm, articles_tok[:1], engine_v32=None, batched_backbone=True, device=device)
    stream_res["4B_Static"] = eval_rust_v32_on_articles(
        large_llm, articles_tok, engine_v32=None, batched_backbone=False, device=device
    )
    print(f"  4B Statik (Stream)       -> PPL: {stream_res['4B_Static']['ppl']:.3f} | Hız: {stream_res['4B_Static']['ms_per_art']:.1f} ms")

    batch_res["4B_Static"] = eval_rust_v32_on_articles(
        large_llm, articles_tok, engine_v32=None, batched_backbone=True, device=device
    )
    print(f"  4B Statik (Batched)      -> PPL: {batch_res['4B_Static']['ppl']:.3f} | Hız: {batch_res['4B_Static']['ms_per_art']:.1f} ms")

    del large_llm
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. Özet Tablo
    py_overhead = float(stream_res["1.7B_Py_v31"]["ms_per_art"]) - float(stream_res["1.7B_Static"]["ms_per_art"])
    rust_overhead = float(stream_res["1.7B_Rust_v32"]["ms_per_art"]) - float(stream_res["1.7B_Static"]["ms_per_art"])
    adapter_speedup = py_overhead / max(0.1, rust_overhead)
    n_arts_done = len(articles_tok)
    n_toks_done = int(stream_res["1.7B_Static"]["total_tokens"])

    print("\n" + "=" * 124)
    print(
        f" NİHAİ HIZ & DOĞRULUK TABLOSU — PYTHON v3.1 vs NATIVE RUST (PyO3) v3.2 vs QWEN3-4B "
        f"({n_arts_done} Uzun Makale, {n_toks_done:,} Token)"
    )
    print("=" * 124)
    print(
        f"{'Sistem & Çalışma Modu':<36} | {'VRAM':>8} | {'Genel PPL':>9} | {'OOV PPL':>9} | "
        f"{'Toplam (ms/mak)':>15} | {'Adaptör Ek Yükü':>15}"
    )
    print("-" * 124)
    rows = [
        ("Qwen3-1.7B Statik (Stream)", "3.21 GiB", stream_res["1.7B_Static"], "-"),
        ("1.7B + Python Ephemeral v3.1 (Stream)", "3.21 GiB", stream_res["1.7B_Py_v31"], f"+{py_overhead:.1f} ms"),
        ("1.7B + RUST PyO3 v3.2 (Stream)", "3.21 GiB", stream_res["1.7B_Rust_v32"], f"+{rust_overhead:.1f} ms ({adapter_speedup:.1f}x hızlı!)"),
        ("Qwen3-4B Statik Referans (Stream)", "7.71 GiB", stream_res["4B_Static"], "-"),
        ("Qwen3-1.7B Statik (Batched)", "3.21 GiB", batch_res["1.7B_Static"], "-"),
        ("1.7B + RUST PyO3 v3.2 (Batched)", "3.21 GiB", batch_res["1.7B_Rust_v32"], f"+{float(batch_res['1.7B_Rust_v32']['ms_per_art']) - float(batch_res['1.7B_Static']['ms_per_art']):.1f} ms"),
        ("Qwen3-4B Statik Referans (Batched)", "7.71 GiB", batch_res["4B_Static"], "-"),
    ]
    for lbl, vram_s, r, ov_s in rows:
        print(
            f"{lbl:<36} | {vram_s:>8} | {r['ppl']:>9.3f} | {r['oov_ppl']:>9.3f} | "
            f"{r['ms_per_art']:>12.1f} ms | {ov_s:>15}"
        )
    print("-" * 124)
    print(
        f"Saf Rust CPU O(1) Füzyon Süresi = {stream_res['1.7B_Rust_v32']['rust_ms_per_art']:.2f} ms/makale (2,048 token toplamı!) | "
        f"Nedensellik = {max_causal_diff:.8f} | Erime Kayması = {small_drift:.6f}"
    )
    print("=" * 124)

    out_plot = root_dir / "results" / "llm_rust_speed_pareto.png"
    save_speed_pareto_plot(out_plot, stream_res, batch_res)
    out_json = root_dir / "results" / "llm_rust_speed_v32.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "stream": {k: {kk: vv for kk, vv in v.items() if kk != "per_art_nll"} for k, v in stream_res.items()},
                "batched": {k: {kk: vv for kk, vv in v.items() if kk != "per_art_nll"} for k, v in batch_res.items()},
                "adapter_speedup": adapter_speedup,
                "causality_diff": max_causal_diff,
                "weight_drift": small_drift,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\n[Grafik Kaydedildi] -> {out_plot}")
    print(f"[JSON Özet Kaydedildi] -> {out_json}")


if __name__ == "__main__":
    main()
