#!/usr/bin/env python3
"""
wiki_ephemeral_bench.py
=======================
Leak-free local PyTorch GPU benchmark on real Wikipedia articles (WikiText-2 Raw),
comparing "Small Frozen Core" ephemeral test-time adaptation architectures
(Backprop Ephemeral LoRA, 0-Backprop Sparse k-WTA Delta Circuit, and Frozen-Key
External kNN Memory) against a 5.7x larger static Transformer.
"""

from __future__ import annotations

import argparse
import collections
import copy
import math
import os
import re
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.nn.attention import SDPBackend, sdpa_kernel

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IS_ROCM = getattr(torch.version, "hip", None) is not None


# ---------------------------------------------------------------------------
# 1. Hardware & Reproducibility Utilities
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def detect_device_and_amp() -> Tuple[torch.device, torch.dtype, bool, str]:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        dev_name = torch.cuda.get_device_name(0)
        hip_ver = getattr(torch.version, "hip", None)
        if hip_ver is not None:
            # Enable MATH SDPA backend for head_dim=32 SDPA stability on ROCm/HIP gfx1201
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
        backend_tag = f"ROCm/HIP {hip_ver}" if hip_ver else f"CUDA {torch.version.cuda}"
        if torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16
        else:
            amp_dtype = torch.float16
        return device, amp_dtype, True, f"{dev_name} ({backend_tag}, autocast={amp_dtype})"
    return torch.device("cpu"), torch.float32, False, "CPU (float32)"


# ---------------------------------------------------------------------------
# 2. Dataset Download, Leak-Free Article Splitting & OOV Byte Mask
# ---------------------------------------------------------------------------

PARQUET_FALLBACK_URLS = {
    "train": "https://huggingface.co/datasets/Salesforce/wikitext/resolve/refs%2Fconvert%2Fparquet/wikitext-2-raw-v1/train/0000.parquet",
    "validation": "https://huggingface.co/datasets/Salesforce/wikitext/resolve/refs%2Fconvert%2Fparquet/wikitext-2-raw-v1/validation/0000.parquet",
    "test": "https://huggingface.co/datasets/Salesforce/wikitext/resolve/refs%2Fconvert%2Fparquet/wikitext-2-raw-v1/test/0000.parquet",
}

# Top-level Wikipedia article header: ` = Title = ` (excluding subheaders ` = = Sub = = `)
TOP_HEADER_RE = re.compile(r"^\s*=\s+([^=].*?)\s+=\s*$")
WORD_BYTES_RE = re.compile(rb"[A-Za-z0-9]+")


@dataclass
class WikiArticle:
    title: str
    raw_bytes: np.ndarray       # uint8 [L]
    oov_byte_mask: np.ndarray   # bool  [L], True if byte belongs to a rare/unseen word in training


def load_wikitext2_raw_lines(cache_dir: Path) -> Dict[str, List[str]]:
    """Primary: HuggingFace `datasets`. Fallback: direct Parquet URLs."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    try:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
        return {
            split: list(ds[split]["text"])
            for split in ("train", "validation", "test")
        }
    except Exception as e:
        print(f"[Info] `datasets` load failed ({e}); falling back to direct Parquet URLs...")
        import pyarrow.parquet as pq
        parquet_dir = cache_dir / "parquet_fallback"
        parquet_dir.mkdir(parents=True, exist_ok=True)
        splits: Dict[str, List[str]] = {}
        for split, url in PARQUET_FALLBACK_URLS.items():
            local_file = parquet_dir / f"{split}.parquet"
            if not local_file.exists():
                print(f"  Downloading: {url} -> {local_file}")
                urllib.request.urlretrieve(url, str(local_file))
            table = pq.read_table(local_file, columns=["text"])
            splits[split] = table.column("text").to_pylist()
        return splits


def split_lines_into_articles(lines: List[str]) -> List[Tuple[str, bytes]]:
    """Splits lines into independent articles at top-level `= Title =` boundaries."""
    articles: List[Tuple[str, bytes]] = []
    cur_title: Optional[str] = None
    cur_lines: List[str] = []

    for line in lines:
        m = TOP_HEADER_RE.match(line)
        if m is not None:
            if cur_lines and cur_title is not None:
                text = "".join(cur_lines)
                articles.append((cur_title, text.encode("utf-8")))
            cur_title = m.group(1).strip()
            cur_lines = [line]
        else:
            if cur_title is not None:
                cur_lines.append(line)

    if cur_lines and cur_title is not None:
        text = "".join(cur_lines)
        articles.append((cur_title, text.encode("utf-8")))

    return articles


def build_seen_words(train_raw_articles: List[Tuple[str, bytes]], min_freq: int = 3) -> set:
    """Builds the `seen_words` set from words appearing at least `min_freq` times in train articles."""
    counts: collections.Counter = collections.Counter()
    for _, b in train_raw_articles:
        for m in WORD_BYTES_RE.finditer(b):
            counts[m.group(0).lower()] += 1
    return {w for w, c in counts.items() if c >= min_freq}


def annotate_articles(
    raw_articles: List[Tuple[str, bytes]],
    seen_words: set,
) -> List[WikiArticle]:
    """Produces a uint8 byte array and word-level `oov_byte_mask` for each article."""
    out: List[WikiArticle] = []
    for title, b in raw_articles:
        arr = np.frombuffer(b, dtype=np.uint8).copy()
        oov_mask = np.zeros(len(arr), dtype=np.bool_)
        for m in WORD_BYTES_RE.finditer(b):
            w_low = m.group(0).lower()
            if w_low not in seen_words:
                oov_mask[m.start() : m.end()] = True
        out.append(WikiArticle(title=title, raw_bytes=arr, oov_byte_mask=oov_mask))
    return out


class ArticleBatchSampler:
    """
    Samples random byte windows of length `chunk_len + 1` strictly within `train`
    articles (never crossing article boundaries).
    """

    def __init__(self, articles: List[WikiArticle], chunk_len: int, device: torch.device):
        valid_arrays: List[np.ndarray] = []
        valid_starts: List[np.ndarray] = []
        offset = 0
        win = chunk_len + 1
        for art in articles:
            n = len(art.raw_bytes)
            if n >= win:
                valid_arrays.append(art.raw_bytes)
                # Valid start indices within this article: [offset, offset + n - win]
                starts = np.arange(offset, offset + n - win + 1, dtype=np.int64)
                valid_starts.append(starts)
                offset += n
        flat_bytes = np.concatenate(valid_arrays, axis=0)
        all_starts = np.concatenate(valid_starts, axis=0)

        self.data_gpu = torch.from_numpy(flat_bytes).to(device=device, dtype=torch.uint8)
        self.starts_gpu = torch.from_numpy(all_starts).to(device=device, dtype=torch.long)
        self.offsets_gpu = torch.arange(win, device=device, dtype=torch.long).unsqueeze(0)
        self.chunk_len = chunk_len
        self.num_windows = len(all_starts)
        self.total_bytes = len(flat_bytes)

    def sample_batch(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.num_windows, (batch_size,), device=self.starts_gpu.device)
        base = self.starts_gpu[idx].unsqueeze(1)  # [B, 1]
        seq = self.data_gpu[base + self.offsets_gpu].long()  # [B, chunk_len + 1]
        return seq[:, :-1].contiguous(), seq[:, 1:].contiguous()


# ---------------------------------------------------------------------------
# 3. Models: EphemeralLinear & ByteWikiLM (GPT-2 Initialization)
# ---------------------------------------------------------------------------

class EphemeralLinear(nn.Module):
    """
    Linear layer supporting an optional ephemeral low-rank (A, B) adapter.
    The frozen base weight (self.weight) is never modified.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        # Ephemeral LoRA tensors are stored as plain Python attributes so they do not
        # pollute state_dict / named_parameters (strictly isolated from the frozen core).
        self.lora_A: Optional[torch.Tensor] = None
        self.lora_B: Optional[torch.Tensor] = None
        self.lora_scale: float = 1.0

    def init_lora(self, rank: int, alpha: Optional[float] = None, seed_offset: int = 0) -> List[torch.Tensor]:
        device = self.weight.device
        gen = torch.Generator(device=device)
        gen.manual_seed(1337 + seed_offset)
        std_a = 1.0 / math.sqrt(self.in_features)
        # FP32 master weights for stable AdamW updates (compact 16-bit footprint when serialized):
        # Parameter count: [in, r] + [r, out] (4 layers * d=128, r=8 -> 65,536 params = 128 KB in fp16/bf16)
        self.lora_A = (torch.randn(self.in_features, rank, device=device, generator=gen, dtype=torch.float32) * std_a).requires_grad_(True)
        self.lora_B = torch.zeros(rank, self.out_features, device=device, dtype=torch.float32, requires_grad=True)
        self.lora_scale = (alpha if alpha is not None else float(2 * rank)) / float(rank)
        return [self.lora_A, self.lora_B]

    def clear_lora(self) -> None:
        self.lora_A = None
        self.lora_B = None

    def forward(self, x: torch.Tensor, use_lora: bool = True) -> torch.Tensor:
        out = F.linear(x, self.weight, self.bias)
        if use_lora and self.lora_A is not None and self.lora_B is not None:
            A = self.lora_A.to(dtype=x.dtype)
            B = self.lora_B.to(dtype=x.dtype)
            out = out + ((x @ A) @ B) * self.lora_scale
        return out


class CausalTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_head == 0
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.dropout_p = dropout

        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = EphemeralLinear(d_model, 3 * d_model, bias=False)
        self.proj = EphemeralLinear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout)

        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = EphemeralLinear(d_model, 4 * d_model, bias=False)
        self.fc2 = EphemeralLinear(4 * d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, use_lora: bool = True) -> torch.Tensor:
        B, T, C = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h, use_lora=use_lora)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if IS_ROCM and q.is_cuda:
            with sdpa_kernel(SDPBackend.MATH):
                attn_out = F.scaled_dot_product_attention(
                    q, k, v,
                    attn_mask=None,
                    dropout_p=self.dropout_p if self.training else 0.0,
                    is_causal=True,
                )
        else:
            attn_out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=True,
            )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.resid_drop(self.proj(attn_out, use_lora=use_lora))

        h2 = self.ln2(x)
        mlp_out = self.fc2(F.gelu(self.fc1(h2, use_lora=use_lora)), use_lora=use_lora)
        x = x + self.resid_drop(mlp_out)
        return x


class ByteWikiLM(nn.Module):
    """
    GPT-2 initialized, weight-tied, causal SDPA byte-level language model.
    """

    def __init__(
        self,
        d_model: int,
        n_layer: int,
        n_head: int,
        max_seq_len: int = 256,
        vocab_size: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_layer = n_layer
        self.n_head = n_head
        self.max_seq_len = max_seq_len
        self.vocab_size = vocab_size

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.emb_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            CausalTransformerBlock(d_model=d_model, n_head=n_head, dropout=dropout)
            for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying
        self.head.weight = self.tok_emb.weight

        self._init_gpt2_weights()

    def _init_gpt2_weights(self) -> None:
        resid_std = 0.02 / math.sqrt(2.0 * self.n_layer)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
        for block in self.blocks:
            nn.init.normal_(block.qkv.weight, mean=0.0, std=0.02)
            nn.init.normal_(block.fc1.weight, mean=0.0, std=0.02)
            nn.init.normal_(block.proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.fc2.weight, mean=0.0, std=resid_std)
            nn.init.ones_(block.ln1.weight)
            nn.init.zeros_(block.ln1.bias)
            nn.init.ones_(block.ln2.weight)
            nn.init.zeros_(block.ln2.bias)
        nn.init.ones_(self.ln_f.weight)
        nn.init.zeros_(self.ln_f.bias)

    def ephemeral_modules(self) -> List[EphemeralLinear]:
        mods: List[EphemeralLinear] = []
        for block in self.blocks:
            mods.extend([block.qkv, block.proj, block.fc1, block.fc2])
        return mods

    def init_ephemeral_lora(self, rank: int) -> List[torch.Tensor]:
        params: List[torch.Tensor] = []
        for idx, mod in enumerate(self.ephemeral_modules()):
            params.extend(mod.init_lora(rank=rank, seed_offset=idx * 17))
        return params

    def clear_ephemeral_lora(self) -> None:
        for mod in self.ephemeral_modules():
            mod.clear_lora()

    def forward(
        self,
        idx: torch.Tensor,
        use_lora: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T = idx.shape
        assert T <= self.max_seq_len, f"T={T} > max_seq_len={self.max_seq_len}"
        pos = torch.arange(0, T, device=idx.device, dtype=torch.long).unsqueeze(0)
        x = self.emb_drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x, use_lora=use_lora)
        h_last = self.ln_f(x)
        logits = self.head(h_last)
        return logits, h_last


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def snapshot_model_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def compute_max_weight_drift(model: nn.Module, snapshot: Dict[str, torch.Tensor]) -> float:
    max_drift = 0.0
    for k, v in model.state_dict().items():
        diff = (v.detach() - snapshot[k]).abs().max().item()
        if diff > max_drift:
            max_drift = diff
    return max_drift


def freeze_model(model: nn.Module) -> None:
    model.clear_ephemeral_lora()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)


# ---------------------------------------------------------------------------
# 4. Base Model Pretraining (Train Split Only)
# ---------------------------------------------------------------------------

@torch.no_grad()
def estimate_bpc_on_sampler(
    model: ByteWikiLM,
    sampler: ArticleBatchSampler,
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    n_batches: int = 8,
) -> float:
    was_training = model.training
    model.eval()
    total_nats = 0.0
    total_toks = 0
    for _ in range(n_batches):
        x, y = sampler.sample_batch(batch_size)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits, _ = model(x, use_lora=False)
            loss = F.cross_entropy(logits.view(-1, 256).float(), y.view(-1), reduction="sum")
        total_nats += loss.item()
        total_toks += y.numel()
    if was_training:
        model.train()
    return (total_nats / max(1, total_toks)) / math.log(2.0)


def train_base_model(
    name: str,
    model: ByteWikiLM,
    train_sampler: ArticleBatchSampler,
    val_sampler: ArticleBatchSampler,
    steps: int,
    batch_size: int,
    peak_lr: float,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    ckpt_path: Path,
) -> None:
    init_bpc = estimate_bpc_on_sampler(model, val_sampler, batch_size, device, amp_dtype, use_amp, n_batches=6)
    print(f"\n[{name}] Parameters: {count_parameters(model):,} | Initial Val BPC: {init_bpc:.4f} (Expected ~8.00 BPC)")

    decay_params = [p for n, p in model.named_parameters() if p.dim() >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.1},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=peak_lr,
        betas=(0.9, 0.95),
    )

    use_grad_scaler = use_amp and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    warmup_steps = max(20, min(200, steps // 10))
    min_lr = peak_lr * 0.1

    def get_lr(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return peak_lr * float(step_idx + 1) / float(warmup_steps)
        if steps <= warmup_steps:
            return peak_lr
        progress = float(step_idx - warmup_steps) / float(max(1, steps - warmup_steps))
        return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    model.train()
    t0 = time.perf_counter()
    running_loss = 0.0
    log_interval = max(1, min(500, steps // 7))

    for step in range(steps):
        lr = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        x, y = train_sampler.sample_batch(batch_size)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits, _ = model(x, use_lora=False)
            loss = F.cross_entropy(logits.view(-1, 256), y.view(-1))

        if use_grad_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        running_loss += loss.item()

        if (step + 1) % log_interval == 0 or (step + 1) == steps:
            avg_bpc = (running_loss / log_interval if (step + 1) % log_interval == 0 else loss.item()) / math.log(2.0)
            running_loss = 0.0
            val_bpc = estimate_bpc_on_sampler(model, val_sampler, batch_size, device, amp_dtype, use_amp, n_batches=8)
            dt = time.perf_counter() - t0
            print(
                f"  [{name}] Step {step + 1:4d}/{steps} | "
                f"Train BPC: {avg_bpc:.4f} | Val BPC: {val_bpc:.4f} | "
                f"LR: {lr:.2e} | Time: {dt:.1f}s"
            )

    freeze_model(model)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "d_model": model.d_model,
                "n_layer": model.n_layer,
                "n_head": model.n_head,
                "max_seq_len": model.max_seq_len,
            },
        },
        ckpt_path,
    )
    print(f"  [{name}] Saved and frozen -> {ckpt_path}")


# ---------------------------------------------------------------------------
# 5. Ephemeral Adaptation Circuits (0-Backprop k-WTA Delta & Frozen-Key kNN Bank)
# ---------------------------------------------------------------------------

class SparseKWTADeltaCircuit:
    """
    0-Backprop Sparse k-WTA Delta Circuit:
    - Fixed column-normalized random projection P_rand: [d_model, kwta_dim]
    - Top kwta_k activations (ReLU + L2 normalization) -> sparse code s_t
    - Fixed-size fast-weight matrix W_sp: [kwta_dim, 256] (fp16, 512 KB)
    - Update rule: 0-backprop analytic delta pass.
    """

    def __init__(
        self,
        d_model: int,
        kwta_dim: int,
        kwta_k: int,
        device: torch.device,
        seed: int = 2026,
    ):
        self.d_model = d_model
        self.kwta_dim = kwta_dim
        self.kwta_k = kwta_k
        self.device = device

        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        p_rand = torch.randn(d_model, kwta_dim, device=device, generator=gen, dtype=torch.float32)
        self.P_rand = F.normalize(p_rand, p=2, dim=0, eps=1e-8)  # Column-normalized, fixed
        self.h_train_mean = torch.zeros(1, d_model, device=device, dtype=torch.float32)
        self.W_sp: Optional[torch.Tensor] = None

    @torch.no_grad()
    def fit_frozen_mean(
        self,
        small_core: ByteWikiLM,
        train_articles: List[WikiArticle],
        chunk_len: int,
        amp_dtype: torch.dtype,
        use_amp: bool,
    ) -> None:
        """Computes the frozen h_frozen mean strictly from train articles (0 leakage)."""
        xs = []
        for art in train_articles[:32]:
            if len(art.raw_bytes) >= chunk_len + 1:
                xs.append(torch.from_numpy(art.raw_bytes[:chunk_len]).long())
        if not xs:
            return
        xb = torch.stack(xs, dim=0).to(self.device)
        with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
            _, hf = small_core(xb, use_lora=False)
        self.h_train_mean = hf.float().mean(dim=(0, 1), keepdim=False).unsqueeze(0)

    def reset(self) -> None:
        # Zero-initialized [kwta_dim, 256] fp16 matrix at the start of each article (1024x256x2 = 512 KB)
        self.W_sp = torch.zeros(self.kwta_dim, 256, device=self.device, dtype=torch.float16)

    def clear(self) -> None:
        self.W_sp = None

    @torch.no_grad()
    def encode_sparse(self, h_frozen: torch.Tensor) -> torch.Tensor:
        """h_frozen: [T, d_model] -> s_t: [T, kwta_dim] (float32, unit L2-norm, kwta_k-sparse)."""
        h_centered = h_frozen.float() - self.h_train_mean
        h_norm = F.normalize(h_centered, p=2, dim=-1, eps=1e-6)
        z = F.relu(h_norm @ self.P_rand)  # [T, kwta_dim]
        topk_vals, topk_idx = torch.topk(z, k=self.kwta_k, dim=-1)
        s = torch.zeros_like(z)
        s.scatter_(-1, topk_idx, topk_vals)
        s_t = F.normalize(s, p=2, dim=-1, eps=1e-6)
        return s_t

    @torch.no_grad()
    def predict_logits(self, logits_frozen: torch.Tensor, s_t: torch.Tensor) -> torch.Tensor:
        """logits = logits_frozen + s_t @ W_sp"""
        assert self.W_sp is not None
        delta_logits = s_t @ self.W_sp.float()
        return logits_frozen.float() + delta_logits

    @torch.no_grad()
    def update(
        self,
        logits_frozen: torch.Tensor,
        s_t: torch.Tensor,
        y: torch.Tensor,
        lr_sp: float,
        decay: float,
        n_passes: int = 2,
    ) -> None:
        """
        Runs n_passes (2-3) analytic delta passes over the observed chunk:
          err = one_hot(y) - softmax(logits_frozen + s_t @ W_sp)
          W_sp = decay * W_sp + lr_sp * (s_eff.T @ err)
        Dividing by active feature counts (active_counts >= 1) bounds the spectral radius
        <= 1.0 by Cauchy-Schwarz while preserving full 1.0 update gain on singleton (rare/OOV) tokens.
        """
        assert self.W_sp is not None
        y_oh = F.one_hot(y, num_classes=256).float()  # [T, 256]
        w_fp32 = self.W_sp.float()
        lf = logits_frozen.float()
        active_counts = (s_t > 0).float().sum(dim=0, keepdim=True).clamp_min(1.0)
        s_eff = s_t / active_counts  # [T, kwta_dim]

        for p_idx in range(n_passes):
            cur_decay = decay if p_idx == 0 else 1.0
            probs = F.softmax(lf + (s_t @ w_fp32), dim=-1)
            err = y_oh - probs  # [T, 256]
            w_fp32 = cur_decay * w_fp32 + lr_sp * (s_eff.T @ err)

        self.W_sp = w_fp32.to(torch.float16)


class FrozenKeyKNNBank:
    """
    Frozen-Key External kNN Memory:
    - Keys (K_mem) and Queries (Q) are ALWAYS produced by L2-normalizing the final
      LayerNorm output (h_frozen) of the frozen small_core (0 Key Drift).
    """

    def __init__(
        self,
        device: torch.device,
        topk: int = 16,
        knn_temp: float = 28.0,
        gate_sharpness: float = 28.0,
    ):
        self.device = device
        self.topk = topk
        self.knn_temp = knn_temp
        self.gate_sharpness = gate_sharpness
        self.k_chunks: List[torch.Tensor] = []
        self.v_chunks: List[torch.Tensor] = []
        self._k_cat: Optional[torch.Tensor] = None
        self._v_cat: Optional[torch.Tensor] = None

    def reset(self) -> None:
        self.k_chunks.clear()
        self.v_chunks.clear()
        self._k_cat = None
        self._v_cat = None

    def clear(self) -> None:
        self.reset()

    @property
    def is_empty(self) -> bool:
        return len(self.k_chunks) == 0

    @torch.no_grad()
    def add(self, h_frozen: torch.Tensor, y: torch.Tensor) -> None:
        k_norm = F.normalize(h_frozen.float(), p=2, dim=-1, eps=1e-6).to(torch.float16)
        self.k_chunks.append(k_norm)
        self.v_chunks.append(y.long())
        self._k_cat = None
        self._v_cat = None

    @torch.no_grad()
    def _materialize(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._k_cat is None or self._v_cat is None:
            self._k_cat = torch.cat(self.k_chunks, dim=0)  # [N, d_model] fp16
            self._v_cat = torch.cat(self.v_chunks, dim=0)  # [N] long
        return self._k_cat, self._v_cat

    @torch.no_grad()
    def mix_probs(
        self,
        base_logits: torch.Tensor,
        h_frozen: torch.Tensor,
        gate_center: float,
        max_lam: float,
    ) -> torch.Tensor:
        """
        Interpolates the base probability distribution with the h_frozen-queried kNN distribution:
          p_mix = (1 - lam) * softmax(base_logits) + lam * p_knn
        """
        p_base = F.softmax(base_logits.float(), dim=-1)
        if self.is_empty:
            return p_base

        k_mem, v_mem = self._materialize()
        q = F.normalize(h_frozen.float(), p=2, dim=-1, eps=1e-6)  # [T, d_model]
        sim = q @ k_mem.float().T  # [T, N_mem]

        k_eff = min(self.topk, sim.shape[-1])
        top_sim, top_idx = torch.topk(sim, k=k_eff, dim=-1)  # [T, k_eff]
        top_vals = v_mem[top_idx]                            # [T, k_eff]

        knn_w = F.softmax(top_sim * self.knn_temp, dim=-1)
        p_knn = torch.zeros_like(p_base)
        p_knn.scatter_add_(-1, top_vals, knn_w)

        max_sim = top_sim[:, 0:1]  # [T, 1]
        lam = max_lam * torch.sigmoid((max_sim - gate_center) * self.gate_sharpness)
        return (1.0 - lam) * p_base + lam * p_knn


# ---------------------------------------------------------------------------
# 6. Causal Article Evaluator & Validation Calibration
# ---------------------------------------------------------------------------

SYSTEM_NAMES = [
    "small_frozen",
    "static_large",
    "ephem_lora",
    "delta_kwta_0bp",
    "bank_only",
    "delta_kwta_bank",
    "lora_bank",
]

SYSTEM_LABELS_TR = {
    "small_frozen": "small_frozen (850K)",
    "static_large": "static_large (4.85M, 5.7x)",
    "ephem_lora": "ephem_lora (Backprop LoRA)",
    "delta_kwta_0bp": "delta_kwta_0bp (0-BP k-WTA)",
    "bank_only": "bank_only (Frozen kNN)",
    "delta_kwta_bank": "delta_kwta_bank (0-BP Full)",
    "lora_bank": "lora_bank (LoRA + kNN)",
}


@dataclass
class HyperParams:
    ephem_lr: float = 1.5e-3
    lr_sp: float = 0.7
    decay: float = 0.98
    bank_gate_center: float = 0.85
    bank_max_lam: float = 0.45


def logits_to_token_bpc(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Returns per-target-byte BPC (bits per character) vector [T]."""
    loss_nats = F.cross_entropy(logits.float(), y, reduction="none")
    return loss_nats / math.log(2.0)


def probs_to_token_bpc(probs: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    p_true = probs.gather(-1, y.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
    return -torch.log2(p_true)


def extract_article_chunks(article: WikiArticle, chunk_len: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Splits an article into disjoint causal chunks of `chunk_len` bytes.
    Returns:
      x_chunks:   [N_chunks, chunk_len] uint8
      y_chunks:   [N_chunks, chunk_len] uint8
      oov_chunks: [N_chunks, chunk_len] bool (OOV mask of target byte y)
    """
    L = len(article.raw_bytes)
    n_chunks = (L - 1) // chunk_len
    end_in = n_chunks * chunk_len
    x_chunks = article.raw_bytes[:end_in].reshape(n_chunks, chunk_len)
    y_chunks = article.raw_bytes[1 : end_in + 1].reshape(n_chunks, chunk_len)
    oov_chunks = article.oov_byte_mask[1 : end_in + 1].reshape(n_chunks, chunk_len)
    return x_chunks, y_chunks, oov_chunks


def update_ephemeral_lora_step(
    small_core: ByteWikiLM,
    lora_opt: torch.optim.Optimizer,
    lora_params: List[torch.Tensor],
    sliding_x: collections.deque,
    sliding_y: collections.deque,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    n_steps: int = 2,
) -> None:
    """Updates only the ephemeral LoRA weights via 2 AdamW steps over a 4-chunk sliding buffer."""
    bx = torch.stack(list(sliding_x), dim=0)  # [<=4, chunk_len]
    by = torch.stack(list(sliding_y), dim=0)  # [<=4, chunk_len]

    for _ in range(n_steps):
        lora_opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits, _ = small_core(bx, use_lora=True)
            loss = F.cross_entropy(logits.view(-1, 256), by.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        lora_opt.step()


def calibrate_on_validation(
    small_core: ByteWikiLM,
    kwta_circuit: SparseKWTADeltaCircuit,
    knn_bank: FrozenKeyKNNBank,
    val_articles: List[WikiArticle],
    chunk_len: int,
    rank: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> HyperParams:
    """
    Grid-search calibration on the 6 longest validation articles (never touching Test!):
      - ephem_lr in [5e-4, 1.5e-3, 3e-3]
      - delta_kwta: lr_sp in [0.4, 0.7, 1.0], decay in [0.95, 0.98]
      - kNN Bank: bank_gate_center in [0.78, 0.85, 0.90], bank_max_lam in [0.35, 0.50]
    """
    val6 = sorted(val_articles, key=lambda a: len(a.raw_bytes), reverse=True)[:6]
    print(f"\n=== Validation Calibration (Longest {len(val6)} validation articles, Test untouched) ===")

    # 1) Cache frozen small_core outputs (logits_frozen, h_frozen, s_t) for the 6 validation articles
    max_val_chunks = 32
    cached_val = []
    with torch.no_grad():
        for art in val6:
            x_np, y_np, _ = extract_article_chunks(art, chunk_len)
            x_np = x_np[:max_val_chunks]
            y_np = y_np[:max_val_chunks]
            x_all = torch.from_numpy(x_np).to(device=device, dtype=torch.long)
            y_all = torch.from_numpy(y_np).to(device=device, dtype=torch.long)

            lf_list, hf_list, st_list = [], [], []
            # Batched frozen forward pass — intra-chunk causality is strictly preserved
            bs = 64
            for i in range(0, len(x_all), bs):
                xb = x_all[i : i + bs]
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    lf, hf = small_core(xb, use_lora=False)
                lf_f = lf.float()
                hf_f = hf.float()
                for c_idx in range(xb.shape[0]):
                    lf_list.append(lf_f[c_idx])
                    hf_list.append(hf_f[c_idx])
                    st_list.append(kwta_circuit.encode_sparse(hf_f[c_idx]))
            cached_val.append((x_all, y_all, lf_list, hf_list, st_list))

    # --- Grid 1: ephem_lr ---
    ephem_lr_grid = [5e-4, 1.5e-3, 3e-3]
    best_ephem_lr = ephem_lr_grid[0]
    best_ephem_bpc = float("inf")

    for cand_lr in ephem_lr_grid:
        tot_bpc = 0.0
        tot_toks = 0
        for x_all, y_all, _, _, _ in cached_val:
            lora_params = small_core.init_ephemeral_lora(rank=rank)
            lora_opt = torch.optim.AdamW(lora_params, lr=cand_lr, weight_decay=0.01)
            sliding_x: collections.deque = collections.deque(maxlen=4)
            sliding_y: collections.deque = collections.deque(maxlen=4)

            for k in range(len(x_all)):
                xk = x_all[k : k + 1]
                yk = y_all[k]
                with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits_k, _ = small_core(xk, use_lora=True)
                bpc_k = logits_to_token_bpc(logits_k[0], yk)
                tot_bpc += bpc_k.sum().item()
                tot_toks += yk.numel()

                sliding_x.append(x_all[k])
                sliding_y.append(yk)
                update_ephemeral_lora_step(
                    small_core, lora_opt, lora_params, sliding_x, sliding_y,
                    device=device, amp_dtype=amp_dtype, use_amp=use_amp, n_steps=2,
                )
            small_core.clear_ephemeral_lora()

        mean_bpc = tot_bpc / tot_toks
        print(f"  [Val LoRA] ephem_lr={cand_lr:.1e} -> Val BPC={mean_bpc:.4f}")
        if mean_bpc < best_ephem_bpc:
            best_ephem_bpc = mean_bpc
            best_ephem_lr = cand_lr

    # --- Grid 2: delta_kwta (lr_sp, decay) ---
    lr_sp_grid = [0.4, 0.7, 1.0]
    decay_grid = [0.95, 0.98]
    best_lr_sp, best_decay = lr_sp_grid[0], decay_grid[0]
    best_kwta_bpc = float("inf")

    for cand_lr_sp in lr_sp_grid:
        for cand_decay in decay_grid:
            tot_bpc = 0.0
            tot_toks = 0
            for _, y_all, lf_list, _, st_list in cached_val:
                kwta_circuit.reset()
                for k in range(len(y_all)):
                    yk = y_all[k]
                    lf_k = lf_list[k]
                    st_k = st_list[k]
                    logits_k = kwta_circuit.predict_logits(lf_k, st_k)
                    tot_bpc += logits_to_token_bpc(logits_k, yk).sum().item()
                    tot_toks += yk.numel()
                    kwta_circuit.update(lf_k, st_k, yk, lr_sp=cand_lr_sp, decay=cand_decay, n_passes=2)
                kwta_circuit.clear()

            mean_bpc = tot_bpc / tot_toks
            print(f"  [Val k-WTA] lr_sp={cand_lr_sp:.2f}, decay={cand_decay:.2f} -> Val BPC={mean_bpc:.4f}")
            if mean_bpc < best_kwta_bpc:
                best_kwta_bpc = mean_bpc
                best_lr_sp = cand_lr_sp
                best_decay = cand_decay

    # --- Grid 3: kNN Bank (bank_gate_center, bank_max_lam) ---
    gate_grid = [0.78, 0.85, 0.90]
    lam_grid = [0.35, 0.50]
    best_gate, best_lam = gate_grid[0], lam_grid[0]
    best_bank_bpc = float("inf")

    for cand_gate in gate_grid:
        for cand_lam in lam_grid:
            tot_bpc = 0.0
            tot_toks = 0
            for _, y_all, lf_list, hf_list, _ in cached_val:
                knn_bank.reset()
                for k in range(len(y_all)):
                    yk = y_all[k]
                    lf_k = lf_list[k]
                    hf_k = hf_list[k]
                    probs_k = knn_bank.mix_probs(lf_k, hf_k, gate_center=cand_gate, max_lam=cand_lam)
                    tot_bpc += probs_to_token_bpc(probs_k, yk).sum().item()
                    tot_toks += yk.numel()
                    knn_bank.add(hf_k, yk)
                knn_bank.clear()

            mean_bpc = tot_bpc / tot_toks
            print(f"  [Val kNN ] gate_center={cand_gate:.2f}, max_lam={cand_lam:.2f} -> Val BPC={mean_bpc:.4f}")
            if mean_bpc < best_bank_bpc:
                best_bank_bpc = mean_bpc
                best_gate = cand_gate
                best_lam = cand_lam

    hp = HyperParams(
        ephem_lr=best_ephem_lr,
        lr_sp=best_lr_sp,
        decay=best_decay,
        bank_gate_center=best_gate,
        bank_max_lam=best_lam,
    )
    print(
        f"  -> Selected Hyperparameters: ephem_lr={hp.ephem_lr:.1e} | "
        f"lr_sp={hp.lr_sp:.2f}, decay={hp.decay:.2f} | "
        f"gate_center={hp.bank_gate_center:.2f}, max_lam={hp.bank_max_lam:.2f}"
    )
    return hp


# ---------------------------------------------------------------------------
# 7. 7-Way Leak-Free Test Evaluation
# ---------------------------------------------------------------------------

def run_single_system_on_article(
    sys_name: str,
    small_core: ByteWikiLM,
    static_large: ByteWikiLM,
    kwta_circuit: SparseKWTADeltaCircuit,
    knn_bank: FrozenKeyKNNBank,
    x_gpu: torch.Tensor,  # [N_chunks, chunk_len] long
    y_gpu: torch.Tensor,  # [N_chunks, chunk_len] long
    hp: HyperParams,
    rank: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> Tuple[np.ndarray, float]:
    """
    Evaluates a single system on a single test article under strict causality
    (FIRST predict/score, THEN update; full ephemeral teardown/reset at article end).
    Returns:
      token_bpc: [N_chunks, chunk_len] float32 numpy array
      adapt_ms:  Total wall-clock processing time (ms) on this article
    """
    n_chunks, chunk_len = x_gpu.shape
    bpc_out = torch.empty((n_chunks, chunk_len), device=device, dtype=torch.float32)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_start = time.perf_counter()

    if sys_name == "small_frozen":
        with torch.no_grad():
            for k in range(n_chunks):
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits, _ = small_core(x_gpu[k : k + 1], use_lora=False)
                bpc_out[k] = logits_to_token_bpc(logits[0], y_gpu[k])

    elif sys_name == "static_large":
        with torch.no_grad():
            for k in range(n_chunks):
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits, _ = static_large(x_gpu[k : k + 1], use_lora=False)
                bpc_out[k] = logits_to_token_bpc(logits[0], y_gpu[k])

    elif sys_name == "ephem_lora":
        lora_params = small_core.init_ephemeral_lora(rank=rank)
        lora_opt = torch.optim.AdamW(lora_params, lr=hp.ephem_lr, weight_decay=0.01)
        sliding_x: collections.deque = collections.deque(maxlen=4)
        sliding_y: collections.deque = collections.deque(maxlen=4)
        try:
            for k in range(n_chunks):
                # 1) FIRST predict and measure BPC (0 future leakage)
                with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits, _ = small_core(x_gpu[k : k + 1], use_lora=True)
                bpc_out[k] = logits_to_token_bpc(logits[0], y_gpu[k])

                # 2) THEN update via 2 AdamW steps on the sliding buffer
                sliding_x.append(x_gpu[k])
                sliding_y.append(y_gpu[k])
                update_ephemeral_lora_step(
                    small_core, lora_opt, lora_params, sliding_x, sliding_y,
                    device=device, amp_dtype=amp_dtype, use_amp=use_amp, n_steps=2,
                )
        finally:
            # 3) Full ephemeral teardown at article end
            small_core.clear_ephemeral_lora()
            del lora_opt, lora_params

    elif sys_name == "delta_kwta_0bp":
        kwta_circuit.reset()
        try:
            with torch.no_grad():
                for k in range(n_chunks):
                    # 1) FIRST predict using frozen h_frozen + sparse code s_t
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        lf, hf = small_core(x_gpu[k : k + 1], use_lora=False)
                    lf_0, hf_0 = lf[0].float(), hf[0].float()
                    st_k = kwta_circuit.encode_sparse(hf_0)
                    logits = kwta_circuit.predict_logits(lf_0, st_k)
                    bpc_out[k] = logits_to_token_bpc(logits, y_gpu[k])

                    # 2) THEN apply 0-backprop analytic delta update
                    kwta_circuit.update(lf_0, st_k, y_gpu[k], lr_sp=hp.lr_sp, decay=hp.decay, n_passes=2)
        finally:
            kwta_circuit.clear()

    elif sys_name == "bank_only":
        knn_bank.reset()
        try:
            with torch.no_grad():
                for k in range(n_chunks):
                    # 1) FIRST query external memory with frozen h_frozen and predict
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        lf, hf = small_core(x_gpu[k : k + 1], use_lora=False)
                    lf_0, hf_0 = lf[0].float(), hf[0].float()
                    probs = knn_bank.mix_probs(
                        lf_0, hf_0, gate_center=hp.bank_gate_center, max_lam=hp.bank_max_lam
                    )
                    bpc_out[k] = probs_to_token_bpc(probs, y_gpu[k])

                    # 2) THEN append frozen h_frozen and ground-truth next bytes to the bank
                    knn_bank.add(hf_0, y_gpu[k])
        finally:
            knn_bank.clear()

    elif sys_name == "delta_kwta_bank":
        # Purely 0-backprop hybrid: 0-Backprop k-WTA Delta + Frozen-Key kNN Bank
        kwta_circuit.reset()
        knn_bank.reset()
        try:
            with torch.no_grad():
                for k in range(n_chunks):
                    # 1) FIRST predict
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        lf, hf = small_core(x_gpu[k : k + 1], use_lora=False)
                    lf_0, hf_0 = lf[0].float(), hf[0].float()
                    st_k = kwta_circuit.encode_sparse(hf_0)
                    logits_kwta = kwta_circuit.predict_logits(lf_0, st_k)
                    probs = knn_bank.mix_probs(
                        logits_kwta, hf_0, gate_center=hp.bank_gate_center, max_lam=hp.bank_max_lam
                    )
                    bpc_out[k] = probs_to_token_bpc(probs, y_gpu[k])

                    # 2) THEN update both 0-backprop memories
                    kwta_circuit.update(lf_0, st_k, y_gpu[k], lr_sp=hp.lr_sp, decay=hp.decay, n_passes=2)
                    knn_bank.add(hf_0, y_gpu[k])
        finally:
            kwta_circuit.clear()
            knn_bank.clear()

    elif sys_name == "lora_bank":
        # Backprop Ephemeral LoRA + Frozen-Key External kNN Memory
        # CRITICAL RULE 1: kNN keys and queries are NEVER drawn from the adapting circuit;
        # they are always produced from the frozen small_core's h_frozen representations!
        lora_params = small_core.init_ephemeral_lora(rank=rank)
        lora_opt = torch.optim.AdamW(lora_params, lr=hp.ephem_lr, weight_decay=0.01)
        sliding_x = collections.deque(maxlen=4)
        sliding_y = collections.deque(maxlen=4)
        knn_bank.reset()
        try:
            for k in range(n_chunks):
                # 1) FIRST compute frozen h_frozen (for keys/queries) and LoRA logits (for base prediction)
                with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    _, hf = small_core(x_gpu[k : k + 1], use_lora=False)
                    logits_lora, _ = small_core(x_gpu[k : k + 1], use_lora=True)
                hf_0 = hf[0].float()
                probs = knn_bank.mix_probs(
                    logits_lora[0].float(), hf_0, gate_center=hp.bank_gate_center, max_lam=hp.bank_max_lam
                )
                bpc_out[k] = probs_to_token_bpc(probs, y_gpu[k])

                # 2) THEN update LoRA (2 AdamW steps) and kNN Bank (using h_frozen!)
                sliding_x.append(x_gpu[k])
                sliding_y.append(y_gpu[k])
                update_ephemeral_lora_step(
                    small_core, lora_opt, lora_params, sliding_x, sliding_y,
                    device=device, amp_dtype=amp_dtype, use_amp=use_amp, n_steps=2,
                )
                knn_bank.add(hf_0, y_gpu[k])
        finally:
            small_core.clear_ephemeral_lora()
            knn_bank.clear()
            del lora_opt, lora_params
    else:
        raise ValueError(f"Unknown system: {sys_name}")

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    return bpc_out.cpu().numpy(), elapsed_ms


# ---------------------------------------------------------------------------
# 8. Reporting, Plotting (`results/wiki_ablation.png`) & Live Article X-Ray
# ---------------------------------------------------------------------------

def clean_uint8_ascii_word(word_u8: np.ndarray) -> str:
    """Extracts a clean printable ASCII word from a uint8 byte array."""
    ascii_codes = [int(b) for b in word_u8 if 32 <= int(b) <= 126]
    return bytes(ascii_codes).decode("ascii", errors="ignore")


XRAY_STOPWORDS = {
    "the", "and", "was", "were", "for", "that", "with", "from", "his", "her",
    "had", "not", "are", "but", "have", "this", "which", "their", "also", "been",
    "into", "after", "first", "one", "two", "its", "they", "who", "she", "him",
    "has", "would", "when", "more", "other", "than", "over", "only", "most",
    "some", "such", "about", "between", "during", "while", "where", "there",
}


def top_gained_words_xray(
    article: WikiArticle,
    bpc_ref: np.ndarray,      # [N_chunks * chunk_len] static_large BPC
    bpc_adapt: np.ndarray,    # [N_chunks * chunk_len] adaptive system BPC
    top_n: int = 12,
) -> List[Tuple[str, int, bool, float, float, float]]:
    """
    Returns the top `top_n` content words (via clean uint8 ASCII decoding) with the
    highest cumulative bit savings relative to `static_large` within the article.
    """
    n_pred = len(bpc_ref)
    eval_u8 = article.raw_bytes[: n_pred + 1]
    eval_bytes = eval_u8.tobytes()

    word_stats: Dict[str, List[float]] = {}
    word_oov: Dict[str, bool] = {}

    for m in WORD_BYTES_RE.finditer(eval_bytes):
        s_idx, e_idx = m.start(), m.end()
        if s_idx < 1 or e_idx > n_pred + 1 or (e_idx - s_idx) < 3:
            continue
        w_str = clean_uint8_ascii_word(eval_u8[s_idx:e_idx])
        if len(w_str) < 3 or w_str.lower() in XRAY_STOPWORDS:
            continue
        # Byte index j (j >= 1) corresponds to target prediction index (j - 1) in the BPC array
        t_start = s_idx - 1
        t_end = e_idx - 1
        ref_slice = bpc_ref[t_start:t_end]
        adp_slice = bpc_adapt[t_start:t_end]

        bits_saved = float(np.sum(ref_slice - adp_slice))
        if w_str not in word_stats:
            word_stats[w_str] = [0.0, 0.0, 0.0, 0.0]  # [count, byte_count, sum_ref, sum_adp]
            word_oov[w_str] = bool(np.any(article.oov_byte_mask[s_idx:e_idx]))
        st = word_stats[w_str]
        st[0] += 1.0
        st[1] += float(t_end - t_start)
        st[2] += float(np.sum(ref_slice))
        st[3] += float(np.sum(adp_slice))

    ranked = []
    for w_str, (cnt, b_cnt, sum_ref, sum_adp) in word_stats.items():
        total_gain = sum_ref - sum_adp
        ranked.append((
            w_str,
            int(cnt),
            word_oov[w_str],
            sum_ref / max(1.0, b_cnt),
            sum_adp / max(1.0, b_cnt),
            total_gain,
        ))

    ranked.sort(key=lambda item: item[5], reverse=True)
    return ranked[:top_n]


def save_ablation_plot(
    out_path: Path,
    chunk_curves: Dict[str, np.ndarray],
    ord_bpcs: Dict[str, float],
    oov_bpcs: Dict[str, float],
    max_plot_chunks: int = 12,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.2), dpi=180)

    styles = {
        "small_frozen":    {"color": "#7f8c8d", "ls": "--", "marker": "o", "lw": 2.0},
        "static_large":    {"color": "#1f2937", "ls": "--", "marker": "s", "lw": 2.5},
        "ephem_lora":      {"color": "#2563eb", "ls": "-",  "marker": "^", "lw": 2.0},
        "delta_kwta_0bp":  {"color": "#d97706", "ls": "-",  "marker": "D", "lw": 2.0},
        "bank_only":       {"color": "#059669", "ls": "-",  "marker": "v", "lw": 2.0},
        "delta_kwta_bank": {"color": "#dc2626", "ls": "-",  "marker": "P", "lw": 2.6},
        "lora_bank":       {"color": "#7c3aed", "ls": "-",  "marker": "*", "lw": 2.6},
    }

    # Left Panel: Chunk 1..12 BPC Trajectory
    xs = np.arange(1, max_plot_chunks + 1)
    for sys_name in SYSTEM_NAMES:
        ys = chunk_curves[sys_name][:max_plot_chunks]
        st = styles[sys_name]
        ax1.plot(
            xs[: len(ys)],
            ys,
            label=SYSTEM_LABELS_TR[sys_name],
            color=st["color"],
            linestyle=st["ls"],
            marker=st["marker"],
            linewidth=st["lw"],
            markersize=5.5,
        )

    ax1.set_title("Intra-Article BPC Trajectory Across Chunks (Chunks 1..12)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Intra-Article Chunk Index", fontsize=10.5)
    ax1.set_ylabel("Bits per Character (BPC — Lower is Better)", fontsize=10.5)
    ax1.set_xticks(xs)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(fontsize=8.5, loc="best", framealpha=0.92)

    # Right Panel: Ordinary Language vs Novel Facts (OOV) Bar Chart
    x_pos = np.arange(len(SYSTEM_NAMES))
    width = 0.37
    ord_vals = [ord_bpcs[s] for s in SYSTEM_NAMES]
    oov_vals = [oov_bpcs[s] for s in SYSTEM_NAMES]

    bars1 = ax2.bar(x_pos - width / 2, ord_vals, width, label="Ordinary Language BPC", color="#3b82f6", alpha=0.9)
    bars2 = ax2.bar(x_pos + width / 2, oov_vals, width, label="Novel Facts (OOV) BPC", color="#ef4444", alpha=0.9)

    ax2.set_title("Ordinary Language vs Novel Facts (OOV) BPC Comparison", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Bits per Character (BPC — Lower is Better)", fontsize=10.5)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(SYSTEM_NAMES, rotation=24, ha="right", fontsize=9)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax2.legend(fontsize=9.5, loc="upper right")

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    fig.suptitle(
        "WikiText-2 Raw: Small Frozen Core (850K) Ephemeral Adaptation vs 5.7x Static Transformer (4.85M)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 9. Main Pipeline & CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="WikiText-2 Raw Small Frozen Core & Ephemeral Adaptation GPU Benchmark"
    )
    parser.add_argument("--steps", type=int, default=3500, help="Base model pretraining steps")
    parser.add_argument("--batch_size", type=int, default=64, help="Base pretraining batch size")
    parser.add_argument("--chunk_len", type=int, default=256, help="Article chunk length (bytes)")
    parser.add_argument("--test_articles", type=int, default=30, help="Number of long test articles to evaluate")
    parser.add_argument("--rank", type=int, default=8, help="Ephemeral LoRA rank")
    parser.add_argument("--kwta_dim", type=int, default=1024, help="k-WTA expansion dimension")
    parser.add_argument("--kwta_k", type=int, default=32, help="k-WTA active winners count")
    parser.add_argument("--eval_only", action="store_true", help="Skip pretraining; load checkpoints and evaluate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
        except Exception:
            pass
    args = parse_args()
    set_seed(args.seed)

    device, amp_dtype, use_amp, hw_desc = detect_device_and_amp()
    print("=" * 94)
    print(" WIKI EPHEMERAL BENCHMARK — Small Frozen Core vs 5.7x Larger Static Transformer")
    print("=" * 94)
    print(f"Hardware      : {hw_desc}")
    print(
        f"Configuration : steps={args.steps}, batch_size={args.batch_size}, chunk_len={args.chunk_len}, "
        f"test_articles={args.test_articles}, rank={args.rank}, kwta={args.kwta_dim}/{args.kwta_k}, "
        f"eval_only={args.eval_only}"
    )

    root_dir = Path(__file__).resolve().parent.parent
    ckpt_dir = root_dir / "checkpoints"
    results_dir = root_dir / "results"
    small_ckpt = ckpt_dir / "small_core.pt"
    large_ckpt = ckpt_dir / "static_large.pt"

    # 1. Load dataset and split into articles
    t_data = time.perf_counter()
    raw_splits = load_wikitext2_raw_lines(root_dir / "data_cache")
    train_raw_arts = split_lines_into_articles(raw_splits["train"])
    val_raw_arts = split_lines_into_articles(raw_splits["validation"])
    test_raw_arts = split_lines_into_articles(raw_splits["test"])

    seen_words = build_seen_words(train_raw_arts, min_freq=3)
    train_arts = annotate_articles(train_raw_arts, seen_words)
    val_arts = annotate_articles(val_raw_arts, seen_words)
    test_arts = annotate_articles(test_raw_arts, seen_words)

    # Leak-free verification (title overlap check)
    train_titles = {a.title for a in train_arts}
    test_titles = {a.title for a in test_arts}
    overlap_titles = train_titles.intersection(test_titles)
    print(
        f"Dataset       : Train={len(train_arts)} articles | Val={len(val_arts)} articles | "
        f"Test={len(test_arts)} articles | seen_words(>={3})={len(seen_words):,} "
        f"| Title Overlap={len(overlap_titles)} ({time.perf_counter() - t_data:.1f}s)"
    )

    # 2. Instantiate models (GPT-2 initialization)
    small_core = ByteWikiLM(
        d_model=128, n_layer=4, n_head=4, max_seq_len=args.chunk_len, vocab_size=256, dropout=0.1
    ).to(device)
    static_large = ByteWikiLM(
        d_model=256, n_layer=6, n_head=8, max_seq_len=args.chunk_len, vocab_size=256, dropout=0.1
    ).to(device)

    n_small = count_parameters(small_core)
    n_large = count_parameters(static_large)
    print(
        f"Models        : small_core={n_small:,} params (~{n_small/1e3:.0f}K) | "
        f"static_large={n_large:,} params (~{n_large/1e6:.2f}M, {n_large / n_small:.2f}x larger)"
    )

    # 3. Pretraining or Checkpoint Loading
    if args.eval_only:
        if not small_ckpt.exists() or not large_ckpt.exists():
            raise FileNotFoundError(
                f"--eval_only specified, but checkpoint not found: {small_ckpt} / {large_ckpt}"
            )
        print("\n[--eval_only] Loading base model weights from checkpoints...")
        sc_data = torch.load(small_ckpt, map_location=device, weights_only=True)
        sl_data = torch.load(large_ckpt, map_location=device, weights_only=True)
        small_core.load_state_dict(sc_data["model_state_dict"])
        static_large.load_state_dict(sl_data["model_state_dict"])
        freeze_model(small_core)
        freeze_model(static_large)
    else:
        train_sampler = ArticleBatchSampler(train_arts, chunk_len=args.chunk_len, device=device)
        val_sampler = ArticleBatchSampler(val_arts, chunk_len=args.chunk_len, device=device)
        train_base_model(
            name="small_core",
            model=small_core,
            train_sampler=train_sampler,
            val_sampler=val_sampler,
            steps=args.steps,
            batch_size=args.batch_size,
            peak_lr=2.0e-3,
            device=device,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
            ckpt_path=small_ckpt,
        )
        train_base_model(
            name="static_large",
            model=static_large,
            train_sampler=train_sampler,
            val_sampler=val_sampler,
            steps=args.steps,
            batch_size=args.batch_size,
            peak_lr=1.5e-3,
            device=device,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
            ckpt_path=large_ckpt,
        )

    # 4. Frozen core weight fingerprint (reference for Zero-Drift Guarantee)
    freeze_model(small_core)
    freeze_model(static_large)
    frozen_fingerprint = snapshot_model_state(small_core)

    kwta_circuit = SparseKWTADeltaCircuit(
        d_model=small_core.d_model,
        kwta_dim=args.kwta_dim,
        kwta_k=args.kwta_k,
        device=device,
    )
    kwta_circuit.fit_frozen_mean(
        small_core=small_core,
        train_articles=train_arts,
        chunk_len=args.chunk_len,
        amp_dtype=amp_dtype,
        use_amp=use_amp,
    )
    knn_bank = FrozenKeyKNNBank(device=device, topk=16, knn_temp=28.0, gate_sharpness=28.0)

    # GPU warmup (for fair ms/article timing)
    with torch.no_grad():
        dummy_x = torch.zeros((1, args.chunk_len), device=device, dtype=torch.long)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            small_core(dummy_x, use_lora=False)
            static_large(dummy_x, use_lora=False)
        if device.type == "cuda":
            torch.cuda.synchronize()

    # 5. Validation Calibration (without touching Test)
    hp = calibrate_on_validation(
        small_core=small_core,
        kwta_circuit=kwta_circuit,
        knn_bank=knn_bank,
        val_articles=val_arts,
        chunk_len=args.chunk_len,
        rank=args.rank,
        device=device,
        amp_dtype=amp_dtype,
        use_amp=use_amp,
    )

    val_drift = compute_max_weight_drift(small_core, frozen_fingerprint)
    assert val_drift == 0.0, f"Weight drift detected after validation calibration: {val_drift}"

    # 6. 7-Way Leak-Free Test Benchmark
    min_req_bytes = 2 * args.chunk_len + 1
    eligible_test = [a for a in test_arts if len(a.raw_bytes) >= min_req_bytes]
    selected_test = sorted(eligible_test, key=lambda a: len(a.raw_bytes), reverse=True)[: args.test_articles]

    print(
        f"\n=== 7-Way Test Ablation ({len(selected_test)} long unseen articles, "
        f"min={len(selected_test[-1].raw_bytes):,}B, max={len(selected_test[0].raw_bytes):,}B) ==="
    )

    max_plot_chunks = 12
    sys_total_bpc_sum = {s: 0.0 for s in SYSTEM_NAMES}
    sys_total_toks = {s: 0 for s in SYSTEM_NAMES}
    sys_ord_bpc_sum = {s: 0.0 for s in SYSTEM_NAMES}
    sys_ord_toks = {s: 0 for s in SYSTEM_NAMES}
    sys_oov_bpc_sum = {s: 0.0 for s in SYSTEM_NAMES}
    sys_oov_toks = {s: 0 for s in SYSTEM_NAMES}
    sys_ms_list: Dict[str, List[float]] = {s: [] for s in SYSTEM_NAMES}
    sys_chunk_sum = {s: np.zeros(max_plot_chunks, dtype=np.float64) for s in SYSTEM_NAMES}
    sys_chunk_cnt = {s: np.zeros(max_plot_chunks, dtype=np.int64) for s in SYSTEM_NAMES}
    sys_wins_all7 = {s: 0 for s in SYSTEM_NAMES}
    sys_beats_large = {s: 0 for s in SYSTEM_NAMES}

    per_article_records = []

    for art_idx, art in enumerate(selected_test):
        x_np, y_np, oov_np = extract_article_chunks(art, args.chunk_len)
        x_gpu = torch.from_numpy(x_np).to(device=device, dtype=torch.long)
        y_gpu = torch.from_numpy(y_np).to(device=device, dtype=torch.long)
        oov_flat = oov_np.reshape(-1)
        ord_flat = ~oov_flat

        art_bpcs: Dict[str, float] = {}
        art_flat_arrays: Dict[str, np.ndarray] = {}

        for sys_name in SYSTEM_NAMES:
            bpc_mat, elapsed_ms = run_single_system_on_article(
                sys_name=sys_name,
                small_core=small_core,
                static_large=static_large,
                kwta_circuit=kwta_circuit,
                knn_bank=knn_bank,
                x_gpu=x_gpu,
                y_gpu=y_gpu,
                hp=hp,
                rank=args.rank,
                device=device,
                amp_dtype=amp_dtype,
                use_amp=use_amp,
            )
            flat_bpc = bpc_mat.reshape(-1)
            art_flat_arrays[sys_name] = flat_bpc
            art_bpcs[sys_name] = float(np.mean(flat_bpc))
            sys_ms_list[sys_name].append(elapsed_ms)

            sys_total_bpc_sum[sys_name] += float(np.sum(flat_bpc))
            sys_total_toks[sys_name] += len(flat_bpc)

            if np.any(ord_flat):
                sys_ord_bpc_sum[sys_name] += float(np.sum(flat_bpc[ord_flat]))
                sys_ord_toks[sys_name] += int(np.sum(ord_flat))
            if np.any(oov_flat):
                sys_oov_bpc_sum[sys_name] += float(np.sum(flat_bpc[oov_flat]))
                sys_oov_toks[sys_name] += int(np.sum(oov_flat))

            n_c = min(max_plot_chunks, bpc_mat.shape[0])
            chunk_means = bpc_mat[:n_c].mean(axis=1)
            sys_chunk_sum[sys_name][:n_c] += chunk_means
            sys_chunk_cnt[sys_name][:n_c] += 1

        # Article winner (lowest BPC among all 7 systems)
        winner = min(SYSTEM_NAMES, key=lambda s: art_bpcs[s])
        sys_wins_all7[winner] += 1
        for s in SYSTEM_NAMES:
            if s != "static_large" and art_bpcs[s] < art_bpcs["static_large"]:
                sys_beats_large[s] += 1

        per_article_records.append({
            "article": art,
            "bpcs": art_bpcs,
            "flat_StaticLarge": art_flat_arrays["static_large"],
            "flat_delta_kwta_bank": art_flat_arrays["delta_kwta_bank"],
            "flat_lora_bank": art_flat_arrays["lora_bank"],
        })

        if (art_idx + 1) % max(1, len(selected_test) // 6) == 0 or (art_idx + 1) == len(selected_test):
            print(
                f"  Article {art_idx + 1:2d}/{len(selected_test)} [{art.title[:34]:<34}] | "
                f"small={art_bpcs['small_frozen']:.3f} | large={art_bpcs['static_large']:.3f} | "
                f"0bp_kwta_bank={art_bpcs['delta_kwta_bank']:.3f} | lora_bank={art_bpcs['lora_bank']:.3f}"
            )

    # 7. Zero-Drift Guarantee Verification
    max_weight_drift = compute_max_weight_drift(small_core, frozen_fingerprint)
    assert max_weight_drift == 0.0, f"ERROR: weight drift detected in small_core: {max_weight_drift}"

    # 8. Compile Summary Metrics & Print Console Table
    overall_bpc = {s: sys_total_bpc_sum[s] / max(1, sys_total_toks[s]) for s in SYSTEM_NAMES}
    ord_bpc = {s: sys_ord_bpc_sum[s] / max(1, sys_ord_toks[s]) for s in SYSTEM_NAMES}
    oov_bpc = {s: sys_oov_bpc_sum[s] / max(1, sys_oov_toks[s]) for s in SYSTEM_NAMES}
    mean_ms = {s: float(np.mean(sys_ms_list[s])) for s in SYSTEM_NAMES}
    chunk_curves = {
        s: sys_chunk_sum[s] / np.maximum(1, sys_chunk_cnt[s])
        for s in SYSTEM_NAMES
    }

    print("\n" + "=" * 112)
    print(" FINAL 7-WAY WIKITEXT-2 RAW BENCHMARK TABLE (Strict Causality, 0 Future Leakage)")
    print("=" * 112)
    header = (
        f"{'System':<18} | {'Total BPC':>9} | {'Ord. BPC':>11} | "
        f"{'Novel(OOV)BPC':>13} | {'Time(ms/art)':>12} | "
        f"{'Wins (7-Way)':>13} | {'>StaticLarge':>12}"
    )
    print(header)
    print("-" * 112)
    for s in SYSTEM_NAMES:
        beat_str = "-" if s == "static_large" else f"{sys_beats_large[s]}/{len(selected_test)}"
        print(
            f"{s:<18} | {overall_bpc[s]:>9.4f} | {ord_bpc[s]:>11.4f} | "
            f"{oov_bpc[s]:>13.4f} | {mean_ms[s]:>12.2f} | "
            f"{sys_wins_all7[s]:>9d}/{len(selected_test):<3d} | {beat_str:>12}"
        )
    print("-" * 112)
    oov_ratio = 100.0 * sys_oov_toks["small_frozen"] / max(1, sys_total_toks["small_frozen"])
    print(
        f"Total Evaluated Target Bytes: {sys_total_toks['small_frozen']:,} "
        f"(Novel Facts / OOV Ratio: {oov_ratio:.2f}%) | "
        f"Frozen Core Weight Drift = {max_weight_drift:.6f}"
    )
    print("=" * 112)

    # 9. Save Ablation Plot (`results/wiki_ablation.png`)
    plot_path = results_dir / "wiki_ablation.png"
    save_ablation_plot(
        out_path=plot_path,
        chunk_curves=chunk_curves,
        ord_bpcs=ord_bpc,
        oov_bpcs=oov_bpc,
        max_plot_chunks=max_plot_chunks,
    )
    print(f"\n[Plot Saved] -> {plot_path}")

    # 10. Live Article X-Ray
    best_rec = max(
        per_article_records,
        key=lambda r: r["bpcs"]["static_large"] - 0.5 * (r["bpcs"]["delta_kwta_bank"] + r["bpcs"]["lora_bank"]),
    )
    xray_art: WikiArticle = best_rec["article"]
    bpcs_x = best_rec["bpcs"]

    print("\n" + "=" * 100)
    print(f" LIVE ARTICLE X-RAY: = {xray_art.title} = ({len(xray_art.raw_bytes):,} bytes)")
    print(
        f" Article BPC -> static_large: {bpcs_x['static_large']:.4f} | "
        f"small_frozen: {bpcs_x['small_frozen']:.4f} | "
        f"delta_kwta_bank (0-BP): {bpcs_x['delta_kwta_bank']:.4f} "
        f"({bpcs_x['delta_kwta_bank'] - bpcs_x['static_large']:+.4f}) | "
        f"lora_bank: {bpcs_x['lora_bank']:.4f} "
        f"({bpcs_x['lora_bank'] - bpcs_x['static_large']:+.4f})"
    )
    print("=" * 100)

    for label, flat_key in [
        ("delta_kwta_bank (0-Backprop k-WTA + External Memory)", "flat_delta_kwta_bank"),
        ("lora_bank (Backprop Ephemeral LoRA + External Memory)", "flat_lora_bank"),
    ]:
        top12 = top_gained_words_xray(
            article=xray_art,
            bpc_ref=best_rec["flat_StaticLarge"],
            bpc_adapt=best_rec[flat_key],
            top_n=12,
        )
        print(f"\n  [{label} vs static_large — Top 12 Words by Total Bit Gain]")
        print(
            f"  {'#':>2} | {'Word (ASCII)':<22} | {'Count':>5} | {'Type':<5} | "
            f"{'StaticLarge BPC':>15} | {'Adaptive BPC':>12} | {'Total Gain (bits)':>19}"
        )
        print("  " + "-" * 94)
        for rank_i, (w_str, cnt, is_oov, ref_b, adp_b, gain_bits) in enumerate(top12, start=1):
            tag = "OOV" if is_oov else "Freq"
            print(
                f"  {rank_i:>2} | {w_str[:22]:<22} | {cnt:>5d} | {tag:<5} | "
                f"{ref_b:>15.3f} | {adp_b:>12.3f} | {gain_bits:>+19.2f}"
            )


if __name__ == "__main__":
    main()
