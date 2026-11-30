"""
Hardware setup, zero-drift parameter fingerprinting, and architecture-agnostic
dual-layer forward hooks for Hugging Face CausalLMs.
"""

from __future__ import annotations

import os
import warnings
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore", message=".*past_key_values.*", category=FutureWarning)
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers.*")

IS_ROCM = getattr(torch.version, "hip", None) is not None


def setup_device() -> Tuple[torch.device, torch.dtype, str]:
    """Configure CUDA/ROCm or CPU backend and return `(device, dtype, summary_str)`."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if torch.cuda.is_available():
        device = torch.device("cuda")
        if IS_ROCM:
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return device, dtype, f"{torch.cuda.get_device_name(0)} (dtype={dtype})"
    return torch.device("cpu"), torch.float32, "CPU (float32)"


def load_frozen_llm(
    model_id: str,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> Tuple[nn.Module, object]:
    """Load a Hugging Face CausalLM and tokenizer with all parameters strictly frozen."""
    if device is None or dtype is None:
        dev_auto, dtype_auto, _ = setup_device()
        device = device or dev_auto
        dtype = dtype or dtype_auto

    attn_impl = "eager" if IS_ROCM else "sdpa"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        attn_implementation=attn_impl,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tokenizer


@torch.no_grad()
def fingerprint_model(model: nn.Module) -> Dict[str, Tuple[float, float, int]]:
    """Record exact float64 sum, max-abs, and numel for every parameter without cloning VRAM."""
    fp: Dict[str, Tuple[float, float, int]] = {}
    for name, param in model.named_parameters():
        p_f64 = param.detach().double()
        fp[name] = (
            float(p_f64.sum().item()),
            float(p_f64.abs().max().item()),
            param.numel(),
        )
    return fp


@torch.no_grad()
def verify_zero_drift(
    model: nn.Module,
    ref_fp: Dict[str, Tuple[float, float, int]],
) -> float:
    """Verify `requires_grad=False` and return maximum float64 parameter drift (`0.0` invariant)."""
    max_drift = 0.0
    for name, param in model.named_parameters():
        if param.requires_grad:
            raise AssertionError(f"Parameter is not frozen: {name}")
        p_f64 = param.detach().double()
        ref_sum, ref_max, ref_n = ref_fp[name]
        if param.numel() != ref_n:
            raise AssertionError(f"Shape mismatch on parameter: {name}")
        d_sum = abs(float(p_f64.sum().item()) - ref_sum)
        d_max = abs(float(p_f64.abs().max().item()) - ref_max)
        max_drift = max(max_drift, d_sum, d_max)
    return max_drift


def infer_backbone_dims(hf_model: nn.Module) -> Tuple[int, int]:
    """Infer `(d_model, logit_vocab_size)` across Qwen, Llama, Gemma, Mistral, SmolLM, GPT-NeoX, GPT-2."""
    cfg = hf_model.config
    d_model = getattr(cfg, "hidden_size", None) or getattr(cfg, "n_embd", None)
    if d_model is None and hasattr(cfg, "text_config"):
        d_model = getattr(cfg.text_config, "hidden_size", None)
    if d_model is None:
        raise ValueError(f"Could not infer hidden_size from {type(cfg).__name__}")

    out_emb = hf_model.get_output_embeddings()
    if out_emb is not None and hasattr(out_emb, "weight"):
        vocab_size = int(out_emb.weight.shape[0])
    else:
        vocab_size = int(getattr(cfg, "vocab_size"))
    return int(d_model), int(vocab_size)


def _locate_layers_and_norm(hf_model: nn.Module) -> Tuple[nn.ModuleList, nn.Module]:
    """Locate transformer decoder blocks and final norm across Hugging Face CausalLM families."""
    # Llama / Qwen2 / Qwen3 / Mistral / Gemma / SmolLM2 / Phi3
    if hasattr(hf_model, "model"):
        inner = hf_model.model
        if hasattr(inner, "layers") and hasattr(inner, "norm"):
            return inner.layers, inner.norm
        if hasattr(inner, "decoder") and hasattr(inner.decoder, "layers"):
            dec = inner.decoder
            norm = getattr(dec, "final_layer_norm", None) or getattr(dec, "layer_norm", None)
            if norm is not None:
                return dec.layers, norm

    # GPT-NeoX / Pythia
    if hasattr(hf_model, "gpt_neox"):
        nx = hf_model.gpt_neox
        if hasattr(nx, "layers") and hasattr(nx, "final_layer_norm"):
            return nx.layers, nx.final_layer_norm

    # GPT-2 / StarCoder
    if hasattr(hf_model, "transformer"):
        tr = hf_model.transformer
        if hasattr(tr, "h") and hasattr(tr, "ln_f"):
            return tr.h, tr.ln_f

    raise ValueError(
        f"Unsupported model backbone structure for {type(hf_model).__name__}. "
        "Expected `.model.(layers, norm)`, `.gpt_neox.(layers, final_layer_norm)`, or `.transformer.(h, ln_f)`."
    )


class DualLayerHookCapture:
    """
    Lightweight forward hook capturing ONLY the middle transformer block (`layers[L // 2]`)
    and the final pre-logit normalization output, avoiding `output_hidden_states=True`
    memory overhead across 28+ layers.
    """

    def __init__(self, hf_model: nn.Module):
        self.h_mid: Optional[torch.Tensor] = None
        self.h_final: Optional[torch.Tensor] = None
        layers, final_norm = _locate_layers_and_norm(hf_model)
        mid_idx = len(layers) // 2
        self._h1 = layers[mid_idx].register_forward_hook(self._capture_mid)
        self._h2 = final_norm.register_forward_hook(self._capture_final)

    def _capture_mid(self, module, inputs, output):
        out = output[0] if isinstance(output, tuple) else output
        self.h_mid = out.detach()

    def _capture_final(self, module, inputs, output):
        out = output[0] if isinstance(output, tuple) else output
        self.h_final = out.detach()

    def remove(self) -> None:
        self._h1.remove()
        self._h2.remove()
        self.h_mid = None
        self.h_final = None
