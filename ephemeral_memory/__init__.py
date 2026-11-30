"""
`ephemeral_memory` — Zero-backpropagation Rust/PyO3 + O(1) Ring-Buffer PyTorch
ephemeral memory engine for frozen LLMs.
"""

from .bm25 import StandardBM25Retriever
from .engine import EphemeralConfig, EphemeralEngine
from .hooks import (
    DualLayerHookCapture,
    fingerprint_model,
    infer_backbone_dims,
    load_frozen_llm,
    setup_device,
    verify_zero_drift,
)
from .session import (
    EphemeralSession,
    extract_final_answer,
    format_chat_prompt,
    format_qa_prompt,
    normalize_qa_answer,
    score_qa_prediction,
)

__version__ = "0.3.0"

__all__ = [
    "DualLayerHookCapture",
    "EphemeralConfig",
    "EphemeralEngine",
    "EphemeralSession",
    "StandardBM25Retriever",
    "extract_final_answer",
    "fingerprint_model",
    "format_chat_prompt",
    "format_qa_prompt",
    "infer_backbone_dims",
    "load_frozen_llm",
    "normalize_qa_answer",
    "score_qa_prediction",
    "setup_device",
    "verify_zero_drift",
]
