"""
`ephemeral_memory` — Zero-backpropagation Rust/PyO3 + O(1) Ring-Buffer PyTorch
ephemeral memory engine for frozen LLMs.

Lazy imports (PEP 562): importing this package does not pull in torch or
the `ephemeral_rust` extension, so `ephemeral-serve --help` and the
stdlib HTTP server work before any GPU stack is touched. Attribute
access (`from ephemeral_memory import EphemeralSession`) loads the
heavy submodule on demand, exactly as before.
"""

import importlib as _importlib

__version__ = "0.3.0"

_LAZY = {
    "StandardBM25Retriever": ("bm25", "StandardBM25Retriever"),
    "EphemeralConfig": ("engine", "EphemeralConfig"),
    "EphemeralEngine": ("engine", "EphemeralEngine"),
    "DualLayerHookCapture": ("hooks", "DualLayerHookCapture"),
    "fingerprint_model": ("hooks", "fingerprint_model"),
    "infer_backbone_dims": ("hooks", "infer_backbone_dims"),
    "load_frozen_llm": ("hooks", "load_frozen_llm"),
    "setup_device": ("hooks", "setup_device"),
    "verify_zero_drift": ("hooks", "verify_zero_drift"),
    "EphemeralSession": ("session", "EphemeralSession"),
    "extract_final_answer": ("session", "extract_final_answer"),
    "format_chat_prompt": ("session", "format_chat_prompt"),
    "format_qa_prompt": ("session", "format_qa_prompt"),
    "normalize_qa_answer": ("session", "normalize_qa_answer"),
    "score_qa_prediction": ("session", "score_qa_prediction"),
    "EphemeralBackend": ("server", "EphemeralBackend"),
    "create_server": ("server", "create_server"),
    "serve_main": ("server", "serve_main"),
}

__all__ = [
    "DualLayerHookCapture",
    "EphemeralBackend",
    "EphemeralConfig",
    "EphemeralEngine",
    "EphemeralSession",
    "StandardBM25Retriever",
    "create_server",
    "extract_final_answer",
    "fingerprint_model",
    "format_chat_prompt",
    "format_qa_prompt",
    "infer_backbone_dims",
    "load_frozen_llm",
    "normalize_qa_answer",
    "score_qa_prediction",
    "serve_main",
    "setup_device",
    "verify_zero_drift",
]


def __getattr__(name):
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr = target
    module = _importlib.import_module(f".{module_name}", __name__)
    value = getattr(module, attr)
    globals()[name] = value
    return value


def __dir__():
    return sorted(__all__)
