"""
High-level plug-and-play `EphemeralSession` wrapper for Hugging Face CausalLMs.
"""

from __future__ import annotations

import math
import re
import string
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .engine import EphemeralConfig, EphemeralEngine
from .hooks import DualLayerHookCapture, infer_backbone_dims


def format_qa_prompt(tokenizer, context_text: str, question: str) -> str:
    """Format a structured 2-line QA prompt across chat-templated and base CausalLMs."""
    sys_msg = (
        "You are a precise technical and scientific reasoning assistant. "
        "Answer the question strictly based on the provided document using EXACTLY two lines:\n"
        "Reasoning: <one brief sentence showing the relevant facts and any calculation>\n"
        "Final Answer: <ONLY the exact answer (code, name, number, or yes/no), with no extra words>"
    )
    user_msg = f"Document:\n{context_text}\n\nQuestion: {question}"
    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]

    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            try:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                pass

    return (
        f"{sys_msg}\n\n"
        f"{user_msg}\n\n"
        f"Reasoning:"
    )


def extract_final_answer(raw_text: str) -> str:
    """Extract clean short answer from `Final Answer: ...` or fallback trailing line."""
    txt = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    m = re.search(r"final\s*answer\s*:\s*([^\n\r]+)", txt, flags=re.IGNORECASE)
    if m:
        ans = m.group(1).strip()
    else:
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        ans = lines[-1] if lines else txt
        ans = re.sub(r"^(answer|reasoning)\s*:\s*", "", ans, flags=re.IGNORECASE).strip()
    ans = ans.strip(" \"'`*.")
    return ans


def normalize_qa_answer(s: str) -> str:
    """Standard SQuAD / HotpotQA answer normalizer."""
    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation) - {"-", "."}
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower()))).strip(".")


def score_qa_prediction(pred: str, golds: Sequence[str]) -> Tuple[float, float]:
    """Compute Exact Match (EM) and token-level F1 against gold answer strings."""
    p_norm = normalize_qa_answer(pred)
    best_em, best_f1 = 0.0, 0.0
    for g in golds:
        g_norm = normalize_qa_answer(g)
        em = 1.0 if (p_norm == g_norm or (len(g_norm) >= 4 and g_norm in p_norm and len(p_norm) <= len(g_norm) + 8)) else 0.0
        p_toks = p_norm.split()
        g_toks = g_norm.split()
        if not p_toks or not g_toks:
            f1 = 1.0 if p_toks == g_toks else 0.0
        else:
            common: Dict[str, int] = {}
            for t in p_toks:
                if t in g_toks:
                    common[t] = min(p_toks.count(t), g_toks.count(t))
            c_cnt = sum(common.values())
            if c_cnt == 0:
                f1 = 0.0
            else:
                prec = c_cnt / len(p_toks)
                rec = c_cnt / len(g_toks)
                f1 = 2.0 * prec * rec / (prec + rec)
        best_em = max(best_em, em)
        best_f1 = max(best_f1, f1)
    return best_em, best_f1


def resolve_stop_token_ids(tokenizer) -> Tuple[int, ...]:
    """Collect model-specific end-of-sequence and end-of-turn token IDs."""
    ids: List[int] = []
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int):
        ids.append(eos_id)
    elif isinstance(eos_id, (list, tuple)):
        ids.extend(int(x) for x in eos_id if isinstance(x, int))

    for tok_str in ("<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|endoftext|>"):
        try:
            tid = tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", -1):
                ids.append(tid)
        except Exception:
            pass
    return tuple(dict.fromkeys(ids))


class EphemeralSession:
    """
    Zero-backpropagation ephemeral memory session attached to a frozen Hugging Face CausalLM.

    Example:
    ```python
    from ephemeral_memory import EphemeralSession, load_frozen_llm

    model, tokenizer = load_frozen_llm("Qwen/Qwen3-1.7B")
    with EphemeralSession(model, tokenizer) as mem:
        mem.ingest(long_document_text)
        ans = mem.answer("Which gasket part is mandated for KryoTech machinery?", kv_budget=384)
    ```
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        config: Optional[EphemeralConfig] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        d_model, vocab_size = infer_backbone_dims(model)
        self.engine = EphemeralEngine(
            d_model=d_model,
            vocab_size=vocab_size,
            device=self.device,
            cfg=config,
        )
        self.hook: Optional[DualLayerHookCapture] = DualLayerHookCapture(model)
        self._doc_ids: List[int] = []
        self._doc_text: str = ""
        self._stop_ids = resolve_stop_token_ids(tokenizer)

    def __enter__(self) -> "EphemeralSession":
        if self.hook is None:
            self.hook = DualLayerHookCapture(self.model)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Detach forward hooks and clear all ephemeral buffers."""
        if self.hook is not None:
            self.hook.remove()
            self.hook = None
        self.reset()

    def reset(self) -> None:
        """Reset all document-specific fast weights and episodic memory."""
        self.engine.reset()
        self._doc_ids.clear()
        self._doc_text = ""

    def _ensure_hook(self) -> DualLayerHookCapture:
        if self.hook is None:
            self.hook = DualLayerHookCapture(self.model)
        return self.hook

    @torch.no_grad()
    def calibrate_means(self, sample_text: str, max_tokens: int = 512) -> None:
        """Estimate zero-backprop feature centering means `(mu_mid, mu_final)` from unlabeled text."""
        hook = self._ensure_hook()
        ids = list(self.tokenizer(sample_text, add_special_tokens=False)["input_ids"])[:max_tokens]
        if len(ids) < 8:
            return
        t_gpu = torch.tensor(ids, device=self.device, dtype=torch.long).unsqueeze(0)
        _ = self.model(t_gpu, use_cache=False)
        assert hook.h_mid is not None and hook.h_final is not None
        self.engine.mu_mid = F.layer_norm(
            hook.h_mid[0].float(), (self.engine.d_model,)
        ).mean(dim=0, keepdim=True)
        self.engine.mu_final = hook.h_final[0].float().mean(dim=0, keepdim=True)

    @torch.no_grad()
    def ingest(
        self,
        document: Union[str, Sequence[int]],
        chunk_size: int = 256,
        span_len: int = 96,
        reset_first: bool = True,
    ) -> int:
        """
        Stream a document through the frozen LLM in chunks of `chunk_size` (with `use_cache=False`),
        populating `ActiveVocabKWTA` fast weights, the Rust O(1) Token-LCS index, and 2-hop spans.
        Returns total ingested tokens.
        """
        hook = self._ensure_hook()
        if reset_first:
            self.reset()

        if isinstance(document, str):
            doc_ids = list(self.tokenizer(document, add_special_tokens=False)["input_ids"])
            self._doc_text = (self._doc_text + "\n" + document).strip() if self._doc_text else document
        else:
            doc_ids = [int(t) for t in document]
            dec = self.tokenizer.decode(doc_ids, skip_special_tokens=True)
            self._doc_text = (self._doc_text + "\n" + dec).strip() if self._doc_text else dec

        self._doc_ids.extend(doc_ids)
        if len(doc_ids) < 2:
            return len(doc_ids)

        ids_np = np.asarray(doc_ids, dtype=np.int64)
        ids_gpu = torch.from_numpy(ids_np).to(device=self.device, dtype=torch.long)

        n_input = len(doc_ids) - 1
        n_full = n_input // chunk_size
        if n_full >= 2:
            batch_x = ids_gpu[: n_full * chunk_size].view(n_full, chunk_size)
            out_b = self.model(batch_x, use_cache=False)
            assert hook.h_mid is not None and hook.h_final is not None
            hm_b = hook.h_mid.clone()
            hf_b = hook.h_final.clone()
            logits_b = out_b.logits
            for b_i in range(n_full):
                s_i = b_i * chunk_size
                e_i = s_i + chunk_size
                self.engine.ingest_chunk(
                    logits_raw=logits_b[b_i],
                    h_mid=hm_b[b_i],
                    h_final=hf_b[b_i],
                    x_np=ids_np[s_i:e_i],
                    y_np=ids_np[s_i + 1 : e_i + 1],
                    span_len=span_len,
                )
            rem_start = n_full * chunk_size
        else:
            rem_start = 0

        for s_i in range(rem_start, n_input, chunk_size):
            e_i = min(s_i + chunk_size, n_input)
            if e_i - s_i < 2:
                continue
            out = self.model(ids_gpu[s_i:e_i].unsqueeze(0), use_cache=False)
            assert hook.h_mid is not None and hook.h_final is not None
            self.engine.ingest_chunk(
                logits_raw=out.logits[0],
                h_mid=hook.h_mid[0],
                h_final=hook.h_final[0],
                x_np=ids_np[s_i:e_i],
                y_np=ids_np[s_i + 1 : e_i + 1],
                span_len=span_len,
            )
        all_ingested_np = np.asarray(self._doc_ids[: self.engine.n_sem_past], dtype=np.int64)
        self.engine.rebuild_episodic_spans(all_ingested_np, span_len=span_len)
        return len(doc_ids)

    @torch.no_grad()
    def answer(
        self,
        question: str,
        kv_budget: Optional[int] = 384,
        max_new_tokens: int = 96,
        top_m_spans: int = 3,
        enable_logit_fusion: bool = True,
        return_context: bool = False,
    ) -> Union[str, Tuple[str, str]]:
        """
        Answer a question over the ingested document using:
        - Frozen-key 2-Hop episodic retrieval when `kv_budget` is set (bounded KV cache), or
          full ingested context when `kv_budget=None`.
        - Entropy + Gini safety-gated token probability fusion during greedy generation.
        """
        hook = self._ensure_hook()
        if not self._doc_ids:
            raise RuntimeError("No document ingested. Call `session.ingest(text)` before `session.answer(...)`.")

        if kv_budget is None or len(self._doc_ids) <= kv_budget:
            ctx_str = self._doc_text
            allowed_set = None
        else:
            q_raw_ids = list(self.tokenizer(question, add_special_tokens=False)["input_ids"])
            q_gpu = torch.tensor(q_raw_ids, device=self.device, dtype=torch.long)
            _ = self.model(q_gpu.unsqueeze(0), use_cache=False)
            assert hook.h_mid is not None and hook.h_final is not None
            ks_q, _ = self.engine.encode_dual_states(hook.h_mid[0], hook.h_final[0])
            ranked_spans = self.engine.retrieve_two_hop_spans(ks_q, q_raw_ids, top_m=top_m_spans)
            ret_budget = max(min(max(128, kv_budget - 32), 240), (kv_budget * 3) // 4)
            kept_pairs: List[Tuple[int, List[int]]] = []
            used_toks = 0
            for sp_idx, sp in ranked_spans:
                avail = ret_budget - used_toks
                if avail >= 36 or len(kept_pairs) < 2:
                    take = sp[: max(48, avail)] if len(kept_pairs) >= 2 else sp
                    kept_pairs.append((sp_idx, take))
                    used_toks += len(take)
                if used_toks >= ret_budget and len(kept_pairs) >= top_m_spans:
                    break
            kept_pairs.sort(key=lambda item: item[0])
            rec_txt = "\n---\n".join(
                self.tokenizer.decode(sp, skip_special_tokens=True) for _, sp in kept_pairs
            )
            rec_ids = self.tokenizer(rec_txt, add_special_tokens=False)["input_ids"][:ret_budget]
            rem = max(48, kv_budget - len(rec_ids))
            tail_ids = self._doc_ids[-rem:]
            allowed_set = set(rec_ids) | set(tail_ids)
            ctx_str = (
                self.tokenizer.decode(rec_ids, skip_special_tokens=True)
                + "\n...\n"
                + self.tokenizer.decode(tail_ids, skip_special_tokens=True)
            )

        prompt_str = format_qa_prompt(self.tokenizer, ctx_str, question)
        prompt_ids = torch.tensor(
            self.tokenizer(prompt_str, add_special_tokens=False)["input_ids"],
            device=self.device,
            dtype=torch.long,
        ).unsqueeze(0)

        pred = self.generate_from_prompt_ids(
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            enable_logit_fusion=enable_logit_fusion,
            allowed_token_set=allowed_set,
        )
        if return_context:
            return pred, ctx_str
        return pred

    @torch.no_grad()
    def generate_from_prompt_ids(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 96,
        enable_logit_fusion: bool = True,
        allowed_token_set: Optional[set] = None,
    ) -> str:
        """Greedy decoding with optional Entropy + Gini safety-gated ephemeral logit fusion."""
        hook = self._ensure_hook()
        out = self.model(prompt_ids, use_cache=True)
        past_kv = out.past_key_values
        next_logits = out.logits[0, -1:, :].float()

        generated: List[int] = []
        in_final_ans = False

        for _ in range(max_new_tokens):
            if enable_logit_fusion:
                assert hook.h_mid is not None and hook.h_final is not None
                _, st_step = self.engine.encode_dual_states(
                    hook.h_mid[0, -1:, :], hook.h_final[0, -1:, :]
                )
                probs = self.engine.decode_step_probs(
                    next_logits,
                    st_step,
                    generated,
                    in_final_answer=in_final_ans,
                    stop_ids=self._stop_ids,
                    allowed_token_set=allowed_token_set,
                )
                tok_id = int(torch.argmax(probs[0]).item())
            else:
                tok_id = int(torch.argmax(next_logits[0]).item())

            if tok_id in self._stop_ids:
                break
            generated.append(tok_id)

            dec_so_far = self.tokenizer.decode(generated, skip_special_tokens=True)
            if not in_final_ans and re.search(r"final\s*answer\s*:", dec_so_far, flags=re.IGNORECASE):
                in_final_ans = True
            m_fa = re.search(r"final\s*answer\s*:\s*([^\n]+)\n", dec_so_far, flags=re.IGNORECASE)
            if m_fa and len(m_fa.group(1).strip()) >= 1:
                break

            last_tok = torch.tensor([tok_id], device=prompt_ids.device, dtype=torch.long)
            out = self.model(last_tok.unsqueeze(0), past_key_values=past_kv, use_cache=True)
            past_kv = out.past_key_values
            next_logits = out.logits[0, -1:, :].float()

        return extract_final_answer(self.tokenizer.decode(generated, skip_special_tokens=True))

    @torch.no_grad()
    def eval_perplexity(
        self,
        document: Union[str, np.ndarray, Sequence[int]],
        window_len: int = 256,
        stride: int = 128,
        use_ephemeral: bool = True,
        batched: bool = False,
    ) -> Dict[str, float]:
        """
        Evaluate strictly causal sliding-window perplexity on `document` with or without
        ephemeral memory adaptation. Resets ephemeral state before and after evaluation.
        """
        hook = self._ensure_hook()
        if isinstance(document, str):
            ids_np = np.asarray(
                self.tokenizer(document, add_special_tokens=False)["input_ids"], dtype=np.int64
            )
        elif isinstance(document, np.ndarray):
            ids_np = np.ascontiguousarray(document, dtype=np.int64)
        else:
            ids_np = np.asarray(list(document), dtype=np.int64)

        n_chunks = (len(ids_np) - 1) // stride
        if n_chunks < 1:
            raise ValueError(f"Document has {len(ids_np)} tokens; need at least {stride + 1}.")

        n_eval = n_chunks * stride
        ids_gpu = torch.from_numpy(ids_np[: n_eval + 1]).to(device=self.device, dtype=torch.long)
        x_seq = ids_gpu[:-1]
        y_seq = ids_gpu[1:]

        self.engine.reset()
        self.engine.rust_cpu_time_ms = 0.0
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        nll_vec = np.empty(n_eval, dtype=np.float32)

        if not batched or n_chunks == 1:
            for c_i in range(n_chunks):
                ps, pe = c_i * stride, (c_i + 1) * stride
                win_s = max(0, pe - window_len)
                v_len = pe - ps
                out = self.model(x_seq[win_s:pe].unsqueeze(0), use_cache=False)
                lw = out.logits[0, -v_len:, :]
                if not use_ephemeral:
                    nll_vec[ps:pe] = (
                        F.cross_entropy(lw.float(), y_seq[ps:pe], reduction="none").cpu().numpy()
                    )
                else:
                    assert hook.h_mid is not None and hook.h_final is not None
                    nll_vec[ps:pe] = self.engine.step_chunk_nll_and_update(
                        lw,
                        hook.h_mid[0, -v_len:, :],
                        hook.h_final[0, -v_len:, :],
                        ids_np[ps:pe],
                        ids_np[ps + 1 : pe + 1],
                        x_seq[ps:pe],
                        y_seq[ps:pe],
                    )
        else:
            out0 = self.model(x_seq[:stride].unsqueeze(0), use_cache=False)
            if not use_ephemeral:
                nll_vec[:stride] = (
                    F.cross_entropy(out0.logits[0].float(), y_seq[:stride], reduction="none")
                    .cpu()
                    .numpy()
                )
            else:
                assert hook.h_mid is not None and hook.h_final is not None
                nll_vec[:stride] = self.engine.step_chunk_nll_and_update(
                    out0.logits[0],
                    hook.h_mid[0],
                    hook.h_final[0],
                    ids_np[:stride],
                    ids_np[1 : stride + 1],
                    x_seq[:stride],
                    y_seq[:stride],
                )

            win_batch = torch.stack(
                [
                    x_seq[max(0, (c_i + 1) * stride - window_len) : (c_i + 1) * stride]
                    for c_i in range(1, n_chunks)
                ],
                dim=0,
            )
            out_b = self.model(win_batch, use_cache=False)
            logits_b = out_b.logits[:, -stride:, :]
            if not use_ephemeral:
                yb = y_seq[stride:n_eval].view(n_chunks - 1, stride)
                nll_vec[stride:n_eval] = (
                    F.cross_entropy(
                        logits_b.reshape(-1, logits_b.shape[-1]).float(),
                        yb.reshape(-1),
                        reduction="none",
                    )
                    .cpu()
                    .numpy()
                )
            else:
                assert hook.h_mid is not None and hook.h_final is not None
                hm_b = hook.h_mid[:, -stride:, :].clone()
                hf_b = hook.h_final[:, -stride:, :].clone()
                for b_idx in range(n_chunks - 1):
                    c_i = b_idx + 1
                    ps, pe = c_i * stride, (c_i + 1) * stride
                    nll_vec[ps:pe] = self.engine.step_chunk_nll_and_update(
                        logits_b[b_idx],
                        hm_b[b_idx],
                        hf_b[b_idx],
                        ids_np[ps:pe],
                        ids_np[ps + 1 : pe + 1],
                        x_seq[ps:pe],
                        y_seq[ps:pe],
                    )

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rust_ms = self.engine.rust_cpu_time_ms
        self.engine.reset()

        mean_nll = float(np.mean(nll_vec))
        return {
            "ppl": math.exp(mean_nll),
            "nll": mean_nll,
            "tokens": int(n_eval),
            "latency_ms": elapsed_ms,
            "rust_cpu_ms": rust_ms,
        }
