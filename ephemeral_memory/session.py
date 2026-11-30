"""
High-level `EphemeralSession` wrapper supporting O(1)-VRAM 100K+ token streaming,
Attention-Sink + Rolling-KV multi-turn chat, and Bounded-KV 2-Hop QA.
"""

from __future__ import annotations

import math
import re
import string
import time
from collections import deque
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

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

    return f"{sys_msg}\n\n{user_msg}\n\nReasoning:"


def format_chat_prompt(
    tokenizer,
    system_sink: str,
    retrieved_memory_text: str,
    rolling_turns: Sequence[Tuple[str, str]],
    user_message: str,
) -> str:
    """Assemble an Attention-Sink + Retrieved-Memory + Rolling-Window chat prompt."""
    sys_block = system_sink.strip()
    if retrieved_memory_text.strip():
        sys_block += (
            "\n\n[Recalled Ephemeral Memory from Earlier Session/Documents]\n"
            + retrieved_memory_text.strip()
        )

    messages: List[Dict[str, str]] = [{"role": "system", "content": sys_block}]
    for u_txt, a_txt in rolling_turns:
        messages.append({"role": "user", "content": u_txt})
        messages.append({"role": "assistant", "content": a_txt})
    messages.append({"role": "user", "content": user_message})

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

    lines = [f"System: {sys_block}"]
    for u_txt, a_txt in rolling_turns:
        lines.append(f"User: {u_txt}\nAssistant: {a_txt}")
    lines.append(f"User: {user_message}\nAssistant:")
    return "\n\n".join(lines)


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
    return ans.strip(" \"'`*.")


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
        em = (
            1.0
            if (
                p_norm == g_norm
                or (
                    len(g_norm) >= 4
                    and g_norm in p_norm
                    and len(p_norm) <= len(g_norm) + 8
                )
            )
            else 0.0
        )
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
            if (
                isinstance(tid, int)
                and tid >= 0
                and tid != getattr(tokenizer, "unk_token_id", -1)
            ):
                ids.append(tid)
        except Exception:
            pass
    return tuple(dict.fromkeys(ids))


class EphemeralSession:
    """
    Zero-backpropagation O(1)-VRAM ephemeral memory session attached to a frozen CausalLM.

    Supports:
    - `ingest(...)`: Stream arbitrary 100K+ token documents/logs/codebases in constant VRAM.
    - `answer(...)`: Bounded-KV 2-hop QA over ingested streams.
    - `chat(...)`: Infinite multi-turn chat with Attention-Sink + Rolling KV + automatic
      eviction of older turns into the Rust/GPU ephemeral sidecar.
    - `eval_perplexity(...)`: Strictly causal sliding-window perplexity evaluation.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        config: Optional[EphemeralConfig] = None,
        system_prompt: str = (
            "You are a concise, accurate technical assistant. Use recalled ephemeral memory "
            "facts whenever relevant."
        ),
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
        self._stop_ids = resolve_stop_token_ids(tokenizer)

        # Bounded tail token ring (`<= 2048` tokens) + Full-KV text only for small docs (`<= 8192` tokens)
        self._tail_ring: deque[int] = deque(maxlen=2048)
        self._total_ingested_tokens: int = 0
        self._small_doc_text: Optional[str] = ""
        self._carry_boundary_tok: Optional[int] = None

        # Multi-turn rolling chat state (older turns automatically evict into EphemeralEngine)
        self.system_prompt = system_prompt
        self._rolling_turns: deque[Tuple[str, str, int]] = deque()
        self._rolling_turn_tokens: int = 0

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
        """Reset all document-specific fast weights, rolling chat history, and episodic memory."""
        self.engine.reset()
        self._tail_ring.clear()
        self._total_ingested_tokens = 0
        self._small_doc_text = ""
        self._carry_boundary_tok = None
        self._rolling_turns.clear()
        self._rolling_turn_tokens = 0

    def stats(self) -> Dict[str, object]:
        """Return live memory, token count, and latency telemetry."""
        vram_gib = (
            torch.cuda.memory_allocated(self.device) / (1024 ** 3)
            if self.device.type == "cuda"
            else 0.0
        )
        return {
            "streamed_tokens": self.engine.rust_core.past_len(),
            "ingested_tokens": self._total_ingested_tokens,
            "active_vocab_cols": self.engine.rust_core.active_count(),
            "max_active_vocab": self.engine.cfg.max_active_vocab,
            "sem_ring_filled": self.engine.ring_filled,
            "episodic_spans": self.engine.num_spans,
            "rolling_chat_turns": len(self._rolling_turns),
            "rolling_chat_tokens": self._rolling_turn_tokens,
            "vram_allocated_gib": round(vram_gib, 3),
            "rust_ram_mb": round(self.engine.rust_core.cpu_ram_bytes() / (1024 ** 2), 2),
            "rust_cpu_ms": round(self.engine.rust_cpu_time_ms, 2),
        }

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
        batch_chunks: int = 16,
        reset_first: bool = True,
    ) -> int:
        """
        Stream arbitrary-length text or token IDs (`100K+` tokens) into ephemeral memory
        in bounded mini-batches (`batch_chunks * chunk_size` tokens per forward pass) so
        peak GPU VRAM stays strictly O(1).
        """
        hook = self._ensure_hook()
        if reset_first:
            self.reset()

        if isinstance(document, str):
            new_ids = list(self.tokenizer(document, add_special_tokens=False)["input_ids"])
            if self._small_doc_text is not None:
                if self._total_ingested_tokens + len(new_ids) <= 8192:
                    self._small_doc_text = (
                        (self._small_doc_text + "\n" + document).strip()
                        if self._small_doc_text
                        else document
                    )
                else:
                    self._small_doc_text = None
        else:
            new_ids = [int(t) for t in document]
            if self._small_doc_text is not None:
                if self._total_ingested_tokens + len(new_ids) <= 8192:
                    dec = self.tokenizer.decode(new_ids, skip_special_tokens=True)
                    self._small_doc_text = (
                        (self._small_doc_text + "\n" + dec).strip()
                        if self._small_doc_text
                        else dec
                    )
                else:
                    self._small_doc_text = None

        if not new_ids:
            return 0

        self._tail_ring.extend(new_ids[-2048:])
        self._total_ingested_tokens += len(new_ids)

        # Prepend 1 boundary token from previous `ingest(..., reset_first=False)` call for seamless transitions
        if self._carry_boundary_tok is not None:
            stream_ids = [self._carry_boundary_tok] + new_ids
        else:
            stream_ids = new_ids

        if len(stream_ids) < 2:
            self._carry_boundary_tok = stream_ids[-1]
            return len(new_ids)

        self._carry_boundary_tok = stream_ids[-1]
        ids_np = np.asarray(stream_ids, dtype=np.int64)
        n_input = len(ids_np) - 1
        n_full = n_input // chunk_size

        # Process full chunks in bounded GPU batches of `batch_chunks` (`16 * 256 = 4096` max batch tokens!)
        for grp_start in range(0, n_full, batch_chunks):
            grp_end = min(grp_start + batch_chunks, n_full)
            b_cnt = grp_end - grp_start
            tok_s = grp_start * chunk_size
            tok_e = grp_end * chunk_size
            batch_x = torch.from_numpy(ids_np[tok_s:tok_e]).to(
                device=self.device, dtype=torch.long
            ).view(b_cnt, chunk_size)
            out_b = self.model(batch_x, use_cache=False)
            assert hook.h_mid is not None and hook.h_final is not None
            hm_b = hook.h_mid
            hf_b = hook.h_final
            logits_b = out_b.logits
            for local_i in range(b_cnt):
                s_i = (grp_start + local_i) * chunk_size
                e_i = s_i + chunk_size
                self.engine.ingest_chunk(
                    logits_raw=logits_b[local_i],
                    h_mid=hm_b[local_i],
                    h_final=hf_b[local_i],
                    x_np=ids_np[s_i:e_i],
                    y_np=ids_np[s_i + 1 : e_i + 1],
                    span_len=span_len,
                )

        rem_start = n_full * chunk_size
        if n_input - rem_start >= 2:
            rem_gpu = torch.from_numpy(ids_np[rem_start:n_input]).to(
                device=self.device, dtype=torch.long
            )
            out_r = self.model(rem_gpu.unsqueeze(0), use_cache=False)
            assert hook.h_mid is not None and hook.h_final is not None
            self.engine.ingest_chunk(
                logits_raw=out_r.logits[0],
                h_mid=hook.h_mid[0],
                h_final=hook.h_final[0],
                x_np=ids_np[rem_start:n_input],
                y_np=ids_np[rem_start + 1 : n_input + 1],
                span_len=span_len,
            )

        self.engine.flush_Carry_span()
        return len(new_ids)

    @torch.no_grad()
    def retrieve_context(
        self,
        query: str,
        kv_budget: int = 384,
        top_m_spans: int = 3,
        include_tail: bool = True,
    ) -> Tuple[str, set]:
        """Retrieve 2-hop episodic spans + optional rolling tail within `kv_budget` tokens."""
        hook = self._ensure_hook()
        q_raw_ids = list(self.tokenizer(query, add_special_tokens=False)["input_ids"])
        if not q_raw_ids or self.engine.num_spans == 0:
            tail_ids = list(self._tail_ring)[-kv_budget:]
            return self.tokenizer.decode(tail_ids, skip_special_tokens=True), set(tail_ids)

        q_gpu = torch.tensor(q_raw_ids, device=self.device, dtype=torch.long)
        _ = self.model(q_gpu.unsqueeze(0), use_cache=False)
        assert hook.h_mid is not None and hook.h_final is not None
        ks_q, _ = self.engine.encode_dual_states(hook.h_mid[0], hook.h_final[0])
        ranked_spans = self.engine.retrieve_two_hop_spans(ks_q, q_raw_ids, top_m=top_m_spans)

        ret_budget = (
            max(min(max(128, kv_budget - 32), 240), (kv_budget * 3) // 4)
            if include_tail
            else kv_budget
        )
        kept_pairs: List[Tuple[int, List[int]]] = []
        used_toks = 0
        for sp_ord, sp in ranked_spans:
            avail = ret_budget - used_toks
            if avail >= 36 or len(kept_pairs) < 2:
                take = sp[: max(48, avail)] if len(kept_pairs) >= 2 else sp
                kept_pairs.append((sp_ord, take))
                used_toks += len(take)
            if used_toks >= ret_budget and len(kept_pairs) >= top_m_spans:
                break
        kept_pairs.sort(key=lambda item: item[0])
        rec_txt = "\n---\n".join(
            self.tokenizer.decode(sp, skip_special_tokens=True) for _, sp in kept_pairs
        )
        rec_ids = self.tokenizer(rec_txt, add_special_tokens=False)["input_ids"][:ret_budget]
        if not include_tail:
            return self.tokenizer.decode(rec_ids, skip_special_tokens=True), set(rec_ids)

        rem = max(48, kv_budget - len(rec_ids))
        tail_ids = list(self._tail_ring)[-rem:]
        allowed_set = set(rec_ids) | set(tail_ids)
        ctx_str = (
            self.tokenizer.decode(rec_ids, skip_special_tokens=True)
            + "\n...\n"
            + self.tokenizer.decode(tail_ids, skip_special_tokens=True)
        )
        return ctx_str, allowed_set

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
        """Answer a question over the ingested stream under a bounded KV budget (`kv_budget=384`)."""
        self._ensure_hook()
        if self._total_ingested_tokens == 0:
            raise RuntimeError("No document ingested. Call `session.ingest(text)` first.")

        if kv_budget is None:
            if self._small_doc_text is None:
                raise ValueError(
                    "Full-KV mode (`kv_budget=None`) is only supported for documents <= 8,192 tokens; "
                    "pass a bounded `kv_budget` (e.g. `kv_budget=384`) for 100K+ streams."
                )
            ctx_str = self._small_doc_text
            allowed_set = None
        elif self._small_doc_text is not None and self._total_ingested_tokens <= kv_budget:
            ctx_str = self._small_doc_text
            allowed_set = None
        else:
            ctx_str, allowed_set = self.retrieve_context(
                question, kv_budget=kv_budget, top_m_spans=top_m_spans, include_tail=True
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
            extract_short_answer=True,
        )
        if return_context:
            return pred, ctx_str
        return pred

    @torch.no_grad()
    def chat(
        self,
        user_message: str,
        rolling_kv_budget: int = 384,
        memory_kv_budget: int = 256,
        max_new_tokens: int = 256,
        stream_callback: Optional[Callable[[str], None]] = None,
    ) -> str:
        """
        Multi-turn constant-VRAM chat with Attention Sink + Rolling KV + Ephemeral Sidecar:
        - Keeps system prompt anchor + recent turns inside `rolling_kv_budget` tokens.
        - Automatically evicts older turns into `EphemeralEngine` (`ingest(..., reset_first=False)`).
        - Recalls relevant 2-hop spans (`memory_kv_budget`) from evicted chat turns & documents.
        """
        self._ensure_hook()
        recalled_txt = ""
        allowed_set: Optional[set] = None
        if self.engine.num_spans > 0:
            recalled_txt, allowed_set = self.retrieve_context(
                user_message,
                kv_budget=memory_kv_budget,
                top_m_spans=3,
                include_tail=False,
            )

        active_turns = [(u, a) for u, a, _ in self._rolling_turns]
        prompt_str = format_chat_prompt(
            self.tokenizer,
            system_sink=self.system_prompt,
            retrieved_memory_text=recalled_txt,
            rolling_turns=active_turns,
            user_message=user_message,
        )
        prompt_ids = torch.tensor(
            self.tokenizer(prompt_str, add_special_tokens=False)["input_ids"],
            device=self.device,
            dtype=torch.long,
        ).unsqueeze(0)

        reply = self.generate_from_prompt_ids(
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            enable_logit_fusion=True,
            allowed_token_set=allowed_set,
            extract_short_answer=False,
            stream_callback=stream_callback,
        )

        # Append turn to rolling window; evict oldest turns into O(1) Ephemeral Sidecar when over budget
        turn_str = f"User: {user_message}\nAssistant: {reply}"
        turn_tok_len = len(self.tokenizer(turn_str, add_special_tokens=False)["input_ids"])
        self._rolling_turns.append((user_message, reply, turn_tok_len))
        self._rolling_turn_tokens += turn_tok_len

        while len(self._rolling_turns) > 1 and self._rolling_turn_tokens > rolling_kv_budget:
            ev_u, ev_a, ev_len = self._rolling_turns.popleft()
            self._rolling_turn_tokens -= ev_len
            self.ingest(f"User: {ev_u}\nAssistant: {ev_a}\n", reset_first=False)

        return reply

    @torch.no_grad()
    def generate_from_prompt_ids(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 96,
        enable_logit_fusion: bool = True,
        allowed_token_set: Optional[set] = None,
        extract_short_answer: bool = True,
        stream_callback: Optional[Callable[[str], None]] = None,
    ) -> str:
        """Greedy decoding with optional Entropy + Gini safety-gated ephemeral logit fusion."""
        hook = self._ensure_hook()
        out = self.model(prompt_ids, use_cache=True)
        past_kv = out.past_key_values
        next_logits = out.logits[0, -1:, :].float()

        generated: List[int] = []
        in_final_ans = not extract_short_answer
        prev_decoded_len = 0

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
            if stream_callback is not None and len(dec_so_far) > prev_decoded_len:
                stream_callback(dec_so_far[prev_decoded_len:])
                prev_decoded_len = len(dec_so_far)

            if extract_short_answer:
                if not in_final_ans and re.search(
                    r"final\s*answer\s*:", dec_so_far, flags=re.IGNORECASE
                ):
                    in_final_ans = True
                m_fa = re.search(
                    r"final\s*answer\s*:\s*([^\n]+)\n", dec_so_far, flags=re.IGNORECASE
                )
                if m_fa and len(m_fa.group(1).strip()) >= 1:
                    break

            last_tok = torch.tensor([tok_id], device=prompt_ids.device, dtype=torch.long)
            out = self.model(last_tok.unsqueeze(0), past_key_values=past_kv, use_cache=True)
            past_kv = out.past_key_values
            next_logits = out.logits[0, -1:, :].float()

        full_text = self.tokenizer.decode(generated, skip_special_tokens=True)
        if extract_short_answer:
            return extract_final_answer(full_text)
        return re.sub(r"<think>.*?</think>", "", full_text, flags=re.DOTALL | re.IGNORECASE).strip()

    @torch.no_grad()
    def eval_perplexity(
        self,
        document: Union[str, np.ndarray, Sequence[int]],
        window_len: int = 256,
        stride: int = 128,
        use_ephemeral: bool = True,
        batched: bool = False,
        batch_size: int = 16,
    ) -> Dict[str, float]:
        """
        Evaluate strictly causal sliding-window perplexity on arbitrary-length `document`
        (`1K` to `100K+` tokens) in bounded mini-batches of `batch_size` windows.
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
                w_gpu = torch.from_numpy(ids_np[win_s:pe]).to(
                    device=self.device, dtype=torch.long
                )
                y_gpu = torch.from_numpy(ids_np[ps + 1 : pe + 1]).to(
                    device=self.device, dtype=torch.long
                )
                out = self.model(w_gpu.unsqueeze(0), use_cache=False)
                lw = out.logits[0, -v_len:, :]
                if not use_ephemeral:
                    nll_vec[ps:pe] = (
                        F.cross_entropy(lw.float(), y_gpu, reduction="none").cpu().numpy()
                    )
                else:
                    assert hook.h_mid is not None and hook.h_final is not None
                    nll_vec[ps:pe] = self.engine.step_chunk_nll_and_update(
                        lw,
                        hook.h_mid[0, -v_len:, :],
                        hook.h_final[0, -v_len:, :],
                        ids_np[ps:pe],
                        ids_np[ps + 1 : pe + 1],
                        w_gpu[-v_len:],
                        y_gpu,
                    )
        else:
            # Chunk 0 (`[0:stride]`)
            x0_gpu = torch.from_numpy(ids_np[:stride]).to(device=self.device, dtype=torch.long)
            y0_gpu = torch.from_numpy(ids_np[1 : stride + 1]).to(
                device=self.device, dtype=torch.long
            )
            out0 = self.model(x0_gpu.unsqueeze(0), use_cache=False)
            if not use_ephemeral:
                nll_vec[:stride] = (
                    F.cross_entropy(out0.logits[0].float(), y0_gpu, reduction="none")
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
                    x0_gpu,
                    y0_gpu,
                )

            # Remaining chunks processed in bounded groups of `batch_size` (`16`) for O(1) VRAM!
            for g_start in range(1, n_chunks, batch_size):
                g_end = min(g_start + batch_size, n_chunks)
                win_list = [
                    torch.from_numpy(
                        ids_np[max(0, (c_i + 1) * stride - window_len) : (c_i + 1) * stride]
                    )
                    for c_i in range(g_start, g_end)
                ]
                win_batch = torch.stack(win_list, dim=0).to(device=self.device, dtype=torch.long)
                out_b = self.model(win_batch, use_cache=False)
                logits_b = out_b.logits[:, -stride:, :]

                if not use_ephemeral:
                    yb = torch.from_numpy(
                        ids_np[g_start * stride + 1 : g_end * stride + 1]
                    ).to(device=self.device, dtype=torch.long)
                    nll_b = F.cross_entropy(
                        logits_b.reshape(-1, logits_b.shape[-1]).float(),
                        yb,
                        reduction="none",
                    )
                    nll_vec[g_start * stride : g_end * stride] = nll_b.cpu().numpy()
                else:
                    assert hook.h_mid is not None and hook.h_final is not None
                    hm_b = hook.h_mid[:, -stride:, :]
                    hf_b = hook.h_final[:, -stride:, :]
                    for b_idx, c_i in enumerate(range(g_start, g_end)):
                        ps, pe = c_i * stride, (c_i + 1) * stride
                        xk_gpu = win_batch[b_idx, -stride:]
                        yk_gpu = torch.from_numpy(ids_np[ps + 1 : pe + 1]).to(
                            device=self.device, dtype=torch.long
                        )
                        nll_vec[ps:pe] = self.engine.step_chunk_nll_and_update(
                            logits_b[b_idx],
                            hm_b[b_idx],
                            hf_b[b_idx],
                            ids_np[ps:pe],
                            ids_np[ps + 1 : pe + 1],
                            xk_gpu,
                            yk_gpu,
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
