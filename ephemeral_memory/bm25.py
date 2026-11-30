"""
Standard Okapi BM25 chunk retriever used as a clean lexical RAG baseline.
"""

from __future__ import annotations

import collections
import math
import re
from typing import List

import numpy as np

BM25_WORD_RE = re.compile(r"[a-z0-9]+")
BM25_STOPWORDS = {
    "the", "and", "of", "to", "in", "is", "was", "for", "on", "that", "by", "with",
    "from", "at", "an", "be", "are", "as", "it", "or", "what", "which", "who", "how",
    "many", "exact", "give", "based", "according", "used", "does", "did", "were", "a",
}


class StandardBM25Retriever:
    """Standard Okapi BM25 (`k1=1.5, b=0.75`) lexical chunk retriever."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.spans_ids: List[List[int]] = []
        self.spans_tf: List[collections.Counter] = []
        self.spans_len: List[int] = []
        self.df: collections.Counter = collections.Counter()
        self.avgdl: float = 1.0

    @staticmethod
    def _tokenize_lex(text: str) -> List[str]:
        return [
            w for w in BM25_WORD_RE.findall(text.lower())
            if w not in BM25_STOPWORDS and len(w) >= 2
        ]

    def index_document_tokens(
        self,
        doc_ids: List[int],
        tokenizer,
        span_len: int = 112,
        stride: int = 56,
    ) -> None:
        self.spans_ids.clear()
        self.spans_tf.clear()
        self.spans_len.clear()
        self.df.clear()

        for s_i in range(0, len(doc_ids), stride):
            e_i = min(s_i + span_len, len(doc_ids))
            if e_i - s_i < 16:
                continue
            chunk_toks = doc_ids[s_i:e_i]
            txt = tokenizer.decode(chunk_toks, skip_special_tokens=True)
            words = self._tokenize_lex(txt)
            tf = collections.Counter(words)
            self.spans_ids.append(chunk_toks)
            self.spans_tf.append(tf)
            self.spans_len.append(max(1, len(words)))
            for w in tf.keys():
                self.df[w] += 1

        self.avgdl = float(np.mean(self.spans_len)) if self.spans_len else 1.0

    def retrieve_top_spans(self, query_text: str, top_m: int = 3) -> List[List[int]]:
        if not self.spans_ids:
            return []
        q_words = self._tokenize_lex(query_text)
        n_docs = len(self.spans_ids)
        scores = np.zeros(n_docs, dtype=np.float64)

        for w in q_words:
            n_q = self.df.get(w, 0)
            if n_q == 0:
                continue
            idf = math.log(1.0 + (n_docs - n_q + 0.5) / (n_q + 0.5))
            for i, tf in enumerate(self.spans_tf):
                f = tf.get(w, 0)
                if f > 0:
                    dl = self.spans_len[i]
                    denom = f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                    scores[i] += idf * (f * (self.k1 + 1.0)) / denom

        k = min(top_m, n_docs)
        top_idx = np.argsort(-scores)[:k]
        chosen = sorted(int(i) for i in top_idx)
        return [self.spans_ids[i] for i in chosen]
