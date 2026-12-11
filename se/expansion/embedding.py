"""基于分布语义（共现向量）的扩展器——无外部依赖的"小模型"。

思想：词的语义由它的上下文决定（Firth: "you shall know a word by the
company it keeps"）。在语料上统计 term 与上下文词的共现，得到稀疏向量，
用余弦相似度找近义候选。

工程细节：
- 共现模型由数据拥有者在其本地语料上训练，作为"扩展模型"通过安全信道
  下发给授权用户（不含原文，只含词共现统计，泄露可控）；
- 窗口 ±window，按距离线性衰减加权；
- 只保留在索引词典中出现过的词，避免扩展出无法命中的噪声词。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Iterable, List

from .base import BaseExpander, Candidate


class CooccurrenceExpander(BaseExpander):
    name = "embedding"
    priority = 0.7

    def __init__(self, model: dict | None = None, min_count: int = 1,
                 vocabulary=None):
        self.model = model or {}
        self.vectors: Dict[str, Dict[str, float]] = self.model.get("vectors", {})
        self.min_count = min_count
        # 候选词白名单：只允许领域词典中的词作为扩展候选，避免
        # 二元组回退产生的碎片词（如"殖期""并发"）污染扩展结果
        self.vocabulary = set(vocabulary) if vocabulary else None

    # ---------------- 训练 ----------------
    @staticmethod
    def build_model(texts: Iterable[str], tokenizer, window: int = 4,
                    min_count: int = 1, decay: bool = True) -> dict:
        vectors: Dict[str, Dict[str, float]] = {}
        for text in texts:
            tokens = tokenizer.tokenize(text)
            for i, term in enumerate(tokens):
                vec = vectors.setdefault(term, {})
                left = max(0, i - window)
                right = min(len(tokens), i + window + 1)
                for j in range(left, right):
                    if j == i:
                        continue
                    ctx = tokens[j]
                    w = 1.0 / (abs(j - i) if decay else 1.0)
                    vec[ctx] = vec.get(ctx, 0.0) + w
        vectors = {t: v for t, v in vectors.items() if sum(v.values()) >= min_count}
        return {"window": window, "terms": sorted(vectors), "vectors": vectors}

    @classmethod
    def from_file(cls, path: str | Path, vocabulary=None) -> "CooccurrenceExpander":
        p = Path(path)
        if not p.exists():
            return cls({}, vocabulary=vocabulary)
        return cls(json.loads(p.read_text(encoding="utf-8")), vocabulary=vocabulary)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"window": self.model.get("window", 4),
                                 "terms": sorted(self.vectors),
                                 "vectors": self.vectors}, ensure_ascii=False),
                     encoding="utf-8")
        return p

    # ---------------- 相似度 ----------------
    @staticmethod
    def _cosine(a: Dict[str, float], b: Dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        common = set(a) & set(b)
        if not common:
            return 0.0
        dot = sum(a[k] * b[k] for k in common)
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        return dot / (na * nb) if na and nb else 0.0

    def expand(self, term: str, top_k: int = 6, min_weight: float = 0.2) -> List[Candidate]:
        base = self.vectors.get(term)
        if not base:
            return []
        scored = []
        for other, vec in self.vectors.items():
            if other == term or len(other) < 2:
                continue
            if self.vocabulary is not None and other not in self.vocabulary:
                continue
            sim = self._cosine(base, vec)
            if sim >= min_weight:
                scored.append((other, sim))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return [Candidate(t, round(min(0.85, s), 4), self.name) for t, s in scored[:top_k]]

    def is_available(self) -> bool:
        return bool(self.vectors)
