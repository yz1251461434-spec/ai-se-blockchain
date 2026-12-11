"""扩展流水线：多源候选融合 → 去重 → 阈值过滤 → Top-K。

融合规则（可写成报告里的公式）：

    score(t) = max_{e∈E} ( w_e(term→t) * priority_e )

其中 priority 为来源可信度（人工同义词 1.0 > LLM 0.9 > 语料共现 0.7）。
取 max 而非求和，是为了避免同一个词被多个弱来源重复加权而虚高；
原始查询词固定权重 1.0，保证"召回优先、但不会替换原查询语义"。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from .base import BaseExpander
from .dictionary import DictionaryExpander
from .embedding import CooccurrenceExpander
from .llm import LLMExpander


@dataclass
class ExpandedTerm:
    term: str
    weight: float
    sources: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"term": self.term, "weight": round(self.weight, 4), "sources": self.sources}


class ExpansionPipeline:
    def __init__(self, expanders: Sequence[BaseExpander] | None = None,
                 top_k: int = 8, min_weight: float = 0.25):
        self.expanders = list(expanders or [])
        self.top_k = top_k
        self.min_weight = min_weight

    # ---------------- 构造 ----------------
    @classmethod
    def default(cls, model_path: str | Path | None = None, top_k: int = 8,
                min_weight: float = 0.25, use_llm: bool = True,
                vocabulary=None) -> "ExpansionPipeline":
        expanders: List[BaseExpander] = [DictionaryExpander()]
        if model_path and Path(model_path).exists():
            expanders.append(CooccurrenceExpander.from_file(model_path, vocabulary))
        else:
            expanders.append(CooccurrenceExpander({}, vocabulary=vocabulary))
        if use_llm:
            llm = LLMExpander()
            if llm.is_available():
                expanders.append(llm)
        return cls(expanders, top_k=top_k, min_weight=min_weight)

    @property
    def names(self) -> List[str]:
        return [e.name for e in self.expanders if e.is_available()]

    # ---------------- 扩展 ----------------
    def expand(self, base_terms: Iterable[str]) -> List[ExpandedTerm]:
        base = [t for t in dict.fromkeys(base_terms) if t]
        scores: Dict[str, float] = {}
        sources: Dict[str, List[str]] = {}

        for term in base:                       # 原词固定满分
            scores[term] = 1.0
            sources[term] = ["query"]

        for expander in self.expanders:
            if not expander.is_available():
                continue
            for term in base:
                for cand in expander.expand(term):
                    if cand.term in base:       # 与原始词重复则忽略
                        continue
                    s = cand.weight * expander.priority
                    if s > scores.get(cand.term, 0.0):
                        scores[cand.term] = s
                    src = sources.setdefault(cand.term, [])
                    if cand.source not in src:
                        src.append(cand.source)

        expanded = [(t, s) for t, s in scores.items() if t not in base and s >= self.min_weight]
        expanded.sort(key=lambda x: (-x[1], x[0]))
        keep = expanded[: self.top_k]

        out = [ExpandedTerm(t, 1.0, ["query"]) for t in base]
        out += [ExpandedTerm(t, round(s, 4), sources[t]) for t, s in keep]
        return out

    def explain(self, base_terms: Iterable[str]) -> List[dict]:
        return [t.to_dict() for t in self.expand(base_terms)]
