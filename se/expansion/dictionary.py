"""词典型扩展器：基于领域同义词表做一阶扩展。

数据来源 data/synonyms.tsv，每行 `概念ID<TAB>同义词1,同义词2,...`。
同概念内的词互为扩展候选，权重 0.9（比语料共现更强，因为是人工确认的）。

这一层保证"离线、确定、可解释"：答辩演示时没有网络也能跑出扩展效果，
LLM 只作为可选增强。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from .base import BaseExpander, Candidate
from ..config import SYNONYMS_PATH


class DictionaryExpander(BaseExpander):
    name = "dictionary"
    priority = 1.0

    def __init__(self, path: str | Path | None = None):
        self.term_to_concept: Dict[str, str] = {}
        self.concept_terms: Dict[str, List[str]] = {}
        path = Path(path) if path else SYNONYMS_PATH
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "\t" not in line:
                    continue
                concept, terms = line.split("\t", 1)
                items = [t.strip() for t in terms.split(",") if t.strip()]
                self.concept_terms[concept.strip()] = items
                for t in items:
                    self.term_to_concept[t] = concept.strip()

    def expand(self, term: str) -> List[Candidate]:
        concept = self.term_to_concept.get(term)
        if not concept:
            return []
        return [Candidate(t, 0.9, self.name) for t in self.concept_terms[concept] if t != term]

    def is_available(self) -> bool:
        return bool(self.term_to_concept)
