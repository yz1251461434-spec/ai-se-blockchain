"""统一路径与默认参数。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"
LEXICON_PATH = DATA_DIR / "lexicon.txt"
SYNONYMS_PATH = DATA_DIR / "synonyms.tsv"
RUNTIME_DIR = ROOT / "runtime"
CLOUD_DIR = RUNTIME_DIR / "cloud"
CHAIN_DIR = RUNTIME_DIR / "chain"
KEYS_DIR = RUNTIME_DIR / "keys"


@dataclass
class Settings:
    """一次实验的可调参数，便于做对照实验写进报告。"""

    index_version: int = 1
    keyword_padding: int = 0            # 索引中插入的伪装条目数，用于隐藏索引规模
    expansion_top_k: int = 8            # 关键词扩展最多保留的候选数
    expansion_min_weight: float = 0.25  # 扩展词权重阈值
    expansion_enabled: bool = True
    query_mode: str = "AND"             # AND / OR
    verify_mode: str = "full"           # full（返回倒排列表用于完整性校验）/ digest
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "index_version": self.index_version,
            "keyword_padding": self.keyword_padding,
            "expansion_top_k": self.expansion_top_k,
            "expansion_min_weight": self.expansion_min_weight,
            "expansion_enabled": self.expansion_enabled,
            "query_mode": self.query_mode,
            "verify_mode": self.verify_mode,
            "extra": self.extra,
        }
