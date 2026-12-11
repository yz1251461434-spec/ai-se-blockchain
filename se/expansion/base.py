"""关键词扩展器接口。

所有扩展都在**数据使用者（客户端）本地**完成：云服务器只收到扩展后的
陷门集合，永远看不到原始查询词。这是"AI 扩展"与"可搜索加密"能安全组合
的前提。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class Candidate:
    term: str
    weight: float          # 0~1，越大表示与原词的语义关联越强
    source: str            # dictionary / embedding / llm


class BaseExpander:
    name: str = "base"
    priority: float = 1.0   # 融合时的来源权重

    def expand(self, term: str) -> List[Candidate]:
        raise NotImplementedError

    def is_available(self) -> bool:
        return True
