"""Merkle 树：为加密倒排索引提供"可验证承诺"。

用途：
- 数据拥有者把每个关键词条目的摘要作为叶子，计算出根 root 并上链；
- 云服务器回答查询时，对每个命中的关键词条目附带 Merkle 路径；
- 合约/数据使用者用 root 校验该条目确实属于已提交的索引版本。

叶子与内部节点使用不同的前缀（0x00 / 0x01）做域分离，防止第二原像攻击。
"""

from __future__ import annotations

import hashlib
from typing import List, Sequence, Tuple

LeafProof = List[Tuple[str, str]]   # [(sibling_hex, "L"|"R"), ...]


def _hash_leaf(data: bytes) -> bytes:
    return hashlib.sha256(b"\x00" + data).digest()


def _hash_node(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(b"\x01" + left + right).digest()


class MerkleTree:
    """基于列表构建的二叉 Merkle 树（奇数节点复制末节点）。"""

    def __init__(self, leaves: Sequence[bytes]):
        if not leaves:
            raise ValueError("至少需要一个叶子")
        self.leaves = [_hash_leaf(x) for x in leaves]
        self.levels: List[List[bytes]] = [self.leaves]
        level = self.leaves
        while len(level) > 1:
            if len(level) % 2 == 1:
                level = level + [level[-1]]
            nxt = [_hash_node(level[i], level[i + 1]) for i in range(0, len(level), 2)]
            self.levels.append(nxt)
            level = nxt

    @property
    def root(self) -> bytes:
        return self.levels[-1][0]

    @property
    def root_hex(self) -> str:
        return self.root.hex()

    @property
    def size(self) -> int:
        return len(self.leaves)

    def proof(self, index: int) -> LeafProof:
        if not 0 <= index < len(self.leaves):
            raise IndexError("叶子下标越界")
        path: LeafProof = []
        idx = index
        for level in self.levels[:-1]:
            sibling = idx ^ 1
            if sibling >= len(level):
                sibling = idx                          # 末节点复制自身
            side = "L" if sibling < idx else "R"
            path.append((level[sibling].hex(), side))
            idx //= 2
        return path


def verify_proof(root_hex: str, leaf: bytes, proof: LeafProof) -> bool:
    """校验：由叶子与路径能否重算出 root。"""
    cur = _hash_leaf(leaf)
    for sibling_hex, side in proof:
        sibling = bytes.fromhex(sibling_hex)
        cur = _hash_node(sibling, cur) if side == "L" else _hash_node(cur, sibling)
    return cur.hex() == root_hex


def root_of(leaves: Sequence[bytes]) -> str:
    return MerkleTree(leaves).root_hex
