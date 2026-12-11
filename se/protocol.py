"""验证协议规范：客户端、云服务器、合约三方必须对同一份应答包算出同一摘要。

这里集中定义三件事：
1. `verify_entries`  —— 校验每条关键词条目的 Merkle 路径与列表摘要；
2. `recompute_hits`  —— 从返回的倒排列表独立重算命中集合（组内 OR、组间按 mode）；
3. `bundle_digest`   —— 对应答包做规范化摘要，绑定"谁在什么根下验证了什么"。

Solidity 合约 contracts/SearchIndexVerifier.sol 按同一规范用 keccak256
重写了一遍；模拟链为了与 Python 侧保持字节级一致使用 SHA-256，差异在文档中说明。
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from .canon import digest
from .crypto.merkle import verify_proof
from .index.inverted_index import leaf_payload, posting_list_hash


def verify_entries(root: str, entries: Sequence[dict]) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    for entry in entries:
        if not entry.get("present"):
            continue                      # 关键词不在索引中属于合法空集
        try:
            tag = entry["tag"]
            df = int(entry["df"])
            list_hash = entry["list_hash"]
            if bytes.fromhex(entry["leaf"]) != leaf_payload(tag, df, list_hash):
                reasons.append(f"条目 {tag[:8]} 的叶子摘要与 (tag,df,listHash) 不一致")
                continue
            docs = entry.get("docs")
            if docs is not None:
                if posting_list_hash(tag, {d: int(tf) for d, tf in docs.items()}) != list_hash:
                    reasons.append(f"条目 {tag[:8]} 的倒排列表被篡改")
                    continue
                if int(df) != len(docs):
                    reasons.append(f"条目 {tag[:8]} 的文档数与摘要不符")
                    continue
            if not verify_proof(root, bytes.fromhex(entry["leaf"]),
                                [(s, side) for s, side in entry["proof"]]):
                reasons.append(f"条目 {tag[:8]} 的 Merkle 路径无法归约到链上根")
        except Exception as exc:
            reasons.append(f"条目校验异常：{exc}")
    return (not reasons), reasons


def recompute_hits(entries: Sequence[dict], mode: str,
                   groups: Sequence[Sequence[str]] | None = None) -> List[str] | None:
    """独立重算命中集合。

    返回 None 表示无法重算：可能是 digest 模式（条目未带倒排列表），
    或 groups 里有条目缺失（应答包不完整，本身就该判失败）。
    """
    mode = mode.upper()
    doc_map: Dict[str, dict | None] = {}
    for e in entries:
        if not e.get("present"):
            doc_map[e["tag"]] = {}             # 该词不在索引中：合法空集
        else:
            doc_map[e["tag"]] = e.get("docs")   # digest 模式为 None
    if groups is None:
        groups = [[e["tag"] for e in entries if e.get("present")]]

    group_sets: List[set] = []
    for group in groups:
        s: set = set()
        for tag in group:
            if tag not in doc_map:
                return None
            docs = doc_map[tag]
            if docs is None:
                return None                    # 条目未附列表，无法判断完整性
            s |= set(docs)
        group_sets.append(s)
    if not group_sets:
        return []
    hits = group_sets[0]
    for s in group_sets[1:]:
        hits = hits & s if mode == "AND" else hits | s
    return sorted(hits)


def bundle_digest(request_id: str, root: str, entries: Sequence[dict],
                  hits: Sequence[str],
                  groups: Sequence[Sequence[str]] | None = None) -> str:
    payload = {
        "request_id": request_id,
        "root": root,
        "entries": list(entries),
        "hits": sorted(hits),
    }
    if groups is not None:
        payload["groups"] = [list(g) for g in groups]
    return digest(payload)
