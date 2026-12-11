"""数据使用者（Data User）。

职责：
1. 本地做关键词扩展（词典 / 共现语义 / 可选 LLM），生成陷门集合；
2. 只把 HMAC 后的 tag 发给云服务器（原始查询词不出本地）；
3. 收到应答包后做三重校验：
   a) 应答根 == 链上索引承诺的根（防旧索引/伪造索引）；
   b) 每个关键词条目的 Merkle 路径归约到该根，且倒排列表摘要自洽（防改条目）；
   c) 用返回的倒排列表独立重算命中集合，与云声称的结果比对（防漏返回/多返回）；
4. 把验证结论作为交易提交上链，形成不可否认的审计记录；
5. 用 K_file 派生逐文件密钥解密命中密文。
"""

from __future__ import annotations

import base64
import json
import secrets
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .canon import digest
from .config import KEYS_DIR, Settings
from .crypto.ecdsa import KeyPair
from .crypto.primitives import unseal
from .chain.sim_chain import ChainClient
from .expansion.pipeline import ExpandedTerm, ExpansionPipeline
from .index.inverted_index import keyword_tag
from .index.tokenizer import Tokenizer
from .keys import UserKeyBundle, file_key
from .protocol import bundle_digest, recompute_hits, verify_entries


class DataUser:
    def __init__(self, keys: UserKeyBundle, cloud, chain=None,
                 settings: Settings | None = None, tokenizer: Tokenizer | None = None,
                 pipeline: ExpansionPipeline | None = None, name: str = "user-01"):
        self.keys = keys
        self.cloud = cloud
        self.settings = settings or Settings()
        self.tokenizer = tokenizer or Tokenizer()
        self.pipeline = pipeline or ExpansionPipeline.default(
            top_k=self.settings.expansion_top_k,
            min_weight=self.settings.expansion_min_weight)
        self.chain = chain
        self.name = name
        self.client = None
        self.address = "0x" + "0" * 40

    # ------------------------------------------------------------ 初始化
    @classmethod
    def bootstrap(cls, cloud, chain=None, keys_path: str | Path | None = None,
                  signing_key_path: str | Path | None = None,
                  model_path: str | Path | None = None,
                  settings: Settings | None = None, name: str = "user-01") -> "DataUser":
        keys_path = Path(keys_path) if keys_path else KEYS_DIR / "user_keys.json"
        keys = UserKeyBundle.from_dict(json.loads(keys_path.read_text(encoding="utf-8")))

        key_path = Path(signing_key_path) if signing_key_path else KEYS_DIR / "user_chain.json"
        if key_path.exists():
            kp = KeyPair.from_hex(json.loads(key_path.read_text(encoding="utf-8"))["priv"])
        else:
            kp = KeyPair()
            key_path.parent.mkdir(parents=True, exist_ok=True)
            key_path.write_text(json.dumps({"priv": kp.priv_hex, "address": kp.address}),
                                encoding="utf-8")

        settings = settings or Settings()
        tokenizer = Tokenizer()
        pipeline = ExpansionPipeline.default(
            model_path=model_path,
            top_k=settings.expansion_top_k,
            min_weight=settings.expansion_min_weight,
            vocabulary=tokenizer.lexicon)

        user = cls(keys, cloud, chain=chain, settings=settings, tokenizer=tokenizer,
                   pipeline=pipeline, name=name)
        user.address = kp.address
        if chain is not None:
            user.client = ChainClient(chain, kp)
        return user

    # ------------------------------------------------------------ 生成陷门
    def expand_query(self, query: str) -> List[dict]:
        """按"原始词 → 扩展候选集"分组，组内 OR、组间 AND 才不会把结果交集成空。"""
        base = self.tokenizer.terms(query)
        groups: List[dict] = []
        for term in base:
            if self.settings.expansion_enabled:
                cands = self.pipeline.expand([term])
            else:
                cands = [ExpandedTerm(term, 1.0, ["query"])]
            groups.append({"base": term, "candidates": [c.to_dict() for c in cands]})
        return groups

    def trapdoor(self, query: str, mode: str | None = None) -> dict:
        trapdoor, _ = self.trapdoor_with_plan(query, mode)
        return trapdoor

    def trapdoor_with_plan(self, query: str, mode: str | None = None
                           ) -> Tuple[dict, List[dict]]:
        groups_plan = self.expand_query(query)
        tag_groups: List[List[str]] = []
        plan: List[dict] = []
        flat_tags: List[str] = []
        for group in groups_plan:
            tags: List[str] = []
            for cand in group["candidates"]:
                tag = keyword_tag(self.keys.k_idx, cand["term"])
                if tag not in tags:
                    tags.append(tag)
                plan.append({**cand, "base": group["base"]})
                if tag not in flat_tags:
                    flat_tags.append(tag)
            tag_groups.append(tags)

        trapdoor = {
            "request_id": "0x" + secrets.token_hex(16),
            "user": self.address,
            "mode": (mode or self.settings.query_mode).upper(),
            "tags": flat_tags,
            "groups": tag_groups,
            "index_version": self.keys.index_version,
            "issued_at": round(time.time(), 3),
            "expanded": len(flat_tags) > len(tag_groups),
        }
        return trapdoor, plan

    # ------------------------------------------------------------ 验证
    def verify(self, bundle: dict, submit_onchain: bool = True) -> dict:
        commit = None
        if self.client:
            commit = self.client.index_commit(self.keys.owner_address)

        reasons: List[str] = []
        root = bundle["root"]
        entries = bundle["entries"]
        hits = sorted(bundle["hits"])
        mode = str(bundle.get("mode", "AND")).upper()
        groups = bundle.get("groups")

        if self.client:
            if not commit:
                reasons.append("链上不存在该拥有者的索引承诺")
            elif commit["root"] != root:
                reasons.append("应答索引根与链上承诺不一致（疑似过期/伪造索引）")
        ok_entries, entry_reasons = verify_entries(root, entries)
        reasons.extend(entry_reasons)

        expected = recompute_hits(entries, mode, groups)
        if expected is None:
            completeness = "unchecked"
            reasons.append("应答包未附倒排列表或条目缺失，无法校验结果完整性")
        elif expected != hits:
            completeness = "failed"
            missing = sorted(set(expected) - set(hits))
            extra = sorted(set(hits) - set(expected))
            reasons.append(f"结果集合不一致：漏返回 {missing}，多返回 {extra}")
        else:
            completeness = "passed"

        local_digest = bundle_digest(bundle["request_id"], root, entries, hits, groups)
        if bundle.get("bundle_digest") and bundle["bundle_digest"] != local_digest:
            reasons.append("云服务器给出的应答摘要与本地重算不一致")

        receipt = None
        if submit_onchain and self.client:
            receipt = self.client.verify_result({
                "owner": self.keys.owner_address,
                "request_id": bundle["request_id"],
                "root": root,
                "mode": mode,
                "groups": groups,
                "entries": entries,
                "hits": hits,
                "verifier_digest": local_digest,
            })

        return {
            "ok": not reasons and (receipt["success"] if receipt else True),
            "reasons": reasons,
            "local_digest": local_digest,
            "entries_ok": ok_entries,
            "completeness": completeness,
            "chain_receipt": receipt,
            "root": root,
            "chain_root": commit["root"] if commit else None,
        }

    # ------------------------------------------------------------ 解密
    def decrypt(self, bundle: dict, limit: int | None = None) -> List[dict]:
        doc_ids = bundle["hits"][:limit] if limit else bundle["hits"]
        blobs = self.cloud.download(doc_ids)
        out = []
        for doc_id in doc_ids:
            blob = base64.b64decode(blobs[doc_id])
            payload = unseal(file_key(self.keys.k_file, doc_id), self.keys.k_mac,
                             blob, aad=doc_id.encode())
            header_bytes, _, text = payload.partition(b"\n")
            header = json.loads(header_bytes.decode("utf-8"))
            out.append({
                "doc_id": doc_id,
                "filename": header.get("name", doc_id),
                "text": text.decode("utf-8"),
                "size": header.get("size", len(text)),
            })
        return out

    # ------------------------------------------------------------ 一步到位
    def search(self, query: str, mode: str | None = None, limit: int | None = None,
               verify_mode: str | None = None, submit_onchain: bool = True) -> dict:
        t0 = time.time()
        trapdoor, plan = self.trapdoor_with_plan(query, mode)
        t1 = time.time()
        bundle = self.cloud.search(trapdoor, verify_mode or self.settings.verify_mode)
        t2 = time.time()
        verification = self.verify(bundle, submit_onchain=submit_onchain)
        t3 = time.time()
        docs = self.decrypt(bundle, limit) if verification["ok"] else []
        t4 = time.time()
        return {
            "query": query,
            "trapdoor": trapdoor,
            "plan": plan,
            "bundle": bundle,
            "verification": verification,
            "documents": docs,
            "timing": {
                "trapdoor_ms": round((t1 - t0) * 1000, 2),   # 分词 + AI 扩展 + HMAC
                "cloud_ms": round((t2 - t1) * 1000, 2),       # 云端匹配 + 生成证明
                "verify_ms": round((t3 - t2) * 1000, 2),      # 链下三重校验 + 链上交易
                "decrypt_ms": round((t4 - t3) * 1000, 2),
                "total_ms": round((t4 - t0) * 1000, 2),
            },
        }
