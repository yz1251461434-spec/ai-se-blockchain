"""云服务器（不可信）：只持有密文文档、加密倒排索引与链上只读权限。

它能做的：
- 保存/返回密文；
- 用陷门在加密索引上做匹配（AND / OR）；
- 返回命中密文 + 可验证的应答包（每条关键词条目附 Merkle 路径）。

它做不到（也是安全目标）：
- 从 tag 反推关键词（HMAC 需要 K_idx）；
- 从 docId 反推文件名；
- 解密文档内容；
- 篡改结果而不被发现（Merkle 根在链上，验证见 se/protocol.py）。

为了演示"恶意云"，额外提供 tamper_* 方法，模拟删改倒排记录或截断结果。
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List

from .canon import digest
from .config import CLOUD_DIR
from .index.inverted_index import EncryptedInvertedIndex


class CloudServer:
    def __init__(self, root_dir: str | Path = CLOUD_DIR, chain=None,
                 owner_address: str | None = None, name: str = "cloud-01"):
        self.root = Path(root_dir)
        self.blob_dir = self.root / "blobs"
        self.blob_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        self.backup_path = self.root / "index.json.bak"
        self.chain = chain
        self.owner_address = owner_address
        self.name = name
        self.stats = {"queries": 0, "docs_returned": 0, "denied": 0}

    # ------------------------------------------------------------ 存储
    def put_index(self, payload: dict) -> None:
        self.index_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        self.backup_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def get_index(self) -> dict:
        if not self.index_path.exists():
            raise FileNotFoundError("云服务器上还没有索引，请先由数据拥有者上传")
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    def load_index(self) -> EncryptedInvertedIndex:
        return EncryptedInvertedIndex.from_payload(self.get_index())

    def restore_index(self) -> None:
        if self.backup_path.exists():
            shutil.copyfile(self.backup_path, self.index_path)

    def put_document(self, doc_id: str, blob: bytes, size: int | None = None) -> None:
        (self.blob_dir / f"{doc_id}.bin").write_bytes(blob)
        manifest = self.manifest()
        manifest[doc_id] = {"size": size if size is not None else len(blob), "stored_at": time.time()}
        (self.root / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    def get_document(self, doc_id: str) -> bytes:
        p = self.blob_dir / f"{doc_id}.bin"
        if not p.exists():
            raise FileNotFoundError(f"文档 {doc_id} 不存在")
        return p.read_bytes()

    def manifest(self) -> Dict[str, dict]:
        p = self.root / "manifest.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    # ------------------------------------------------------------ 检索
    def search(self, trapdoor: dict, verify_mode: str = "full") -> dict:
        index = self.load_index()
        tags = list(trapdoor.get("tags", []))
        groups = [list(g) for g in trapdoor.get("groups", [])] or ([tags] if tags else [])
        mode = str(trapdoor.get("mode", "AND")).upper()
        user = trapdoor.get("user", "")

        # 访问控制：链上授权表是唯一可信来源
        if self.chain is not None and self.owner_address and user:
            allowed = False
            try:
                allowed = bool(self.chain.call("hasAccess",
                                               {"owner": self.owner_address, "user": user}))
            except Exception:
                allowed = False
            if not allowed:
                self.stats["denied"] += 1
                raise PermissionError(f"用户 {user} 未在链上获得访问授权")

        bundle = index.proof_bundle(groups, mode)
        if verify_mode == "digest":           # 只返回摘要，不返回倒排列表
            for entry in bundle["entries"]:
                entry.pop("docs", None)
                entry["present"] = bool(entry.get("present"))

        self.stats["queries"] += 1
        self.stats["docs_returned"] += len(bundle["hits"])
        return {
            "request_id": trapdoor["request_id"],
            "owner": self.owner_address,
            "server": self.name,
            "served_at": round(time.time(), 3),
            "mode": mode,
            "tags": tags,
            "groups": bundle["groups"],
            "root": bundle["root"],
            "index_version": bundle["version"],
            "hits": bundle["hits"],
            "scores": bundle.get("scores", {}),
            "entries": bundle["entries"],
            "verify_mode": verify_mode,
            "bundle_digest": digest({
                "request_id": trapdoor["request_id"],
                "root": bundle["root"],
                "entries": bundle["entries"],
                "hits": sorted(bundle["hits"]),
                "groups": bundle["groups"],
            }),
        }

    def download(self, doc_ids: List[str]) -> Dict[str, str]:
        """返回 base64 密文（真实系统走 HTTPS 直接下发二进制）。"""
        return {d: base64.b64encode(self.get_document(d)).decode() for d in doc_ids}

    # ------------------------------------------------------------ 恶意行为模拟
    def tamper_drop_posting(self, doc_id: str) -> int:
        """从所有倒排列表中悄悄删掉某文档（但不更新摘要）——会被列表摘要抓到。"""
        payload = self.get_index()
        touched = 0
        for entry in payload["entries"].values():
            if doc_id in entry["docs"]:
                del entry["docs"][doc_id]
                touched += 1
        self.index_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return touched

    def tamper_forge_index(self, other_payload: dict) -> None:
        """整体替换成伪造索引（根与链上承诺不符）。"""
        self.index_path.write_text(json.dumps(other_payload, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def tamper_truncate_bundle(bundle: dict, keep: int = 1) -> dict:
        """截断返回结果（经典"不完备结果"攻击，Merkle 路径本身看不出问题）。"""
        bundle = json.loads(json.dumps(bundle))
        bundle["hits"] = bundle["hits"][:keep]
        return bundle
