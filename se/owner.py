"""数据拥有者（Data Owner）。

职责：
1. 生成主密钥并派生功能密钥；
2. 逐文件分词 → 加密正文 → 加密倒排索引；
3. 把密文与索引上传到云服务器；
4. 把索引 Merkle 根、版本号、规模统计提交上链（可信承诺）；
5. 在链上给数据使用者授权，并通过"安全信道"下发检索密钥与扩展模型。

注意：明文的映射表（docId → 文件名）只保存在拥有者本地，从不上传。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from .canon import digest
from .config import KEYS_DIR, RUNTIME_DIR, Settings
from .crypto.ecdsa import KeyPair
from .crypto.primitives import seal
from .chain.sim_chain import ChainClient
from .index.inverted_index import EncryptedInvertedIndex, doc_pseudonym
from .index.tokenizer import Tokenizer
from .keys import MasterKey, UserKeyBundle, file_key


@dataclass
class DocRecord:
    doc_id: str
    filename: str
    size: int
    terms: int


class DataOwner:
    def __init__(self, cloud, master: MasterKey, chain=None, settings: Settings | None = None,
                 tokenizer: Tokenizer | None = None, name: str = "owner"):
        self.cloud = cloud
        self.master = master
        self.settings = settings or Settings()
        self.tokenizer = tokenizer or Tokenizer()
        self.name = name
        self.chain = chain
        self.client = ChainClient(chain, KeyPair(master.chain_seed("owner"))) if chain else None
        self.address = self.client.address if self.client else "0x" + "0" * 40
        self.index = EncryptedInvertedIndex(self.master.k_idx, version=self.settings.index_version)
        self.records: List[DocRecord] = []
        self._texts: List[str] = []
        self.manifest: Dict[str, str] = {}
        self.finalized = False

    # ------------------------------------------------------------ 初始化
    @classmethod
    def bootstrap(cls, cloud, chain=None, settings: Settings | None = None,
                  key_path: str | Path | None = None, name: str = "owner") -> "DataOwner":
        path = Path(key_path) if key_path else KEYS_DIR / "master.json"
        master = MasterKey.load(path) if path.exists() else MasterKey.generate()
        master.save(path)
        return cls(cloud, master, chain=chain, settings=settings, name=name)

    # ------------------------------------------------------------ 入库
    def ingest_file(self, path: str | Path) -> DocRecord:
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        return self.ingest_text(path.name, text)

    def ingest_text(self, filename: str, text: str) -> DocRecord:
        if self.finalized:
            raise RuntimeError("索引已定稿并上链，如需追加请提升版本号后重建")
        doc_id = doc_pseudonym(self.master.k_docid, filename)
        tf = self.tokenizer.term_freq(text)
        header = json.dumps({"name": filename, "size": len(text.encode("utf-8")),
                             "ingested_at": round(time.time(), 3)}, ensure_ascii=False)
        payload = header.encode("utf-8") + b"\n" + text.encode("utf-8")
        blob = seal(file_key(self.master.k_file, doc_id), self.master.k_mac,
                    payload, aad=doc_id.encode())

        self.cloud.put_document(doc_id, blob)
        self.index.add_document(doc_id, tf)
        self._texts.append(text)
        self.manifest[doc_id] = filename
        rec = DocRecord(doc_id=doc_id, filename=filename,
                        size=len(payload), terms=len(tf))
        self.records.append(rec)
        return rec

    def ingest_dir(self, directory: str | Path) -> List[DocRecord]:
        files = sorted(p for p in Path(directory).iterdir() if p.is_file() and p.suffix == ".txt")
        return [self.ingest_file(p) for p in files]

    # ------------------------------------------------------------ 定稿
    def finalize(self, model_path: str | Path | None = None,
                 user_keys_path: str | Path | None = None,
                 manifest_path: str | Path | None = None) -> dict:
        if not self.records:
            raise RuntimeError("没有可入库的文档")
        if self.settings.keyword_padding:
            self.index.add_decoys(self.settings.keyword_padding)
        payload = self.index.finalize()
        self.cloud.put_index(payload)
        self.finalized = True

        receipt = None
        if self.client:
            receipt = self.client.commit_index(
                self.address, payload["root"], self.index.version,
                self.index.meta["doc_count"], self.index.meta["keyword_count"])

        model_path = Path(model_path) if model_path else RUNTIME_DIR / "models" / "cooccurrence.json"
        from .expansion.embedding import CooccurrenceExpander
        model = CooccurrenceExpander.build_model(self._texts, self.tokenizer)
        CooccurrenceExpander(model).save(model_path)

        private_manifest = Path(manifest_path) if manifest_path else RUNTIME_DIR / "keys" / "owner_manifest.json"
        private_manifest.parent.mkdir(parents=True, exist_ok=True)
        private_manifest.write_text(json.dumps(self.manifest, ensure_ascii=False, indent=2),
                                    encoding="utf-8")

        keys_path = Path(user_keys_path) if user_keys_path else KEYS_DIR / "user_keys.json"
        bundle = UserKeyBundle(
            k_idx=self.master.k_idx, k_docid=self.master.k_docid,
            k_file=self.master.k_file, k_mac=self.master.k_mac,
            index_version=self.index.version, owner_address=self.address,
            owner_name=self.name,
        )
        keys_path.parent.mkdir(parents=True, exist_ok=True)
        keys_path.write_text(json.dumps(bundle.to_dict(), ensure_ascii=False, indent=2),
                            encoding="utf-8")

        return {
            "root": payload["root"],
            "version": self.index.version,
            "doc_count": self.index.meta["doc_count"],
            "keyword_count": self.index.meta["keyword_count"],
            "leaf_count": self.index.meta["leaf_count"],
            "index_digest": digest(payload),
            "commit_receipt": receipt,
            "expansion_model": str(model_path),
            "user_keys": str(keys_path),
            "owner_address": self.address,
            "docs": [r.__dict__ for r in self.records],
        }

    # ------------------------------------------------------------ 授权
    def grant(self, user_address: str) -> dict:
        if not self.client:
            return {"success": True, "events": [{"event": "AccessGranted(offchain)"}]}
        return self.client.grant_access(self.address, user_address)

    def revoke(self, user_address: str) -> dict:
        if not self.client:
            return {"success": True, "events": []}
        return self.client.revoke_access(self.address, user_address)
