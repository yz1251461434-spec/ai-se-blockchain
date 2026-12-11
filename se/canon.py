"""规范化序列化，保证各模块对同一对象算出同一个摘要。"""

from __future__ import annotations

import hashlib
import json
from typing import Any


def dumps(obj: Any) -> str:
    """键排序 + 紧凑分隔符 + ASCII 转义，跨平台/跨语言一致。"""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def to_bytes(obj: Any) -> bytes:
    return dumps(obj).encode("utf-8")


def sha256_hex(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def digest(obj: Any) -> str:
    """对象摘要（十六进制）。"""
    return sha256_hex(to_bytes(obj))


def digest_bytes(obj: Any) -> bytes:
    return hashlib.sha256(to_bytes(obj)).digest()
