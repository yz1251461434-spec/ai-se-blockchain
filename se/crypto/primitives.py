"""密码学原语：CTR 模式加解密、Encrypt-then-MAC 封装、HKDF 密钥派生。

设计要点（报告可直接引用）：
1. 文件内容用 AES-256-CTR 加密，CTR 只要求分组加密前向函数；
2. 完整性用 HMAC-SHA256 做 Encrypt-then-MAC，认证范围含 AAD（防止
   密文与上下文调换，例如把 A 文档的密文挂到 B 文档 ID 下）；
3. 所有密钥由主密钥经 HKDF-SHA256 按用途标签派生，实现密钥分离；
4. 所有比较使用常数时间比较，避免时序侧信道。
"""

from __future__ import annotations

import hashlib
import hmac
import os
import struct

from .aes import AES

MAC_LEN = 16          # 截断到 128 bit，兼顾安全与开销
NONCE_LEN = 12        # 96 bit nonce + 32 bit 计数器（GCM 风格布局）


# ---------------------------------------------------------------- 基础工具
def random_bytes(n: int) -> bytes:
    return os.urandom(n)


def sha256(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def hmac_sha256(key: bytes, msg: bytes) -> bytes:
    return hmac.new(key, msg, hashlib.sha256).digest()


def constant_time_eq(a: bytes, b: bytes) -> bool:
    return hmac.compare_digest(a, b)


def hkdf(key_material: bytes, salt: bytes, info: bytes, length: int = 32) -> bytes:
    """RFC 5869 HKDF-SHA256（extract + expand）。"""
    prk = hmac_sha256(salt if salt else b"\x00" * 32, key_material)
    out, t, counter = b"", b"", 1
    while len(out) < length:
        t = hmac_sha256(prk, t + info + bytes([counter]))
        out += t
        counter += 1
    return out[:length]


# ---------------------------------------------------------------- CTR 模式
def _ctr_keystream_xor(key: bytes, nonce: bytes, data: bytes) -> bytes:
    if len(nonce) != NONCE_LEN:
        raise ValueError("nonce 必须为 12 字节")
    cipher = AES(key)
    out = bytearray()
    for block_index in range((len(data) + 15) // 16):
        counter_block = nonce + struct.pack(">I", block_index)
        ks = cipher.encrypt_block(counter_block)
        chunk = data[block_index * 16:(block_index + 1) * 16]
        out.extend(x ^ y for x, y in zip(chunk, ks))
    return bytes(out)


def aes_ctr_encrypt(key: bytes, nonce: bytes, plaintext: bytes) -> bytes:
    return _ctr_keystream_xor(key, nonce, plaintext)


def aes_ctr_decrypt(key: bytes, nonce: bytes, ciphertext: bytes) -> bytes:
    return _ctr_keystream_xor(key, nonce, ciphertext)   # CTR 自反


# ---------------------------------------------------------------- 封装格式
def seal(enc_key: bytes, mac_key: bytes, plaintext: bytes, aad: bytes = b"") -> bytes:
    """返回 nonce || ciphertext || tag。"""
    nonce = random_bytes(NONCE_LEN)
    ct = aes_ctr_encrypt(enc_key, nonce, plaintext)
    tag = hmac_sha256(mac_key, aad + nonce + ct)[:MAC_LEN]
    return nonce + ct + tag


def unseal(enc_key: bytes, mac_key: bytes, blob: bytes, aad: bytes = b"") -> bytes:
    """校验失败抛 ValueError（不返回任何明文，防止 padding oracle 类攻击）。"""
    if len(blob) < NONCE_LEN + MAC_LEN:
        raise ValueError("密文长度非法")
    nonce, ct, tag = blob[:NONCE_LEN], blob[NONCE_LEN:-MAC_LEN], blob[-MAC_LEN:]
    expect = hmac_sha256(mac_key, aad + nonce + ct)[:MAC_LEN]
    if not constant_time_eq(tag, expect):
        raise ValueError("完整性校验失败：密文被篡改或密钥不匹配")
    return aes_ctr_decrypt(enc_key, nonce, ct)
