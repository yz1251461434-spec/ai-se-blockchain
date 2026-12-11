"""密码学原语测试：标准向量 + 篡改检测。"""

import unittest

from se.crypto import primitives as pr
from se.crypto.aes import AES
from se.crypto.ecdsa import KeyPair, address_of, verify
from se.crypto.merkle import MerkleTree, root_of, verify_proof


class TestAES(unittest.TestCase):
    def test_fips197_vectors(self):
        pt = bytes.fromhex("00112233445566778899aabbccddeeff")
        k128 = bytes.fromhex("000102030405060708090a0b0c0d0e0f")
        k192 = bytes.fromhex("000102030405060708090a0b0c0d0e0f1011121314151617")
        k256 = bytes.fromhex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f")
        self.assertEqual(AES(k128).encrypt_block(pt).hex(), "69c4e0d86a7b0430d8cdb78070b4c55a")
        self.assertEqual(AES(k192).encrypt_block(pt).hex(), "dda97ca4864cdfe06eaf70a0ec0d7191")
        self.assertEqual(AES(k256).encrypt_block(pt).hex(), "8ea2b7ca516745bfeafc49904b496089")

    def test_invalid_key_length(self):
        with self.assertRaises(ValueError):
            AES(b"short")


class TestSeal(unittest.TestCase):
    def setUp(self):
        self.ek = pr.sha256(b"enc")
        self.mk = pr.sha256(b"mac")

    def test_roundtrip(self):
        msg = "敏感数据 12345".encode()
        blob = pr.seal(self.ek, self.mk, msg, aad=b"doc-1")
        self.assertEqual(pr.unseal(self.ek, self.mk, blob, aad=b"doc-1"), msg)

    def test_ctr_is_stream(self):
        key, nonce = pr.sha256(b"k"), b"\x01" * 12
        ct = pr.aes_ctr_encrypt(key, nonce, b"a" * 1000)
        self.assertEqual(len(ct), 1000)
        self.assertEqual(pr.aes_ctr_decrypt(key, nonce, ct), b"a" * 1000)

    def test_tamper_detected(self):
        blob = bytearray(pr.seal(self.ek, self.mk, b"payload", aad=b"d"))
        blob[15] ^= 0x01
        with self.assertRaises(ValueError):
            pr.unseal(self.ek, self.mk, bytes(blob), aad=b"d")

    def test_aad_binding(self):
        blob = pr.seal(self.ek, self.mk, b"payload", aad=b"doc-1")
        with self.assertRaises(ValueError):        # 换上下文即失败
            pr.unseal(self.ek, self.mk, blob, aad=b"doc-2")


class TestKDF(unittest.TestCase):
    def test_hkdf_separation(self):
        km, salt = b"master" * 4, b"salt" * 4
        a = pr.hkdf(km, salt, b"se-v1/file")
        b = pr.hkdf(km, salt, b"se-v1/index")
        self.assertEqual(len(a), 32)
        self.assertNotEqual(a, b)
        self.assertEqual(a, pr.hkdf(km, salt, b"se-v1/file"))


class TestMerkle(unittest.TestCase):
    def test_proofs_for_all_sizes(self):
        for n in (1, 2, 3, 7, 16, 31):
            leaves = [pr.sha256(f"leaf-{i}".encode()) for i in range(n)]
            tree = MerkleTree(leaves)
            self.assertEqual(len(tree.root_hex), 64)
            for i in range(n):
                self.assertTrue(verify_proof(tree.root_hex, leaves[i], tree.proof(i)), f"n={n}, i={i}")

    def test_wrong_leaf_rejected(self):
        leaves = [pr.sha256(f"l{i}".encode()) for i in range(5)]
        tree = MerkleTree(leaves)
        self.assertFalse(verify_proof(tree.root_hex, pr.sha256(b"evil"), tree.proof(2)))

    def test_root_changes_with_content(self):
        self.assertNotEqual(root_of([b"a", b"b"]), root_of([b"a", b"c"]))


class TestECDSA(unittest.TestCase):
    def test_sign_verify(self):
        kp = KeyPair.from_hex("01" * 32)
        msg = b"commitIndex:root=deadbeef"
        sig = kp.sign(msg)
        self.assertEqual(len(sig), 64)
        self.assertTrue(verify(kp.pub_hex, msg, sig))
        self.assertFalse(verify(kp.pub_hex, msg + b"!", sig))
        self.assertEqual(address_of(kp.pub_hex), kp.address)

    def test_deterministic_and_low_s(self):
        kp = KeyPair.from_hex("02" * 32)
        self.assertEqual(kp.sign(b"x"), kp.sign(b"x"))
        s = int.from_bytes(kp.sign(b"x")[32:], "big")
        self.assertLessEqual(s, 2 ** 256 // 2)

    def test_wrong_key_rejected(self):
        a, b = KeyPair(), KeyPair()
        self.assertFalse(verify(b.pub_hex, b"msg", a.sign(b"msg")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
