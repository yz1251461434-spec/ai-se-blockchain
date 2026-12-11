"""分词与索引结构测试。"""

import unittest

from se.index.inverted_index import EncryptedInvertedIndex, keyword_tag, verify_entry
from se.index.tokenizer import Tokenizer


class TestTokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tk = Tokenizer()

    def test_normalize_fullwidth(self):
        self.assertEqual(self.tk.normalize("ＭＭＯＬ　血糖"), self.tk.normalize("mmol 血糖"))

    def test_max_match_domain_term(self):
        self.assertEqual(self.tk.terms("糖尿病"), ["糖尿病"])
        self.assertEqual(self.tk.terms("视网膜病变"), ["视网膜病变"])

    def test_nested_term(self):
        tokens = self.tk.terms("2型糖尿病")
        self.assertIn("2型糖尿病", tokens)
        self.assertIn("糖尿病", tokens)      # 嵌套词保证短查询可召回

    def test_bigram_fallback(self):
        tokens = self.tk.terms("量子纠缠实验")
        self.assertIn("量子", tokens)        # 词典未覆盖 -> 二元组
        self.assertTrue(all(len(t) >= 2 for t in tokens))

    def test_stopwords_and_digits_filtered(self):
        tokens = self.tk.terms("的 150 血糖")
        self.assertNotIn("的", tokens)
        self.assertNotIn("150", tokens)
        self.assertIn("血糖", tokens)

    def test_term_freq(self):
        tf = self.tk.term_freq("血糖 血糖 胰岛素")
        self.assertEqual(tf["血糖"], 2)
        self.assertEqual(tf["胰岛素"], 1)

    def test_identical_query_index_tokenization(self):
        text = "患者空腹血糖升高，考虑2型糖尿病"
        self.assertEqual(self.tk.tokenize(text), self.tk.tokenize(text))


class TestInvertedIndex(unittest.TestCase):
    def setUp(self):
        self.k = b"\x11" * 32
        self.idx = EncryptedInvertedIndex(self.k, version=1)

    def _build(self):
        self.idx.add_document("d1", {"糖尿病": 2, "胰岛素": 1})
        self.idx.add_document("d2", {"糖尿病": 1, "视网膜病变": 1})
        self.idx.add_document("d3", {"信用卡": 3})
        return self.idx.finalize()

    def test_tags_are_hmac_not_plaintext(self):
        tag = keyword_tag(self.k, "糖尿病")
        self.assertEqual(len(tag), 32)
        self.assertNotIn("糖尿病", tag)
        self.assertNotEqual(tag, keyword_tag(b"\x22" * 32, "糖尿病"))

    def test_and_or_semantics(self):
        self._build()
        t_dm = keyword_tag(self.k, "糖尿病")
        t_ret = keyword_tag(self.k, "视网膜病变")
        self.assertEqual(self.idx.match_groups([[t_dm]], "AND"), ["d1", "d2"])
        self.assertEqual(self.idx.match_groups([[t_dm], [t_ret]], "AND"), ["d2"])
        self.assertEqual(self.idx.match_groups([[t_dm], [t_ret]], "OR"), ["d1", "d2"])

    def test_missing_keyword_in_and_yields_empty(self):
        self._build()
        t_dm = keyword_tag(self.k, "糖尿病")
        t_unknown = keyword_tag(self.k, "心梗")
        self.assertEqual(self.idx.match_groups([[t_dm], [t_unknown]], "AND"), [])

    def test_proof_bundle_verifiable(self):
        payload = self._build()
        idx = EncryptedInvertedIndex.from_payload(payload, self.k)
        t_dm = keyword_tag(self.k, "糖尿病")
        bundle = idx.proof_bundle([[t_dm]], "AND")
        for entry in bundle["entries"]:
            self.assertTrue(verify_entry(bundle["root"], entry))

    def test_proof_detects_doc_injection(self):
        payload = self._build()
        idx = EncryptedInvertedIndex.from_payload(payload, self.k)
        t_dm = keyword_tag(self.k, "糖尿病")
        bundle = idx.proof_bundle([[t_dm]], "AND")
        bundle["entries"][0]["docs"]["d999"] = 1        # 偷偷塞入文档
        self.assertFalse(verify_entry(bundle["root"], bundle["entries"][0]))

    def test_decoys_do_not_match(self):
        self.idx.add_decoys(5)
        payload = self.idx.finalize()
        self.assertEqual(payload["meta"]["leaf_count"], payload["meta"]["keyword_count"])
        t_dm = keyword_tag(self.k, "糖尿病")
        self.assertEqual(self.idx.match_groups([[t_dm]], "OR"), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
