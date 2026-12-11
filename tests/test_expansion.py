"""关键词扩展测试。"""

import unittest

from se.expansion.dictionary import DictionaryExpander
from se.expansion.embedding import CooccurrenceExpander
from se.expansion.pipeline import ExpansionPipeline
from se.index.tokenizer import Tokenizer

CORPUS = [
    "患者空腹血糖升高，诊断为2型糖尿病，给予胰岛素治疗。",
    "糖尿病视网膜病变是常见的并发症，需要眼底检查。",
    "血糖监测与糖化血红蛋白评估长期血糖控制水平。",
    "信用卡逾期会上报征信，影响后续授信审批。",
    "实时评分模型识别欺诈交易，降低误报率。",
]


class TestDictionaryExpander(unittest.TestCase):
    def test_synonyms_returned(self):
        exp = DictionaryExpander()
        terms = {c.term for c in exp.expand("糖尿病")}
        self.assertIn("2型糖尿病", terms)
        self.assertIn("高血糖", terms)
        self.assertNotIn("糖尿病", terms)

    def test_unknown_term(self):
        self.assertEqual(DictionaryExpander().expand("量子纠缠"), [])


class TestCooccurrence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tk = Tokenizer()
        cls.model = CooccurrenceExpander.build_model(CORPUS, cls.tk, window=4)

    def test_model_built(self):
        self.assertIn("糖尿病", self.model["vectors"])

    def test_similar_term_found(self):
        exp = CooccurrenceExpander(self.model, vocabulary=self.tk.lexicon)
        terms = [c.term for c in exp.expand("糖尿病", top_k=5, min_weight=0.1)]
        self.assertTrue(any(t in ("血糖", "视网膜病变", "并发症", "胰岛素") for t in terms))

    def test_vocabulary_filter(self):
        exp = CooccurrenceExpander(self.model, vocabulary={"血糖"})
        for c in exp.expand("糖尿病", top_k=10, min_weight=0.0):
            self.assertEqual(c.term, "血糖")

    def test_unknown_term(self):
        exp = CooccurrenceExpander(self.model)
        self.assertEqual(exp.expand("不存在的词"), [])


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tk = Tokenizer()
        model = CooccurrenceExpander.build_model(CORPUS, cls.tk)
        cls.pipeline = ExpansionPipeline(
            [DictionaryExpander(), CooccurrenceExpander(model, vocabulary=cls.tk.lexicon)],
            top_k=5, min_weight=0.3)

    def test_base_term_weight_one(self):
        out = self.pipeline.expand(["糖尿病"])
        self.assertEqual(out[0].term, "糖尿病")
        self.assertEqual(out[0].weight, 1.0)
        self.assertEqual(out[0].sources, ["query"])

    def test_top_k_and_threshold(self):
        out = self.pipeline.expand(["糖尿病"])
        self.assertLessEqual(len(out) - 1, 5)
        for item in out[1:]:
            self.assertGreaterEqual(item.weight, 0.3)

    def test_source_traceability(self):
        out = self.pipeline.expand(["糖尿病"])
        sources = {s for item in out for s in item.sources}
        self.assertIn("dictionary", sources)

    def test_no_duplicate_terms(self):
        out = self.pipeline.expand(["糖尿病", "血糖"])
        terms = [item.term for item in out]
        self.assertEqual(len(terms), len(set(terms)))

    def test_empty_query(self):
        self.assertEqual(self.pipeline.expand([]), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
