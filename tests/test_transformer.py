import unittest
from unittest.mock import patch
import torch
from sentiment.transformer import TransformerClassifier


class FakeTokenizer:
    def __call__(self, texts, **kwargs):
        return {"input_ids": torch.tensor([[len(t.split())] for t in texts])}


class FakeModel:
    def eval(self):
        return self

    def __call__(self, input_ids):
        return type("Output", (), {"logits": torch.cat([-input_ids, input_ids], dim=1).float()})()


class TransformerTest(unittest.TestCase):
    def test_inference_and_deletion(self):
        with patch("sentiment.transformer.AutoTokenizer.from_pretrained", return_value=FakeTokenizer()), patch(
                "sentiment.transformer.AutoModelForSequenceClassification.from_pretrained", return_value=FakeModel()):
            m = TransformerClassifier("local-fake", "fixed")
            self.assertEqual(m.predict([]), [])
            self.assertGreater(m.deletion_scores("good service", 1)[0][1], 0)
            with self.assertRaises(ValueError):
                m.predict(["x"], 0)
