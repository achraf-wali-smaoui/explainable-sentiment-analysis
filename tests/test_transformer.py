import unittest
from importlib.util import find_spec
from unittest.mock import patch

HAS_TRANSFORMER = all(find_spec(name) is not None for name in ("torch", "transformers"))
if HAS_TRANSFORMER:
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


@unittest.skipUnless(HAS_TRANSFORMER, 'install the "transformer" extra')
class TransformerTest(unittest.TestCase):
    def test_inference_and_deletion(self):
        with patch("sentiment.transformer.AutoTokenizer.from_pretrained", return_value=FakeTokenizer()), patch(
                "sentiment.transformer.AutoModelForSequenceClassification.from_pretrained", return_value=FakeModel()):
            m = TransformerClassifier("local-fake", "fixed")
            self.assertEqual(m.predict([]), [])
            self.assertEqual(m.predict(iter(())), [])
            with self.assertRaises(TypeError):
                m.predict("not a batch")
            self.assertGreater(m.deletion_scores("good service", 1)[0][1], 0)
            with self.assertRaises(ValueError):
                m.predict(["x"], 0)
