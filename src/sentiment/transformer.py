"""Pretrained classifier inference and word-deletion sensitivity."""

import math
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class TransformerClassifier:
    def __init__(self, model_id, revision, max_length=128):
        if not model_id or not revision or max_length < 1:
            raise ValueError("explicit model ID, revision and positive length required")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, revision=revision, trust_remote_code=False
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_id, revision=revision, trust_remote_code=False, use_safetensors=True
        )
        self.model.eval()
        self.max_length = max_length

    def predict(self, texts, temperature=1.0):
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not texts:
            return []
        inputs = self.tokenizer(list(texts), padding=True, truncation=True,
                                max_length=self.max_length, return_tensors="pt")
        with torch.inference_mode():
            return torch.softmax(self.model(**inputs).logits / temperature, dim=-1).tolist()

    def deletion_scores(self, text, label_index):
        words = text.split()
        if len(words) > self.max_length:
            raise ValueError("too many words for one deletion batch")
        probabilities = self.predict([text] + [" ".join(words[:i] + words[i+1:])
                                                for i in range(len(words))])
        if not 0 <= label_index < len(probabilities[0]):
            raise ValueError("invalid label index")
        baseline = probabilities[0][label_index]
        return [(word, baseline - probabilities[i+1][label_index]) for i, word in enumerate(words)]
