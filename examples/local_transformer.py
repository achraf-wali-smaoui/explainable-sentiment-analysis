"""Exercise a real transformer with generated weights, without a model download."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from sentiment.transformer import TransformerClassifier
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer


def main():
    torch.manual_seed(3)
    torch.set_num_threads(1)
    with TemporaryDirectory() as directory:
        vocab = Path(directory) / "vocab.txt"
        vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\ngood\nservice\nslow\n", encoding="utf-8")
        tokenizer = BertTokenizer(vocab_file=str(vocab))
        tokenizer.save_pretrained(directory)
        config = BertConfig(vocab_size=len(tokenizer), hidden_size=16,
                            num_hidden_layers=1, num_attention_heads=2,
                            intermediate_size=32, num_labels=2)
        BertForSequenceClassification(config).save_pretrained(directory, safe_serialization=True)
        classifier = TransformerClassifier(directory, revision="local-fixture")
        scores = classifier.predict(["good service", "slow service"])
        if any(len(row) != 2 or abs(sum(row) - 1) > 1e-6 for row in scores):
            raise RuntimeError("probabilities are invalid")
        deletions = classifier.deletion_scores("good service", 1)
        if len(deletions) != 2:
            raise RuntimeError("deletion batch is incomplete")
        print(f"random-weight transformer: {len(scores)} probability rows; "
              f"{len(deletions)} word-deletion scores")


if __name__ == "__main__":
    main()
