"""Multinomial naive Bayes with additive token log-odds."""

import math
import re
from collections import Counter


def tokens(text):
    return re.findall(r"[a-z]+", text.lower())


class NaiveBayes:
    """Fit a binary bag-of-words classifier with additive smoothing."""
    def __init__(self, alpha=1.0):
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be positive and finite")
        self.alpha = alpha
        self.counts = [Counter(), Counter()]
        self.documents = [0, 0]
        self.vocabulary = set()

    def fit(self, examples):
        counts, documents, vocabulary = [Counter(), Counter()], [0, 0], set()
        for text, label in examples:
            if not isinstance(label, int) or label not in (0, 1):
                raise ValueError("binary labels required")
            words = tokens(text)
            counts[label].update(words)
            vocabulary.update(words)
            documents[label] += 1
        if not all(documents) or not vocabulary:
            raise ValueError("both classes and nonempty vocabulary required")
        self.counts, self.documents, self.vocabulary = counts, documents, vocabulary
        return self

    def explain(self, text):
        """Return the prior log-odds and each known token's contribution."""
        if not all(self.documents):
            raise ValueError("fit before prediction")
        total = sum(self.documents)
        prior = math.log(self.documents[1] / total) - math.log(self.documents[0] / total)
        contributions = {}
        words = Counter(tokens(text))
        denom = [sum(c.values()) + self.alpha * len(self.vocabulary) for c in self.counts]
        for word, count in words.items():
            if word not in self.vocabulary:
                continue
            contributions[word] = count * (
                math.log((self.counts[1][word] + self.alpha) / denom[1])
                - math.log((self.counts[0][word] + self.alpha) / denom[0]))
        return prior, contributions

    def probability(self, text, temperature=1):
        prior, contributions = self.explain(text)
        return calibrate(prior + sum(contributions.values()), temperature)


def calibrate(log_odds, temperature):
    if not math.isfinite(log_odds) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("finite score and positive temperature required")
    z = log_odds / temperature
    return 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))
