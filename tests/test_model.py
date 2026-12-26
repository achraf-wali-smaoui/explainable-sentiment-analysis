import math
import unittest
from sentiment import NaiveBayes, calibrate


class TestSentiment(unittest.TestCase):
    def test_explanations_reconstruct_score(self):
        m = NaiveBayes().fit([("good happy", 1), ("bad sad", 0)])
        prior, terms = m.explain("good good bad")
        self.assertAlmostEqual(m.probability("good good bad"), calibrate(prior + sum(terms.values()), 1))
        self.assertGreater(m.probability("good"), m.probability("bad"))

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            calibrate(1, 0)
        with self.assertRaises(ValueError):
            NaiveBayes().fit([("good", 1)])
        with self.assertRaises(ValueError):
            NaiveBayes(math.nan)
        with self.assertRaises(ValueError):
            NaiveBayes().fit([("good", 1.0)])

    def test_temperature_preserves_direction(self):
        self.assertGreater(calibrate(3, 2), 0.5)
        self.assertLess(calibrate(-3, 2), 0.5)
