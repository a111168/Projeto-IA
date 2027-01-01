import unittest

from compare import estimate
from hypotheses import minus, mission, verdict


class TestHypotheses(unittest.TestCase):
    def test_estimate(self):
        value, margin = estimate([1, 2, 3, 4, 5])  # variance 2.5
        self.assertEqual(value, 3)
        self.assertAlmostEqual(margin, 1.96 * (2.5 / 5) ** 0.5)

    def test_verdict(self):
        results = [verdict(value, 2) for value in (3, 1, -1, -3)]
        self.assertEqual(results, ["confirmada", "inconclusiva", "inconclusiva", "refutada"])

    def test_missions_can_be_compared_one_by_one(self):
        first, again = (mission("easy", 5, "cooperative", 2) for _ in range(2))
        self.assertEqual(first, again)
        self.assertEqual(minus([3, 5], [1, 6]), [2, -1])


if __name__ == "__main__":
    unittest.main()
