import unittest

from quantgran import recommend


class SelectionTests(unittest.TestCase):
    results = {"a": dict(bpw=4.1, kl=0.4, perplexity=21),
               "b": dict(bpw=4.1, kl=0.5, perplexity=20),
               "c": dict(bpw=4.0, kl=0.6, perplexity=24)}

    def test_quality_budget_and_tie(self):
        self.assertEqual(recommend(self.results, max_kl=.6), "c")
        self.assertEqual(recommend(self.results, max_kl=.5), "a")
        self.assertEqual(recommend(self.results, max_kl=.5, max_perplexity=20), "b")
        self.assertIsNone(recommend(self.results, max_kl=.5, max_bpw=4))
        self.assertIsNone(recommend(self.results, max_kl=.1))

    def test_invalid_limits_and_measurements(self):
        with self.assertRaises(ValueError):
            recommend(self.results, max_kl=float("nan"))
        with self.assertRaises(ValueError):
            recommend({"bad": {"bpw": 4}}, max_kl=.5)
