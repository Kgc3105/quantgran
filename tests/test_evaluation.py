import json
import math
from types import SimpleNamespace
import unittest

import torch

from quantgran import compare_models, recommend


class Lookup(torch.nn.Module):
    def __init__(self, probabilities):
        super().__init__()
        self.table = torch.nn.Parameter(torch.tensor(probabilities).log())

    def forward(self, input_ids, use_cache):
        assert not use_cache
        return SimpleNamespace(logits=self.table[input_ids])


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.ref = Lookup([[.75, .25], [.5, .5]]).eval()
        self.uniform = Lookup([[.5, .5], [.5, .5]]).eval()
        self.samples = [torch.tensor([[0, 1]]), torch.tensor([[1, 0, 0, 0]])]

    def test_forward_direction_and_position_weighting(self):
        scores = compare_models(self.ref, {"u": self.uniform, "copy": self.ref},
                                iter(self.samples), bits_per_weight={"u": 4, "copy": 16})
        json.dumps(scores, allow_nan=False)
        results = scores["results"]
        expected = .75 * (.75 * math.log(1.5) + .25 * math.log(.5))
        self.assertAlmostEqual(results["u"]["kl"], expected)
        self.assertAlmostEqual(results["u"]["perplexity"], 2.)
        self.assertAlmostEqual(results["u"]["next_token_accuracy"], .75)
        self.assertAlmostEqual(scores["baseline"]["perplexity"], (.25 * .5 * .75**2)**(-.25))
        self.assertEqual(results["copy"]["kl"], 0)
        self.assertEqual(recommend(results, max_kl=.1), "u")
        self.assertEqual(recommend(results, max_kl=.01), "copy")

    def test_adapter_and_chunk_boundary(self):
        def adapter(input_ids, use_cache):
            return self.ref(input_ids, use_cache).logits
        samples = [torch.zeros(1, 66, dtype=torch.int32)]
        result = compare_models(self.ref, {"adapter": adapter}, samples)["results"]["adapter"]
        self.assertEqual(result["positions"], 65)
        self.assertEqual(result["kl"], 0.)
        self.assertNotIn("bpw", result)
        self.assertAlmostEqual(result["perplexity"], 1 / .75)

    def test_refuses_ambiguous_comparisons(self):
        for bad in [[], [torch.tensor([[0]])], [torch.zeros(2, 3)], [torch.tensor([[0, 2]])]]:
            with self.assertRaises(ValueError):
                compare_models(self.ref, {"x": self.uniform}, bad)
        with self.assertRaisesRegex(ValueError, "Vocabulary"):
            compare_models(self.ref, {"x": Lookup([[.1, .5, .4], [.3, .2, .5]]).eval()}, self.samples)
        with self.assertRaisesRegex(ValueError, "bits per weight"):
            compare_models(self.ref, {"x": self.uniform}, self.samples, bits_per_weight={})
        with self.assertRaisesRegex(ValueError, "eval"):
            compare_models(self.ref, {"x": self.uniform.train()}, self.samples)
