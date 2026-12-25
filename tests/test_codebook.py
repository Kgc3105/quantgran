from itertools import combinations
import json
import unittest

import numpy as np
import torch

from quantgran import analyze, inspect_codebook, optimal_codebook, simulate_codebook
from quantgran.__main__ import render


class CodebookTests(unittest.TestCase):
    def test_optimum_against_exhaustive_partitions(self):
        rng = np.random.default_rng(4)
        for _ in range(12):
            x = np.sort(rng.integers(-8, 9, size=10)).astype(float)
            for k in (1, 2, 3, 4):
                costs = [sum(np.sum((part - part.mean())**2) for part in np.split(x, cuts))
                         for cuts in combinations(range(1, len(x)), k - 1)]
                result = optimal_codebook(torch.tensor(x).view(2, 5), k)
                self.assertAlmostEqual(result["sse"], min(costs), places=9)
                self.assertLessEqual(len(result["levels"]), k)

    def test_signed_extremes_and_cost(self):
        # Enough repeated bulk values to make sacrificing a level costlier than
        # rounding a spike of 250, but less costly than rounding one of 2000.
        bulk = torch.arange(-32, 33, dtype=torch.float32).repeat(6000)
        for peak, expect in [(250, False), (2000, True)]:
            x = torch.cat([bulk, torch.tensor([peak])]).reshape(1, -1)
            for signed in (x, -x):
                result = inspect_codebook(signed)
                self.assertTrue(result["spiky"])
                self.assertIs(result["predicted_reach"], expect)
                self.assertIs(result["reaches_extremes"], expect)
                y = simulate_codebook(signed, result["levels"])
                ratio = ((signed - y).square().sum() / signed.square().sum()).item()
                self.assertAlmostEqual(result["relative_mse"], ratio, places=7)

    def test_undefined_and_small_grids(self):
        for x in (torch.zeros(1, 64), torch.ones(1, 64)):
            result = analyze([("<layer>", x)], codebook=True)
            json.dumps(result, allow_nan=False)
            self.assertEqual(result["codebook"]["eligible"], 0)
            self.assertIn("&lt;layer&gt;", render(result, "Test"))
            self.assertEqual(result["rows"][0]["codebook"]["relative_mse"], 0)
        with self.assertRaises(ValueError):
            optimal_codebook(torch.arange(65537).float().reshape(1, -1))

    def test_matched_budget_and_ties(self):
        x = torch.ones(1, 20000)
        x[0, :3] = torch.tensor([3., -3., 5.])
        y = simulate_codebook(x, [0], ppm=100)
        self.assertEqual(y.nonzero().tolist(), [[0, 0], [0, 2]])
        args = dict(levels=[0], ppm=100, random_seed=42)
        a = simulate_codebook(x, **args)
        self.assertTrue(torch.equal(a, simulate_codebook(x, **args)))
        self.assertEqual(a.count_nonzero().item(), 2)
        self.assertEqual(x.count_nonzero().item(), 20000)
        with self.assertRaises(ValueError):
            simulate_codebook(x, [1, -1])
        with self.assertRaises(ValueError):
            simulate_codebook(x, [0], ppm=-1)

    def test_storage_counts_each_matrix(self):
        x = torch.ones(1, 64)
        summary = analyze([("a", x), ("b", x)], codebook=True)["codebook"]
        self.assertEqual(summary["storage"]["10"]["exceptions"], 2)
        self.assertEqual(summary["storage"]["10"]["bpw"], 4 + (256 + 32 + 48) / 64)
