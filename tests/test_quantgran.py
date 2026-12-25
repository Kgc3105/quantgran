import math
from pathlib import Path
import tempfile
import unittest

from safetensors.torch import save_file
import torch

from quantgran import analyze, inspect_matrix, matrices, simulate
from quantgran.__main__ import render


class DiagnosticTests(unittest.TestCase):
    def test_constant(self):
        row = inspect_matrix(torch.full((2, 64), -2.0))
        self.assertEqual(row["equivalent_bits"], 4)
        self.assertEqual(row["g64"]["relative_mse"], 0)

    def test_grouping_preserves_an_unaffected_block(self):
        x = torch.ones(1, 128)
        x[0, 0] = -70
        orig = x.clone()
        self.assertEqual(simulate(x)[0, 64], 0)
        self.assertEqual(simulate(x, group=64)[0, 64], 1)
        row = inspect_matrix(x)
        self.assertEqual(row["peak_value"], -70)
        self.assertEqual(row["rho_g64"], 35.5)
        self.assertAlmostEqual(row["tensor"]["relative_mse"], 127 / (4900 + 127))
        self.assertTrue(torch.equal(orig, x))

    def test_weighted_means_before_division(self):
        x = torch.ones(1, 128)
        x[0, 0] = 9
        result = analyze([("a", x), ("b", torch.ones(1, 64))])
        self.assertAlmostEqual(result["equivalent_bits"], 1 + math.log2(1 + 7 * 19 / 11))
        self.assertEqual(result["g64_int4_bpw"], 4.25)

    def test_undefined_ratio(self):
        x = torch.zeros(2, 64)
        self.assertIsNone(analyze([("zero", x)])["equivalent_bits"])
        self.assertTrue(torch.equal(simulate(x), x))
        x[0, 0] = 1
        self.assertIsNone(inspect_matrix(x)["rho_g64"])

    def test_invalid_inputs(self):
        for x in [torch.ones(2, 65), torch.ones(64), torch.ones(0, 64),
                  torch.full((1, 64), float("nan")), torch.ones(1, 64, dtype=torch.int8)]:
            with self.assertRaises(ValueError):
                inspect_matrix(x)
        with self.assertRaises(ValueError):
            analyze([])
        with self.assertRaises(ValueError):
            simulate(torch.ones(2, 64), bits=1)

    def test_shards_and_safe_html(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            x = torch.ones(1, 64, dtype=torch.bfloat16)
            key = "model.layers.0.<proj>.weight"
            save_file({key: x, "lm_head.weight": x.clone()}, path / "a.safetensors")
            save_file({"model.layers.1.proj.weight": x}, path / "b.safetensors")
            result = analyze(matrices(path))
            self.assertEqual(result["matrices"], 2)
            page = render(result, "<title>")
            self.assertIn("&lt;proj&gt;", page)
            self.assertNotIn("<proj>", page)
            save_file({key: x}, path / "c.safetensors")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                list(matrices(path))
