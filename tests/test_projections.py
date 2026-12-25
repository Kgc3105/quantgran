import json
from unittest import TestCase

import torch

from quantgran import compare_projections
from quantgran.compare_cli import render_comparison


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(12, 16)
        self.proj = torch.nn.Linear(16, 16)
        self.final = torch.nn.Linear(16, 12)

    def forward(self, input_ids, use_cache):
        return self.final(self.proj(self.emb(input_ids)).relu())


class ProjectionTests(TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.model = TinyModel().eval()
        self.cal = [torch.tensor([[2, 3, 7, 1, 0]])]
        self.val = [torch.tensor([[9, 3, 2, 5]])]

    def test_measured_costs_and_original_parameters(self):
        params = dict(self.model.named_parameters())
        snapshot = {k: v.detach().clone() for k, v in params.items()}
        result = compare_projections(self.model, ["proj.weight", "final.weight"],
                                     self.cal, self.val, group=8, max_tokens=3)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["baseline"]["positions"], 3)
        self.assertEqual(result["selected_weights"], 28 * 16)
        self.assertEqual(result["projections"]["proj.weight"]["calibration_positions"], 3)
        for method in ["gptq", "awq", "uniform", "nf4"]:
            trial = result["results"][method]
            self.assertEqual(trial["payload_bytes"], 28 * 16 + (128 if method == "awq" else 0))
            self.assertGreaterEqual(trial["kl"], 0.)
        self.assertFalse(self.model.proj._forward_pre_hooks)
        for name, value in self.model.named_parameters():
            self.assertIs(value, params[name])
            torch.testing.assert_close(value, snapshot[name])
        result["checkpoint_folder"] = "<checkpoint>"
        html = render_comparison(result)
        self.assertIn("&lt;checkpoint&gt;", html)
        self.assertIn("GPTQ", html)

    def test_data_free_comparison(self):
        result = compare_projections(self.model, ["proj.weight"], [], self.val,
                                     methods=["uniform", "nf4"], group=16)
        self.assertEqual(result["projections"]["proj.weight"]["calibration_positions"], 0)
        self.assertEqual(result["results"]["uniform"]["bpw"], 6.)

    def test_failure_cleanup(self):
        def fail(*args, **kwargs):
            raise RuntimeError("simulated failure")
        self.model.forward = fail
        with self.assertRaisesRegex(RuntimeError, "simulated failure"):
            compare_projections(self.model, ["proj.weight"], self.cal, self.val, group=8)
        self.assertFalse(self.model.proj._forward_pre_hooks)

    def test_rejects_invalid_inputs(self):
        for names in [[], ["proj.weight"] * 2, ["emb.weight"], ["proj.bias"]]:
            with self.assertRaises(ValueError):
                compare_projections(self.model, names, self.cal, self.val, group=8)
        with self.assertRaises(ValueError):
            compare_projections(self.model.train(), ["proj.weight"], self.cal, self.val, group=8)
