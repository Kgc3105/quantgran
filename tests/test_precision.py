import json
import unittest

import torch
from torch import nn
import quantgran as qg


class Precision(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(24)
        self.m = nn.Linear(64, 64).eval()
        self.x = torch.randn(8, 64)

    def plan(self, methods, **kwargs):
        return qg.plan(self.m, self.x, precision="auto", methods=methods, repeats=1,
                       candidates=(), objective="memory", max_relative_l2=.5,
                       max_layer_relative_l2=.5, validation_inputs=(self.x+1,), **kwargs)

    def test_real_formats_and_storage(self):
        original = self.m.weight.detach().clone()
        for method in ("uniform", "nf4", "int8", "gptq", "awq", "float16", "bfloat16"):
            with self.subTest(method=method), self.plan((method,)) as run:
                report = run.report()
                json.dumps(report, allow_nan=False)
                self.assertEqual(report["selected_layers"], {"": method}, report)
                self.assertLess(report["final_budget_bytes"], report["trials"][0]["resident_bytes"])
                test = self.x - .125
                out = run(test)
                if method in ("uniform", "nf4", "gptq", "awq"):
                    w = qg.pack_weight(original, method, calibration=self.x).dequantize()
                    torch.testing.assert_close(out, nn.functional.linear(test, w, self.m.bias), atol=1e-5, rtol=1e-4)
                self.assertEqual(out.dtype, test.dtype)
                self.assertFalse(out.requires_grad)
        torch.testing.assert_close(self.m.weight, original)
        self.assertFalse(self.m._forward_pre_hooks)

    def test_layer_gate_and_whole_output_gate(self):
        model = nn.Sequential(self.m, nn.ReLU(), nn.Linear(64, 16)).eval()
        with torch.no_grad():
            model[2].weight.fill_(1.)
        with qg.plan(model, self.x, precision="auto", methods=("uniform",), candidates=(),
                     objective="memory", max_layer_relative_l2=.0001, max_relative_l2=.001) as run:
            self.assertEqual(run.report()["selected_layers"], {"2": "uniform"})
        with qg.plan(self.m, self.x, precision="auto", methods=("int8",), candidates=(),
                     objective="memory", max_layer_relative_l2=.5, max_relative_l2=0) as run:
            self.assertEqual(run.selected, "eager")
            self.assertEqual(run.report()["trials"][1]["status"], "rejected")

    def test_fit_below_original_and_reject_unsafe_options(self):
        with self.plan(("int8",), max_memory_gib=9000/2**30) as run:
            self.assertEqual(run.report()["trials"][0]["status"], "budget")
            self.assertLess(run.report()["final_budget_bytes"], 9000)
        for kw in (dict(precision="auto"), dict(methods=()), dict(methods=("unknown",)),
                   dict(max_layer_relative_l2=-1.), dict(precision="unknown")):
            with self.assertRaises(qg.InvalidInputError):
                qg.plan(self.m, self.x, **kw)

    def test_shared_weights_and_hooks(self):
        m = nn.Sequential(self.m, self.m).eval()
        with qg.plan(m, self.x, precision="auto", max_relative_l2=.1, candidates=()) as run:
            self.assertEqual(run.report()["layer_calibration"], [])
        handle = self.m.register_forward_hook(lambda *a: None)
        try:
            with self.plan(("uniform",)) as run:
                self.assertIn("hooks", run.report()["calibration_error"])
                self.assertEqual(run.selected, "eager")
        finally:
            handle.remove()
