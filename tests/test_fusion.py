import unittest
from unittest.mock import patch

import torch
from torch import nn

import quantgran as qg


class Parallel(nn.Module):
    def __init__(self, bias=True):
        super().__init__()
        self.a = nn.Linear(8, 3, bias=bias)
        self.b = nn.Linear(8, 7, bias=bias)

    def forward(self, x):
        return self.a(x), self.b(input=x), self.a(x)


class Branch(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 1)
        self.bn = nn.BatchNorm2d(4)

    def forward(self, x):
        y = self.conv(x)
        return self.bn(y), y


class FusionTests(unittest.TestCase):
    def test_shared_projection_and_independent_outputs(self):
        for bias in (True, False):
            m = Parallel(bias).eval()
            x = torch.randn(3, 2, 8).transpose(0, 1)
            with qg.enhance(m, {"x": x}, backend="fusion", dynamic=True) as run:
                for value in (x, x + 1, x[0]):
                    out = run(x=value)
                    torch.testing.assert_close(out, m(value))
                    self.assertTrue(all(t.is_contiguous() for t in out))
                    self.assertNotEqual(out[0].data_ptr(), out[2].data_ptr())
                self.assertEqual(len(run.report()["signatures"]), 2)
                self.assertEqual(run.report()["signatures"][0]["fusions"][0]["modules"], ["a", "b", "a"])

    def test_fold(self):
        for dim in (1, 2, 3):
            conv = getattr(nn, f"Conv{dim}d")(2, 3, 1, bias=False)
            bn = getattr(nn, f"BatchNorm{dim}d")(3)
            bn.running_mean.fill_(0.75)
            m = nn.Sequential(conv, bn).eval()
            x = torch.randn(2, 2, *([4] * dim))
            with qg.enhance(m, x, backend="fusion") as run:
                torch.testing.assert_close(run(x), m(x))
                self.assertEqual(run.report()["signatures"][0]["fusions"][0]["pattern"], "conv_bn")
            self.assertIs(m[0], conv)
            self.assertIsNone(conv.bias)

    def test_fanout_hooks_and_no_match(self):
        x = torch.randn(1, 3, 5, 5)
        for m in (Branch(), nn.Sequential(nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4, track_running_stats=False))):
            with self.assertRaises(qg.SessionError):
                qg.enhance(m.eval(), x, backend="fusion")
        model = Parallel().eval()
        model.a.register_forward_hook(lambda *args: None)
        with qg.enhance(model, torch.randn(2, 8), candidates=("fusion",)) as run:
            self.assertIn("hooks", run.report()["signatures"][0]["failures"]["fusion"])

    def test_failed_compile_does_not_block_fusion(self):
        x = torch.randn(3, 8)
        model = Parallel().eval()
        with patch("torch.compile", side_effect=RuntimeError("unavailable")):
            with qg.enhance(model, x, candidates=("compile", "fusion")) as run:
                info = run.report()["signatures"][0]
                self.assertEqual(set(info["median_ms"]), {"fusion", "eager"})
                self.assertIn("compile", info["failures"])
                torch.testing.assert_close(run(x), model(x))
