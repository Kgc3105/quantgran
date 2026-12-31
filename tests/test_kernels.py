import unittest
from unittest.mock import patch
import torch
from torch import nn
import quantgran as qg
from quantgran.kernels import RotaryQK, TopKRouter
from quantgran._triton_fusion import rewrite, _Kernel
from quantgran._precision import _Packed


class Patterns(nn.Module):
    def __init__(self):
        super().__init__()
        self.act = nn.SiLU()
        self.router = TopKRouter(2)
        self.rope = RotaryQK()

    def forward(self, x, y, mask, q, k, c, s):
        z = self.act(x) * y
        a = torch.softmax(x.masked_fill(mask, -torch.inf), dim=-1)
        return z, a, self.router(z), self.rope(q, k, c, s)


class KernelTests(unittest.TestCase):
    def test_reference(self):
        w, ids = TopKRouter(3)(torch.tensor([[1., 3., 1., -9.]]))
        torch.testing.assert_close(ids, torch.tensor([[1, 0, 2]]))
        torch.testing.assert_close(w, torch.tensor([[3., 1., 1.]]).softmax(-1))
        x = torch.randn(1, 4, 3, 16)
        c = torch.zeros(1, 3, 16)
        q, k = RotaryQK()(x, x[:, :1], c, c+1)
        torch.testing.assert_close(q, torch.cat((-x[..., 8:], x[..., :8]), -1))
        torch.testing.assert_close(k, q[:, :1])
        with self.assertRaises(qg.InvalidInputError):
            TopKRouter(9)
        with self.assertRaises(qg.InvalidInputError):
            RotaryQK()(x, x, c[:, :1], c)

    def test_fx(self):
        m = Patterns().eval()
        gm, ops = rewrite(m)
        self.assertEqual([op["pattern"] for op in ops],
                         ["swiglu", "masked_softmax", "topk_router", "rotary_qk"])
        self.assertFalse(gm.training)

        def reference(op, *args):
            if op.kind == "swiglu":
                return nn.functional.silu(args[0]) * args[1]
            if op.kind == "masked_softmax":
                return args[0].masked_fill(args[1], -torch.inf).softmax(-1)
            return op.source(*args)

        q = torch.randn(1, 2, 3, 8)
        x = torch.randn(3, 8)
        inputs = x, x+1, x < -2, q, q, q[:, 0], q[:, 1]
        with patch.object(_Kernel, "forward", reference):
            torch.testing.assert_close(gm(*inputs), m(*inputs))

    def test_skip_fanout_and_inplace(self):
        class Unsafe(nn.Module):
            def forward(self, x, y):
                a = nn.functional.silu(x)
                return a, a*y, nn.functional.silu(x, inplace=True)*y
        with self.assertRaises(qg.SessionError):
            rewrite(Unsafe().eval())

    def test_cpu_and_composition(self):
        m = nn.Linear(64, 128).eval()
        x = torch.randn(1, 64)
        with qg.plan(m, x, candidates=("triton", "triton+cuda_graph")) as run:
            self.assertEqual(run.selected, "eager")
            self.assertIn("NVIDIA", run.report()["trials"][-1]["reason"])
        p = _Packed(m, "int8", x).eval()
        self.assertEqual(rewrite(p)[1][0]["pattern"], "packed_linear")
        self.assertEqual(rewrite(nn.Sequential(p).eval())[1][0]["pattern"], "packed_linear")

    @unittest.skipUnless(hasattr(nn, "RMSNorm"), "requires RMSNorm")
    def test_norm(self):
        class Residual(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = nn.RMSNorm(128)

            def forward(self, x, y):
                return self.norm(x + y)
        self.assertEqual(rewrite(Residual().eval())[1][0]["pattern"], "residual_norm")

    @unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip, "requires NVIDIA")
    def test_cuda(self):
        try:
            import triton
        except ImportError:
            self.skipTest("requires Triton")
        x = torch.randn(17, 71, device="cuda")
        with qg.plan(TopKRouter(3).eval(), x, candidates=("triton",)) as run:
            self.assertEqual(run.report()["trials"][1]["status"], "ok", run.report())
