import contextlib
import io
import json
import unittest
from unittest.mock import patch

import torch
from torch import nn
import quantgran as qg


class Pair(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(8, 8)
        self.b = nn.Linear(8, 4)

    def forward(self, x):
        return {"a": self.a(x), "b": [self.b(x), x > 0]}


class Planning(unittest.TestCase):
    def setUp(self):
        self.m = Pair().eval()
        self.x = torch.randn(3, 8)

    def test_report_and_use(self):
        with qg.plan(self.m, {"x": self.x}, objective="throughput", repeats=2) as p:
            torch.testing.assert_close(p(x=self.x), self.m(self.x))
            r = p.report()
            self.assertEqual(r["calls_per_sample"], 10)
            self.assertEqual(r["validation_count"], 2)
            self.assertEqual([t["name"] for t in r["trials"] if t["status"] == "ok"], ["eager", "fusion"])
            json.dumps(r, allow_nan=False)
            r["trials"].clear()
            with contextlib.redirect_stdout(io.StringIO()) as out:
                p.show()
            self.assertIn("fusion", out.getvalue())
            with self.assertRaises(qg.InvalidInputError):
                p(x=self.x[:1])
        with self.assertRaises(qg.SessionError):
            p(x=self.x)

    def test_budget_and_objectives(self):
        size = sum(t.numel()*4 for t in self.m.parameters()) + self.x.numel()*4
        with self.assertRaises(qg.BudgetError):
            qg.plan(self.m, self.x, max_memory_gib=(size-1)/2**30)
        with qg.plan(self.m, self.x, max_memory_gib=size/2**30) as p:
            self.assertEqual(p.selected, "eager")
            self.assertEqual(p.report()["trials"][2]["status"], "budget")
        with patch("quantgran.planner._measure", side_effect=[3., 1., 1.] * 2):
            with qg.plan(self.m, self.x, candidates=("fusion",)) as p:
                self.assertEqual(p.selected, "fusion")
            with qg.plan(self.m, self.x, candidates=("fusion",), objective="memory") as p:
                self.assertEqual(p.selected, "eager")

    def test_quality_and_pipeline_order(self):
        with patch("torch.compile", side_effect=lambda m, **kw: m) as compiler:
            with qg.plan(self.m, self.x, candidates=("fusion+compile",)) as p:
                self.assertIn("fusions", p.report()["trials"][1])
                self.assertIsInstance(compiler.call_args.args[0], torch.fx.GraphModule)
        with patch("torch.compile", return_value=lambda x: self.m(self.x)):
            with qg.plan(self.m, self.x, candidates=("compile",),
                         validation_inputs=(self.x+1,), max_relative_l2=.001) as p:
                self.assertEqual(p.selected, "eager")
                self.assertEqual(p.report()["trials"][1]["status"], "rejected")

    def test_validation(self):
        for kw in (dict(candidates=("bad",)), dict(max_relative_l2=float("nan")),
                   dict(objective="unknown"), dict(max_memory_gib=False), dict(repeats=0),
                   dict(validation_inputs=(self.x[:1],))):
            with self.assertRaises(qg.InvalidInputError):
                qg.plan(self.m, self.x, **kw)
        with self.assertRaises(qg.InvalidInputError):
            qg.plan(self.m.train(), self.x)

    @unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip, "requires CUDA")
    def test_fused_graph(self):
        m, x = self.m.cuda(), self.x.cuda()
        with qg.plan(m, x) as p:
            self.assertEqual(p.report()["trials"][-1]["status"], "ok")
            torch.testing.assert_close(p(x+1), m(x+1))
