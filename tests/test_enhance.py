"""CPU protocol tests and conditional CUDA integration tests."""
from contextlib import nullcontext
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import quantgran as qg

impl = importlib.import_module("quantgran.enhance")


class Pair(torch.nn.Module):
    def forward(self, x, y):
        return {"sum": x + y, "parts": (x * y, [x - y])}


class EnhanceTests(unittest.TestCase):
    def setUp(self):
        self.m = torch.nn.Linear(8, 4).eval()
        self.x = torch.randn(3, 8)

    def test_cpu_fallback_and_close(self):
        with qg.enhance(self.m, self.x) as run:
            result = run(self.x)
            torch.testing.assert_close(result, self.m(self.x))
            self.assertFalse(result.requires_grad)
            info = run.report()["signatures"][0]
            self.assertEqual(info["backend"], "eager")
            self.assertIn("CUDA", info["reason"])
            info["shapes"].clear()
            self.assertTrue(run.report()["signatures"][0]["shapes"])
            torch.testing.assert_close(run(self.x[:1]), self.m(self.x[:1]))
            self.assertEqual(run.report()["fallbacks"], 1)
        run.close()
        with self.assertRaises(qg.SessionError):
            run(self.x)
        self.assertFalse(self.m.training)

    def test_multiple_inputs(self):
        pair = Pair().eval()
        for ex in ((self.x, self.x), dict(x=self.x, y=self.x)):
            with qg.enhance(pair, ex) as run:
                result = run(*ex) if isinstance(ex, tuple) else run(**ex)
                torch.testing.assert_close(result, pair(self.x, self.x))

    def test_invalid(self):
        with self.assertRaises(qg.SessionError):
            qg.enhance(self.m, self.x, backend="cuda_graph")
        for bad in [dict(backend="wrong"), dict(repeats=True), dict(objective="unknown"), dict(verify=False)]:
            with self.assertRaises(qg.InvalidInputError):
                qg.enhance(self.m, self.x, **bad)
        for bad in [(), {}, [], (self.x, 3)]:
            with self.assertRaises(qg.InvalidInputError):
                qg.enhance(self.m, bad)
        run = qg.enhance(self.m, self.x)
        self.m.train()
        with self.assertRaises(qg.SessionError):
            run(self.x)
        with self.assertRaises(qg.InvalidInputError):
            qg.enhance(self.m, self.x)

    def fake_cuda(self, factory, graph_ms=1):
        for p in (patch.object(impl, "_eligible", return_value=None),
                  patch.object(torch.cuda, "device", return_value=nullcontext()),
                  patch.object(impl, "_Graph", side_effect=factory)):
            p.start()
            self.addCleanup(p.stop)
        p = patch.object(impl, "_time_pair", return_value={"eager": 2, "cuda_graph": graph_ms})
        self.addCleanup(p.stop)
        return p.start()

    def test_stale_candidate_falls_back(self):
        timing = self.fake_cuda(lambda m, a, k, d: lambda x: m(*a))
        with qg.enhance(self.m, self.x) as run:
            self.assertEqual(run.report()["signatures"][0]["backend"], "eager")
            torch.testing.assert_close(run(self.x+1), self.m(self.x+1))
        timing.assert_not_called()

    def test_tie_rejected(self):
        self.fake_cuda(lambda m, *args: m, 2)
        with qg.enhance(self.m, self.x) as run:
            self.assertEqual(run.report()["signatures"][0]["backend"], "eager")

    def test_fast_verified_candidate(self):
        self.fake_cuda(lambda m, *args: m)
        with qg.enhance(self.m, self.x, objective="throughput") as run:
            info = run.report()["signatures"][0]
            self.assertEqual(info["backend"], "cuda_graph")
            self.assertTrue(info["verified"])

    def test_dynamic_lru_and_strides(self):
        with qg.enhance(self.m, self.x, dynamic=True, max_shapes=2) as run:
            for x in (self.x[:1], self.x, self.x[:2]):
                torch.testing.assert_close(run(x), self.m(x))
            info = run.report()
            self.assertEqual(info["evictions"], 1)
            self.assertEqual([r["shapes"] for r in info["signatures"]], [[[3, 8]], [[2, 8]]])
            run(torch.randn(8, 3).t())
            self.assertEqual(run.report()["evictions"], 2)
            self.assertEqual(run.report()["fallbacks"], 0)
        for bad in [dict(dynamic="yes"), dict(max_shapes=False), dict(max_shapes=0),
                    dict(cache=1), dict(cache=""), dict(cache_key=None)]:
            with self.assertRaises(qg.InvalidInputError):
                qg.enhance(self.m, self.x, **bad)

    def test_cached_graph_recaptured_reverified_and_retimed(self):
        timing = self.fake_cuda(lambda m, *args: m)
        with tempfile.TemporaryDirectory() as td:
            def create():
                return qg.enhance(self.m, self.x, cache=td, repeats=7)
            with create() as first:
                self.assertTrue(first.report()["signatures"][0]["cache_written"])
            with create() as second:
                info = second.report()["signatures"][0]
                self.assertTrue(info["cache_hit"] and info["verified"])
                self.assertEqual(info["timing_repeats"], 3)
            self.assertEqual(timing.call_count, 2)
            with patch.object(impl, "_Graph", side_effect=lambda m, a, k, d: lambda x: m(*a)):
                with create() as third:
                    self.assertEqual(third.report()["signatures"][0]["backend"], "eager")
            self.assertEqual(timing.call_count, 2)

    def test_cached_eager_skips_capture_and_corruption_is_a_miss(self):
        timing = self.fake_cuda(lambda m, *args: m, graph_ms=3)
        with tempfile.TemporaryDirectory() as td:
            def check(x, namespace="a", model=None):
                with qg.enhance(self.m if model is None else model, x, cache=Path(td),
                                cache_key=namespace) as run:
                    return run.report()["signatures"][0]["cache_hit"]
            self.assertFalse(check(self.x))
            path, = Path(td).glob("*.json")
            self.assertEqual(set(json.loads(path.read_bytes())), {"schema", "key", "backend"})
            self.assertTrue(check(self.x))
            self.assertEqual(timing.call_count, 1)
            path.write_bytes(b"{")
            self.assertFalse(check(self.x))
            self.assertFalse(check(self.x[:1]))
            self.assertFalse(check(self.x, "b"))
            self.assertFalse(check(self.x, model=torch.nn.Linear(8, 5).eval()))
            with qg.enhance(self.m, self.x, cache=path) as run:
                self.assertFalse(run.report()["signatures"][0]["cache_written"])

    @unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip, "requires CUDA")
    def test_real_replay(self):
        x = self.x.cuda()
        m = Pair().eval()
        with qg.enhance(m, (x, x), backend="cuda_graph") as run:
            first = run(x, x)
            second = run(x+1, x-2)
            torch.testing.assert_close(first, m(x, x))
            torch.testing.assert_close(second, m(x+1, x-2))
        with qg.enhance(m, (x, x), backend="cuda_graph", dynamic=True, max_shapes=2) as run:
            for n in (3, 1, 2, 3):
                torch.testing.assert_close(run(x[:n], x[:n]), m(x[:n], x[:n]))
            self.assertEqual(run.report()["evictions"], 2)
