import contextlib
import io
import json
import unittest
from unittest.mock import patch

import torch
import quantgran as qg


class DiagnosisTests(unittest.TestCase):
    def setUp(self):
        self.model = torch.nn.Linear(8, 3).eval()
        self.x = torch.randn(4, 8)

    def test_profile(self):
        report = qg.diagnose(self.model, {"input": self.x}, top_k=2)
        self.assertGreater(report["median_ms"], 0)
        self.assertTrue(0 < len(report["cpu"]) <= 2)
        self.assertLessEqual(sum(r["share_pct"] for r in report["cpu"]), 100.001)
        json.dumps(report, allow_nan=False)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            report.show()
        self.assertIn("median", out.getvalue())

    def test_no_profiler(self):
        with patch("torch.profiler.profile", side_effect=RuntimeError("disabled")):
            self.assertIn("disabled", qg.diagnose(self.model, self.x)["notes"][0])

    def test_validation(self):
        for kw in (dict(top_k=False), dict(repeats=0)):
            with self.assertRaises(qg.InvalidInputError):
                qg.diagnose(self.model, self.x, **kw)
        with self.assertRaises(qg.InvalidInputError):
            qg.diagnose(self.model.train(), self.x)
        for names in ((), ("bad",), ("compile", "compile")):
            with self.assertRaises(qg.InvalidInputError):
                qg.enhance(self.model.eval(), self.x, candidates=names)

    def test_compile(self):
        with patch("torch.compile", return_value=self.model) as compiler:
            with qg.enhance(self.model, self.x, backend="compile") as run:
                torch.testing.assert_close(run(self.x), self.model(self.x))
                self.assertTrue(run.report()["signatures"][0]["verified"])
                with self.assertRaises(qg.InvalidInputError):
                    run(self.x[:1])
            compiler.assert_called_once_with(self.model, fullgraph=True, dynamic=False)
            with qg.enhance(self.model, self.x, candidates=("compile",)) as run:
                self.assertEqual(set(run.report()["signatures"][0]["median_ms"]), {"compile", "eager"})

    def test_compile_failure(self):
        with patch("torch.compile", return_value=lambda x: self.model(self.x)):
            with qg.enhance(self.model, self.x, candidates=("compile",)) as run:
                row = run.report()["signatures"][0]
                self.assertIn("compile", row["failures"])
                self.assertEqual(row["backend"], "eager")
            with self.assertRaises(qg.SessionError):
                qg.enhance(self.model, self.x, backend="compile")
