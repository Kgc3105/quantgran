import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

import quantgran as qg
from quantgran.__main__ import main


class PackageTests(unittest.TestCase):
    def test_public_exports(self):
        for name in qg.__all__:
            self.assertTrue(hasattr(qg, name), name)
        self.assertRegex(qg.__version__, r"^\d+\.\d+\.\d+")

    def test_minimum_bits(self):
        x = torch.tensor([[0., 1., 2., 3.]])
        before = x.clone()
        self.assertEqual(qg.minimum_bits(x, candidates=[4, 3, 2, 3], group=None, max_relative_mse=0), 3)
        self.assertIsNone(qg.minimum_bits(x, candidates=[2], group=None, max_relative_mse=.01))
        self.assertEqual(qg.minimum_bits(torch.zeros(1, 64), max_relative_mse=0), 2)
        torch.testing.assert_close(x, before)

    def test_invalid_width_search(self):
        for limit in (True, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                qg.minimum_bits(torch.ones(1, 64), max_relative_mse=limit)
        for widths in ([], [0], [True], [2.5], [2, 17]):
            with self.assertRaises(ValueError):
                qg.minimum_bits(torch.ones(1, 64), max_relative_mse=1, candidates=widths)
        with self.assertRaises(ValueError):
            qg.minimum_bits(torch.ones(1, 63), max_relative_mse=1)
        with self.assertRaises(ValueError):
            qg.minimum_bits(torch.full((1, 64), float("nan")), max_relative_mse=1)

    def test_demo_cli_and_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = subprocess.run([sys.executable, "-m", "quantgran", "--demo", "--codebook",
                                  "--max-relative-mse", "0.01", "--json", str(Path(tmp) / "demo.json"),
                                  "--html", str(Path(tmp) / "demo.html")],
                                 capture_output=True, text=True, check=True)
            data = json.loads((Path(tmp) / "demo.json").read_text(encoding="utf-8"))
            self.assertEqual(json.loads(run.stdout)["matrices"], 2)
            self.assertEqual([r["minimum_bits_g64"] for r in data["rows"]], [4, 2])
            self.assertIn("Min bits G64", (Path(tmp) / "demo.html").read_text(encoding="utf-8"))

    def test_cli_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.safetensors"
            bad.write_bytes(b"bad")
            for args in ([], ["--demo", str(bad)], [str(bad)], [str(bad), "--pattern", "["]):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as result:
                    main(args)
                self.assertEqual(result.exception.code, 2)
                self.assertNotIn("Traceback", stderr.getvalue())
