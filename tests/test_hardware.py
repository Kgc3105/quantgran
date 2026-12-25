import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from quantgran import load_benchmark, recommend_hardware
from quantgran.hardware_cli import analyze_runs, main, render_hardware


def fixture(path, model="tiny"):
    path.mkdir()
    manifest = dict(mode="run", device="cuda", model=model, snapshot="rev", probe_names=["a", "b"],
                    environment=dict(gpu="test GPU", cuda_available=True))
    row = dict(prompt_tokens=4, decode_steps=3, repeats=3, warmup_runs=1, positions=10,
               prefill_ms=5, raw_prefill_ms=[5, 7, 4], decode_tokens_s=40,
               raw_decode_tokens_s=[40, 45, 39], allocated_before_forward_bytes=1024,
               peak_forward_allocated_bytes=3 * 2**30, peak_forward_reserved_bytes=4 * 2**30,
               linear4bit_modules=0, next_token_accuracy=.5, forward_kl=0, mean_nll=2)
    nf4 = dict(row, linear4bit_modules=2, next_token_accuracy=.4, forward_kl=.2,
               peak_forward_allocated_bytes=2**30, peak_forward_reserved_bytes=2 * 2**30,
               decode_tokens_s=30, raw_decode_tokens_s=[30, 31, 29])
    (path / "manifest.json").write_text(json.dumps(manifest))
    (path / "benchmark.json").write_text(json.dumps(dict(fp16=row, nf4=nf4)))
    return load_benchmark(path)


class HardwareTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "run1"
        self.run = fixture(self.path)

    def test_objectives_and_inclusive_limits(self):
        self.assertEqual(recommend_hardware(self.run)["selected"], "fp16")
        self.assertEqual(recommend_hardware(self.run, objective="memory")["selected"], "nf4")
        pick = recommend_hardware(self.run, max_gib=2, min_tokens_s=30, max_prefill_ms=5,
                                  min_accuracy=.4, max_kl=.2)
        self.assertEqual(pick["selected"], "nf4")
        self.assertEqual(pick["excluded"], {"fp16": ["max_gib"]})

    def test_no_match_uses_reserved_memory(self):
        result = recommend_hardware(self.run, max_gib=3, min_tokens_s=31, max_kl=.1, min_accuracy=.5)
        self.assertIsNone(result["selected"])
        self.assertEqual(result["excluded"]["fp16"], ["max_gib"])
        self.assertEqual(result["excluded"]["nf4"], ["min_tokens_s", "max_kl", "min_accuracy"])
        self.assertIsNone(recommend_hardware(self.run, max_prefill_ms=4)["selected"])

    def test_invalid_limits(self):
        for options in [dict(max_gib=-1), dict(max_kl=float("nan")), dict(objective="fake"),
                        dict(min_tokens_s=float("inf")), dict(min_accuracy=50), dict(max_gib=True)]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                recommend_hardware(self.run, **options)

    def test_rejects_bad_measurements(self):
        for key, value in (("positions", 9), ("prompt_tokens", 5), ("decode_steps", 100),
                           ("decode_tokens_s", 31), ("raw_prefill_ms", [5, 5]),
                           ("raw_prefill_ms", [5, 5, float("nan")]), ("peak_forward_reserved_bytes", 1),
                           ("linear4bit_modules", 0), ("next_token_accuracy", 1.1)):
            run = load_benchmark(self.path)
            run["benchmark"]["nf4"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                recommend_hardware(run)

    def test_partial_and_conflicting_downloads(self):
        (self.path / "nf4.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "disagrees"):
            load_benchmark(self.path)
        (self.path / "benchmark.json").write_text('{"fp16": {}}')
        with self.assertRaisesRegex(ValueError, "complete"):
            load_benchmark(self.path)

    def test_multiple_runs_remain_separate(self):
        fixture(self.root / "run2", "</script><script>alert(1)</script>")
        reports = analyze_runs(self.root, max_gib=2)
        self.assertEqual([r["run_id"] for r in reports], ["run1", "run2"])
        html = render_hardware(reports)
        self.assertEqual(html.count('<article id="run-'), 2)
        self.assertEqual(html.count('class="pick">NF4'), 2)
        self.assertIn('href="#run-2"', html)
        self.assertNotIn("<script>alert", html)
        self.assertIn("&lt;script&gt;", html)

    def test_separate_projection_experiment(self):
        methods = ("uniform", "nf4", "gptq", "awq")
        sample = dict(positions=10, kl_sum=.01)
        projection = dict(
            checkpoint_folder="rev", device="cuda", calibration=["a"], evaluation=["b"],
            baseline=dict(positions=10, next_token_accuracy=.5, perplexity=math.exp(2),
                          samples=[dict(positions=10)]),
            projections={"block.<test>": dict(shape=[2, 64], methods={
                name: dict(payload_bytes=72) for name in methods})},
            results={name: dict(positions=10, kl=.001, samples=[sample], bpw=4.5,
                                payload_bytes=72) for name in methods},
            group=64, selected_weights=128, nf4_backend="torch")
        file = self.path / "projections.json"
        file.write_text(json.dumps(projection))
        reports = analyze_runs(self.root, max_kl=.01, max_gib=2)
        self.assertIsNone(reports[0]["selected"])
        self.assertEqual(reports[0]["projection_check"]["methods"]["nf4"]["kl"], .001)
        page = render_hardware(reports)
        self.assertIn("block.&lt;test&gt;", page)
        self.assertIn("GPTQ", page)
        for key, value in (("checkpoint_folder", "other"), ("selected_weights", 64),
                           ("evaluation", ["x"])):
            file.write_text(json.dumps({**projection, key: value}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                load_benchmark(self.path)
        projection["results"]["awq"]["kl"] = .05
        file.write_text(json.dumps(projection))
        with self.assertRaisesRegex(ValueError, "awq"):
            load_benchmark(self.path)

    def test_cli_roundtrip(self):
        dest = self.root / "summary.json"
        page = self.root / "page.html"
        main([str(self.path), "--max-gib", "2", "--json", str(dest), "--html", str(page)])
        report, = json.loads(dest.read_text())
        self.assertEqual(report["selected"], "nf4")
        self.assertIn("NF4", page.read_text(encoding="utf-8"))
