import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch

from quantgran import analyze_model, inspect_matrix, plan_model
from quantgran.__main__ import main, render
from quantgran.qwen35 import _remote


class Qwen35Tests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.config = {"model_type": "qwen3_5", "text_config": {
            "num_hidden_layers": 2, "layer_types": ["linear_attention", "full_attention"]}}
        self.write("config.json", self.config)
        self.weights = {
            "model.visual.blocks.0.extra.weight": torch.ones(3, 17),
            "mtp.layers.0.mlp.gate_proj.weight": torch.ones(2, 64),
            "model.language_model.embed_tokens.weight": torch.ones(4, 64),
        }
        for i, parts in enumerate([{"linear_attn": ["in_proj_qkv", "in_proj_a", "in_proj_b",
                                                   "in_proj_z", "out_proj"]},
                                   {"self_attn": ["q_proj", "k_proj", "v_proj", "o_proj"]}]):
            parts["mlp"] = ["gate_proj", "up_proj", "down_proj"]
            for component, projections in parts.items():
                for proj in projections:
                    name = f"model.language_model.layers.{i}.{component}.{proj}.weight"
                    self.weights[name] = torch.arange(128, dtype=torch.bfloat16).reshape(2, 64)
        self.file = self.path / "model.safetensors"
        save_file(self.weights, self.file)

    def write(self, name, data):
        (self.path / name).write_text(json.dumps(data), encoding="utf-8")

    def test_storage_and_filters(self):
        plan = plan_model(self.path, memory_budget="4GB")
        self.assertEqual(plan["components"], {"linear_attn": 5, "self_attn": 4, "mlp": 6})
        retained = (3 * 17 + 2 * 64 + 4 * 64) * 4
        self.assertEqual(plan["retained_bytes"], retained)
        self.assertEqual(plan["checkpoint_bytes"], retained + 15 * 128 * 2)
        self.assertEqual(plan["storage"][2]["bytes"], retained + 15 * (64 + 4))
        self.assertEqual(plan["budget_bytes"], 4_000_000_000)
        self.assertEqual(plan["highest_fitting_bits"], 8)
        result = analyze_model(self.path, layers=[0], components=["linear_attn"],
                               memory_budget="4GiB", max_relative_mse=0.01)
        self.assertEqual(result["budget_bytes"], 4 * 2**30)
        self.assertEqual(result["matrices"], 5)
        self.assertEqual(result["analyzed_bytes"], 5 * 128 * 2)
        self.assertEqual(result["storage"], plan["storage"])
        for row in result["rows"]:
            self.assertIn("layers.0.linear_attn.", row["name"])
            self.assertEqual(row["g64"], inspect_matrix(self.weights[row["name"]])["g64"])
        with contextlib.redirect_stdout(io.StringIO()) as output:
            result.show()
        self.assertIn("5 matrices", output.getvalue())

    def test_sharded_and_missing(self):
        mapping = {}
        for i in range(2):
            name = f"part{i}.safetensors"
            data = dict(list(self.weights.items())[i::2])
            save_file(data, self.path / name)
            mapping.update(dict.fromkeys(data, name))
        self.write("model.safetensors.index.json", {"weight_map": mapping})
        result = analyze_model(self.path)
        self.assertEqual(result["matrices"], 15)
        mapping["extra"] = "missing.safetensors"
        self.write("model.safetensors.index.json", {"weight_map": mapping})
        with self.assertRaisesRegex(ValueError, "Missing safetensors"):
            plan_model(self.path)

    def test_budget_and_error_are_distinct(self):
        result = analyze_model(self.path, layers=[0], components=["mlp"],
                               memory_budget="0.0000025GB", max_relative_mse=0.01)
        self.assertEqual(result["highest_fitting_bits"], 2)
        self.assertIn("No tested common width", result["width_summary"])
        self.assertIn("3 of 15", render(result, "test"))
        result = analyze_model(self.path, layers=[1], max_relative_mse=0)
        self.assertIn("every tested width", result["width_summary"])

    def test_reject_incomplete_or_corrupt_files(self):
        del self.weights["model.language_model.layers.0.mlp.up_proj.weight"]
        save_file(self.weights, self.file)
        with self.assertRaisesRegex(ValueError, "up_proj"):
            plan_model(self.path)
        self.file.write_bytes(self.file.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "length"):
            plan_model(self.path)

    def test_reject_invalid_choices(self):
        for opts in (dict(layers=[-1]), dict(layers=[True]), dict(layers=[]),
                     dict(components=["vision"]), dict(layers=[0], components=["self_attn"]),
                     dict(memory_budget="4"), dict(memory_budget="0GB"), dict(revision="main"),
                     dict(max_relative_mse=-1)):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                analyze_model(self.path, **opts)
        with self.assertRaises(ValueError):
            plan_model("Qwen/Qwen3.5-35B-A3B")
        self.config["model_type"] = "qwen3_5_moe"
        self.write("config.json", self.config)
        with self.assertRaisesRegex(ValueError, "dense"):
            plan_model(self.path)

    def test_remote_plan_reads_only_headers_and_pins_revision(self):
        raw = self.file.read_bytes()
        header_end = 8 + int.from_bytes(raw[:8], "little")
        requests = []
        rev = "a" * 40

        def fake(url, start=None, size=None):
            if "/api/models/" in url:
                return {"sha": rev, "siblings": [{"rfilename": "model.safetensors"}]}
            self.assertIn(f"/resolve/{rev}/", url)
            if url.endswith("config.json"):
                return self.config
            requests.append((start, size))
            return raw[start:start+size], len(raw)

        with patch("quantgran.qwen35._remote", side_effect=fake):
            plan = plan_model("Qwen/Qwen3.5-4B")
            self.assertEqual(plan["revision"], rev)
            self.assertEqual(requests, [(0, 8), (8, header_end - 8)])
            requests.clear()
            report = analyze_model("Qwen/Qwen3.5-4B", layers=[1], components=["mlp"])
            self.assertEqual(len(requests), 5)
            self.assertEqual(report["analyzed_bytes"], 3 * 256)

    def test_ignored_range_is_rejected_without_reading_body(self):
        with patch("quantgran.qwen35.urlopen") as call:
            response = call.return_value.__enter__.return_value
            response.status = 200
            with self.assertRaisesRegex(ValueError, "byte ranges"):
                _remote("https://huggingface.co/example", 0, 8)
            response.read.assert_not_called()

    def test_cli_plan_and_scan(self):
        out = self.path / "scan.json"
        page = self.path / "scan.html"
        args = ["--model", str(self.path), "--html", str(page), "--json", str(out)]
        with contextlib.redirect_stdout(io.StringIO()):
            main(args + ["--plan", "--memory-budget", "1GiB"])
            self.assertNotIn("rows", json.loads(out.read_text(encoding="utf-8")))
            self.assertIn("Header-only", page.read_text(encoding="utf-8"))
            main(args + ["--layers", "1", "--components", "self_attn"])
        report = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(report["matrices"], 4)
        report["model"] = "<model>"
        self.assertIn("&lt;model&gt;", render(report, "test"))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(args + ["--plan", "--layers", "0"])
