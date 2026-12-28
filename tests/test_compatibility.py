from importlib.resources import files
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch

from quantgran import analyze_model, inference_options, inference_session, plan_model
from quantgran._cuda_driver import GQA_SPECS
from quantgran.cuda_nf4 import _layout
from quantgran.gpu_check import gpu_check
from quantgran.inference import _options


def decoder(kind):
    cfg = SimpleNamespace(model_type=kind, hidden_act="silu", hidden_size=4096, intermediate_size=14336,
                          num_hidden_layers=32, num_attention_heads=32, num_key_value_heads=8, head_dim=128,
                          _attn_implementation="sdpa", max_position_embeddings=2048)
    return SimpleNamespace(training=False, config=cfg, is_loaded_in_4bit=True, parameters=lambda: [],
                           get_input_embeddings=lambda: SimpleNamespace(weight=torch.zeros(1)))


class CompatibilityTests(unittest.TestCase):
    def test_dense_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            weights = {f"model.layers.0.{name}_proj.weight": torch.ones(4, 64)
                       for name in ("mlp.gate", "mlp.up", "mlp.down", "self_attn.q",
                                    "self_attn.k", "self_attn.v", "self_attn.o")}
            weights["lm_head.weight"] = torch.zeros(2, 3)
            save_file(weights, path / "model.safetensors")
            for family in ("llama", "mistral", "qwen2", "qwen3"):
                config = dict(model_type=family, num_hidden_layers=1)
                (path / "config.json").write_text(json.dumps(config))
                result = analyze_model(path, components=["mlp"])
                self.assertEqual(result["model_type"], family)
                self.assertEqual(result["projection_count"], 7)
                self.assertEqual(result["matrices"], 3)
                self.assertEqual(result["retained_bytes"], 24)
            for bad in (dict(quantization_config={"bits": 4}), dict(model_type="mixtral"),
                        dict(layer_types=["linear_attention"]), dict(num_hidden_layers=True)):
                (path / "config.json").write_text(json.dumps(config | bad))
                with self.assertRaises(ValueError):
                    plan_model(path)

    def test_shared_kernels(self):
        src = files("quantgran").joinpath("llama_mistral.cu").read_text(encoding="utf8")
        self.assertEqual(GQA_SPECS, {"gate_up4096": (14336//4, 14336, 4), "down4096": (4096, 4096, 2),
                                    "qkv4096": (6144//4, 6144, 6), "out4096": (4096//4, 4096, 2)})
        for name in GQA_SPECS:
            self.assertIn(f"void {name}(", src)
        for kind in ("llama", "mistral"):
            model = decoder(kind)
            self.assertEqual(_layout(model), (kind.capitalize() + "MLP", "4096"))
            for key, bad in (("hidden_size", 2048), ("num_key_value_heads", 32), ("head_dim", 64),
                             ("hidden_act", "gelu"), ("num_hidden_layers", 30), ("intermediate_size", 11008)):
                with patch.object(model.config, key, bad), self.assertRaises(ValueError):
                    _layout(model)

    def test_cpu_and_unknown_families(self):
        ids = torch.tensor([[1, 2]])
        self.assertEqual(inference_options(decoder("llama"), ids)["candidates"], ["eager"])
        with self.assertRaises(ValueError), inference_session(decoder("unknown"), ids):
            self.fail()

    def test_gpu_eligibility(self):
        model = decoder("mistral")
        model.config.sliding_window = 8
        prompt = SimpleNamespace(is_cuda=True, size=lambda i: 4, device="cuda")
        with patch("torch.version.hip", None), patch("torch.cuda.get_device_capability") as cap:
            cap.return_value = (8, 9)
            self.assertEqual(_options(model, prompt, 5)["candidates"], ["eager", "stock", "mlp", "attention"])
            self.assertEqual(_options(model, prompt, 6)["candidates"], ["eager"])
            cap.return_value = (7, 0)
            self.assertEqual(_options(model, prompt, 5)["candidates"], ["eager", "stock"])
            cap.return_value = (9, 0)
            model.config.num_hidden_layers = 8
            self.assertEqual(_options(model, prompt, 5)["candidates"], ["eager", "stock"])

    def test_compilation_failure_is_reported_per_target(self):
        with patch("quantgran.gpu_check.compile_kernel", side_effect=[ValueError("unsupported"), b"abc"]):
            rows = gpu_check(targets=[70, 89])["targets"]
            self.assertFalse(rows[0]["compiled"])
            self.assertEqual(rows[1]["cubin_bytes"], 3)
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(gpu_check()["targets"], [])

    def test_runtime_cannot_be_simulated_by_offline_compilation(self):
        with self.assertRaises(ValueError):
            gpu_check(targets=[75], run=True)
        with self.assertRaises(ValueError):
            gpu_check(library="some.dll", run=True)
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(gpu_check(run=True)["targets"], [])

    def test_reports_late_failure_separately_from_compile(self):
        with patch("torch.cuda.is_available", return_value=True), patch("torch.version.hip", None), \
                patch("torch.cuda.device_count", return_value=2), \
                patch("torch.cuda.get_device_capability", return_value=(8, 6)), \
                patch("torch.cuda.get_device_name", return_value="test"), \
                patch("quantgran.gpu_check.compile_kernel", return_value=b"image"), \
                patch("quantgran.gpu_check._verify_device", side_effect=[
                    ValueError("mismatch"), {"attn_out": 0.0001}]):
            first, second = gpu_check(run=True)["targets"]
        self.assertTrue(first["compiled"])
        self.assertFalse(first["passed"])
        self.assertIn("mismatch", first["error"])
        self.assertTrue(second["passed"])
        self.assertEqual(second["index"], 1)
