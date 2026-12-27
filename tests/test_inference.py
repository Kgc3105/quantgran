import unittest
from contextlib import nullcontext
from importlib.resources import files
from types import SimpleNamespace
from unittest.mock import patch

import torch

from quantgran import qwen_inference
from quantgran.inference import _options, _tune, _quality, _trace, _Eager
from quantgran._qwen_delta import _require, _reference


class SmallModel:
    config = SimpleNamespace(model_type="qwen3_5_text", max_position_embeddings=64)
    training = False
    is_loaded_in_4bit = True

    def get_input_embeddings(self):
        return SimpleNamespace(weight=torch.ones(1))

    def __call__(self, input_ids, past_key_values, **kwargs):
        pos = (past_key_values or 0) + input_ids.shape[1]
        pred = (input_ids[:, -1:] + pos) % 10
        return SimpleNamespace(logits=torch.nn.functional.one_hot(pred, 10).float(), past_key_values=pos)


class InferenceTests(unittest.TestCase):
    def test_delta_source_in_wheel(self):
        source = files("quantgran").joinpath("qwen_delta.cu").read_text(encoding="utf-8")
        for symbol in ("prepare35", "recurrent35", "gated35", "rms35"):
            self.assertIn(f"void {symbol}(", source)

    def setUp(self):
        self.ids = torch.tensor([[1, 2, 3]])
        self.model = SmallModel()

    def test_auto_cpu_eager_owns_output_and_resets(self):
        with qwen_inference(self.model, self.ids, new_tokens=4) as session:
            self.assertEqual(session.backend, "eager")
            a = session.generate(self.ids)
            b = session.generate(self.ids.flip(1))
            self.assertEqual(a.tolist(), [[6, 0, 5, 1]])
            self.assertNotEqual(b.tolist(), a.tolist())
            self.assertEqual(a.tolist(), session.generate(self.ids).tolist())
            with self.assertRaises(ValueError):
                session.generate(self.ids[:, :2])
        with self.assertRaises(RuntimeError):
            session.generate(self.ids)
        with qwen_inference(self.model, self.ids, new_tokens=1) as session:
            self.assertEqual(session.generate(self.ids).tolist(), [[6]])

    def test_validation(self):
        for count in (0, True, 64):
            with self.assertRaises(ValueError), qwen_inference(self.model, self.ids, new_tokens=count):
                self.fail()
        with self.assertRaises(ValueError), qwen_inference(self.model, self.ids, backend="unknown"):
            self.fail()

    def test_stream_owns_tokens_and_releases_session(self):
        with qwen_inference(self.model, self.ids, new_tokens=4) as session:
            expected = session.generate(self.ids)
            parts = list(session.stream(self.ids))
            self.assertTrue(torch.equal(torch.cat(parts, dim=1), expected))
            self.assertEqual(len({p.data_ptr() for p in parts}), 4)
            with self.assertRaises(ValueError):
                next(session.stream(self.ids.float()))
            active = session.stream(self.ids)
            self.assertEqual(next(active).item(), 6)
            with self.assertRaisesRegex(RuntimeError, "active"):
                session.generate(self.ids)
            with self.assertRaisesRegex(RuntimeError, "active"):
                next(session.stream(self.ids))
            active.close()
            self.assertTrue(torch.equal(session.generate(self.ids), expected))
            active = session.stream(self.ids)
            next(active)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            next(active)

    def test_packed_moe_options(self):
        self.model._quantgran_mixed = True
        self.model.get_input_embeddings = lambda: SimpleNamespace(weight=torch.ones(1).half())
        cfg = self.model.config = SimpleNamespace(model_type="qwen3_moe", hidden_act="silu", hidden_size=2048,
            num_experts_per_tok=8, num_experts=128, moe_intermediate_size=768, _attn_implementation="sdpa")
        gpu = SimpleNamespace(is_cuda=True, size=lambda i: 64, device="cuda")
        fast = ["eager", "moe", "moe_cached"]
        with patch("torch.cuda.get_device_capability", return_value=(7, 5)), patch("torch.version.hip", None):
            self.assertEqual(_options(self.model, self.ids, 3)["candidates"], ["eager"])
            self.assertEqual(_options(self.model, gpu, 3)["candidates"], fast + ["moe_graph"])
            self.assertEqual(_options(self.model, gpu, 1)["candidates"], fast)
            cfg.output_router_logits = True
            self.assertEqual(_options(self.model, gpu, 3)["candidates"], fast)
            cfg.model_type = "qwen3_5_moe_text"
            self.assertEqual(_options(self.model, gpu, 3)["candidates"], fast)
            cfg.num_experts = 512
            self.assertEqual(_options(self.model, gpu, 3)["candidates"], ["eager"])
            cfg.num_experts = 256
            cfg.num_experts_per_tok = 4
            self.assertEqual(_options(self.model, gpu, 3)["candidates"], ["eager"])

    def test_candidates_require_hardware_and_quantization(self):
        device = SimpleNamespace(is_cuda=True, size=lambda i: 4, device="cuda")
        self.model.parameters = lambda: []
        self.model.config = SimpleNamespace(model_type="qwen3_5_text", hidden_act="silu", hidden_size=2560,
            intermediate_size=9216, num_hidden_layers=32, layer_types=["linear_attention", "full_attention"],
            _attn_implementation="sdpa")
        with patch("torch.cuda.get_device_capability", return_value=(7, 5)), patch("torch.version.hip", None):
            self.assertIn("delta_norm", _options(self.model, device, 3)["candidates"])
            self.model.config = SimpleNamespace(model_type="qwen3", hidden_act="silu", hidden_size=5120,
                intermediate_size=17408, num_hidden_layers=40, num_attention_heads=40,
                num_key_value_heads=8, head_dim=128, attention_bias=False, layer_types=["full_attention"],
                _attn_implementation="sdpa")
            self.assertEqual(_options(self.model, device, 3)["candidates"], ["eager", "stock", "mlp", "attention"])
            self.model.is_loaded_in_4bit = False
            self.assertEqual(_options(self.model, device, 3)["candidates"], ["eager", "stock"])

    def test_reject_wrong_predictions(self):
        dec = _Eager(self.model)
        token, logits = _trace(dec, self.ids, 4)
        with self.assertRaisesRegex(ValueError, "prediction"):
            _quality(dec, self.ids, 4, (token + 1, logits))
        with self.assertRaisesRegex(ValueError, "output check"):
            _quality(dec, self.ids, 4, (token, logits.roll(1, -1)))

    def test_tuning_excludes_failed_paths_and_uses_medians(self):
        with patch("quantgran.inference._open", side_effect=lambda *args: nullcontext(_Eager(self.model))), \
                patch("quantgran.inference._time_requests", side_effect=[
                    [10, 10, 11], [8, 100, 8], RuntimeError("bad kernel"), [12, 1, 12]]):
            name, rows = _tune(self.model, self.ids, 4, 3, ["eager", "stock", "delta", "delta_norm"])
        self.assertEqual(name, "stock")
        self.assertEqual(rows["delta"]["error"], "bad kernel")
        self.assertEqual(rows["stock"]["quality"]["top1_agreement"], 1.)

    def test_bad_cache_layout(self):
        x = torch.ones(1, 4, 3, dtype=torch.half)
        _require(x, x.shape, x.device)
        for bad in (x.float(), x.transpose(1, 2), None):
            with self.assertRaises(ValueError):
                _require(bad, x.shape, x.device)

    def test_recurrent_reference_zero_keys(self):
        projected = torch.zeros(1, 1, 12352, dtype=torch.float16)
        history = torch.zeros(1, 8192, 4, dtype=torch.float16)
        state = torch.ones(1, 32, 128, 128)
        weights = torch.ones(8192, 1, 4).half(), torch.zeros(32), torch.zeros(32), torch.ones(128).half()
        y, h, s = _reference(projected, history, state, weights)
        self.assertFalse(y.any())
        self.assertFalse(h.any())
        torch.testing.assert_close(s, state * 0.5)
