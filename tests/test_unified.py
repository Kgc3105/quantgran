import importlib.util
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import quantgran as qg
from quantgran.errors import InvalidInputError, SessionError
from quantgran.unified import _select


class Tiny(torch.nn.Module):
    config = SimpleNamespace(model_type="llama", max_position_embeddings=64)

    def __init__(self):
        super().__init__()
        self.table = torch.nn.Embedding(8, 8)

    def get_input_embeddings(self):
        return self.table

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.table(input_ids), past_key_values=1)


class Unified(unittest.TestCase):
    def setUp(self):
        self.model = Tiny().eval()
        self.ids = torch.tensor([[1, 2, 3]])

    def test_loaded(self):
        with patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(qg.detect_hardware(self.model)["device"], "cpu")
        with qg.optimize(self.model, objective="balanced", new_tokens=4) as engine:
            self.assertIsNone(engine.summary()["backend"])
            ids = engine.generate(self.ids)
            self.assertEqual(tuple(ids.shape), (1, 4))
            self.assertTrue(torch.equal(ids, torch.cat(list(engine.stream(self.ids)), dim=1)))
            with engine.session(self.ids, max_new_tokens=2) as run:
                self.assertTrue(torch.equal(ids[:, :2], run.generate(self.ids)))
                with self.assertRaises(SessionError):
                    engine.generate(self.ids)
            report = engine.summary()
            json.dumps(report)
            self.assertEqual(report["backend"], "eager")
            report["hardware"].clear()
            self.assertEqual(engine.summary()["hardware"]["device"], "cpu")
        with self.assertRaises(SessionError):
            engine.generate(self.ids)

    def test_cancel_and_validate(self):
        with qg.optimize(self.model) as engine:
            stream = engine.stream(self.ids)
            next(stream)
            self.assertFalse(torch.is_inference_mode_enabled())
            stream.close()
            self.assertEqual(engine.generate(self.ids, max_new_tokens=1).numel(), 1)
            with self.assertRaises(InvalidInputError):
                engine.generate(self.ids, max_new_tokens=0)
        with self.assertRaises(InvalidInputError):
            qg.optimize(self.model, destination="ignored")
        with self.assertRaises(InvalidInputError):
            qg.optimize(self.model.train())

    @patch("quantgran.unified._tune")
    @patch("quantgran.unified.detect_hardware")
    @patch("quantgran.unified.inference_options")
    def test_recheck_memory_before_reuse(self, options, detect, tune):
        options.return_value = {"candidates": ["eager", "stock"]}
        detect.return_value = dict(device="cuda:0", total_bytes=8 << 30, reserved_bytes=2 << 30,
                                   allocated_bytes=2 << 30, free_bytes=4 << 30)
        tune.return_value = "eager", {"eager": {"raw_ms": [7], "peak_reserved_bytes": 3 << 30}}
        with qg.optimize(self.model, new_tokens=2) as engine:
            engine.generate(self.ids)
            engine.generate(self.ids)
            self.assertTrue(engine.summary()["reused"])
            tune.assert_called_once()
            detect.return_value["free_bytes"] = 0
            engine.generate(self.ids)
            self.assertFalse(engine.summary()["reused"])
            self.assertIn("Insufficient", engine.summary()["reason"])

    @patch("quantgran.unified._tune")
    def test_policy(self, tune):
        hw = dict(total_bytes=8 << 30, reserved_bytes=2 << 30,
                  allocated_bytes=2 << 30, free_bytes=4 << 30)
        def choose(goal):
            return _select(self.model, self.ids, 4, 3, goal, {"candidates": ["eager", "graph"]}, hw)[0]
        measurements = {"eager": {"raw_ms": [100]}, "graph": {"raw_ms": [96]}}
        tune.return_value = "graph", measurements
        self.assertEqual(choose("memory"), "eager")
        tune.assert_not_called()
        self.assertEqual(choose("balanced"), "eager")
        self.assertEqual(choose("throughput"), "graph")
        measurements["graph"]["raw_ms"] = [94]
        self.assertEqual(choose("balanced"), "graph")
        hw["free_bytes"] = 0
        self.assertEqual(choose("throughput"), "eager")
        self.assertEqual(tune.call_count, 3)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "needs transformers")
    def test_qwen(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=32,
            num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=1,
            intermediate_size=64, max_position_embeddings=64)).eval()
        with qg.inference_session(model, self.ids, new_tokens=3, backend="eager") as run:
            expected = run.generate(self.ids)
        with qg.optimize(model, objective="balanced") as engine:
            self.assertTrue(torch.equal(expected, engine.generate(self.ids, max_new_tokens=3)))
