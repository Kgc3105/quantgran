import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from quantgran import qwen_decode_graph
from quantgran.decode_graph import _DecodeState


class FakeCache:
    def __init__(self, config, max_cache_len):
        self.size = max_cache_len

    def reset(self):
        self.position = 0


class FakeQwen:
    training = False

    def __init__(self, kind):
        self.config = SimpleNamespace(model_type="qwen2", layer_types=["full_attention"],
                                      _attn_implementation=kind, max_position_embeddings=12)

    def get_input_embeddings(self):
        return SimpleNamespace(weight=torch.ones(1, dtype=torch.float16))

    def __call__(self, input_ids, position_ids, attention_mask, past_key_values, **kwargs):
        if self.config.model_type == "qwen3_5_text" and attention_mask["linear_attention"] is not None:
            raise AssertionError("Unpadded recurrent inputs should have no mask")
        cache = past_key_values
        positions = torch.arange(input_ids.size(1)) + cache.position
        torch.testing.assert_close(position_ids[0], positions)
        if self.config.model_type == "qwen3_moe":
            assert isinstance(attention_mask, torch.Tensor)
            mask = attention_mask[0, 0]
        else:
            mask = attention_mask["full_attention"][0, 0]
        valid = mask if mask.dtype == torch.bool else mask == 0
        torch.testing.assert_close(valid, torch.arange(cache.size) <= positions[:, None])
        cache.position += input_ids.size(1)
        token = (input_ids[:, -1:] + 1) % 8
        return SimpleNamespace(logits=torch.nn.functional.one_hot(token, 8).float())


class DecodeGraphTests(unittest.TestCase):
    def test_moe_tensor_mask_and_reset(self):
        with patch.dict(sys.modules, transformers=SimpleNamespace(StaticCache=FakeCache)):
            for kind in ("eager", "sdpa"):
                model = FakeQwen(kind)
                model.config.model_type = "qwen3_moe"
                ids = torch.tensor([[1, 2, 3]])
                state = _DecodeState(model, ids, 2)
                for prompt in (ids, ids.flip(1), ids):
                    self.assertEqual(state.prefill(prompt).item(), prompt[0, -1].item() + 1)
                    self.assertEqual(state.step().item(), prompt[0, -1].item() + 2)
                model.config.sliding_window = 4
                with self.assertRaisesRegex(ValueError, "full attention"):
                    _DecodeState(model, ids, 2)

    def test_hybrid_prompts_and_layout(self):
        with patch.dict(sys.modules, transformers=SimpleNamespace(StaticCache=FakeCache)):
            for kind in ("eager", "sdpa"):
                model = FakeQwen(kind)
                model.config.model_type = "qwen3_5_text"
                ids = torch.tensor([[1, 2, 3]])
                with self.assertRaisesRegex(ValueError, "hybrid"):
                    _DecodeState(model, ids, 2)
                model.config.layer_types = ["linear_attention", "full_attention"]
                state = _DecodeState(model, ids, 2)
                for prompt in (ids, ids.flip(1), ids):
                    self.assertEqual(state.prefill(prompt).item(), prompt[0, -1].item() + 1)
                    self.assertEqual(state.step().item(), prompt[0, -1].item() + 2)

    def test_reuse_and_bounds(self):
        with patch.dict(sys.modules, transformers=SimpleNamespace(StaticCache=FakeCache)):
            for kind in ("eager", "sdpa"):
                prompt = torch.tensor([[1, 2, 3]])
                state = _DecodeState(FakeQwen(kind), prompt, 3)
                for _ in range(2):
                    self.assertEqual(state.prefill(prompt).item(), 4)
                    self.assertEqual(state.step().item(), 5)
                    self.assertEqual(state.step(torch.tensor([[6]])).item(), 7)
                    self.assertEqual(state.step().item(), 0)
                    with self.assertRaisesRegex(ValueError, "capacity"):
                        state.step()
                with self.assertRaises(ValueError):
                    state.prefill(prompt[:, :2])
                state.closed = True
                with self.assertRaisesRegex(RuntimeError, "context"):
                    state.prefill(prompt)

    def test_requires_cuda(self):
        with self.assertRaisesRegex(ValueError, "CUDA"):
            with qwen_decode_graph(None, torch.tensor([[1, 2]])):
                self.fail("CPU graph capture should fail")
