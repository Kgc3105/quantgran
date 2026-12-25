from contextlib import ExitStack
from importlib.resources import files
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from quantgran import qwen_nf4_decode
from quantgran.cuda_nf4 import _attention_wrappers, _buffers, _check_close, _eligible, _install, _wrapper, DecodeStats
from quantgran.packing import PackedWeight, _NF4


class KernelTests(unittest.TestCase):
    def test_source_in_distribution(self):
        source = files("quantgran").joinpath("qwen_nf4.cu").read_text(encoding="utf-8")
        self.assertIn("void gate_up(", source)
        self.assertIn("void down(", source)
        self.assertIn("void qkv(", source)
        self.assertIn("void attn_out(", source)

    def test_unsupported_model(self):
        with self.assertRaisesRegex(ValueError, "Qwen"):
            with qwen_nf4_decode(SimpleNamespace(training=False, config=SimpleNamespace(model_type="phi"))):
                self.fail("unexpected activation")

    def test_eligibility(self):
        one = torch.ones(1, 1, 1536, dtype=torch.float16)
        self.assertFalse(_eligible(one, one.device))
        with torch.inference_mode():
            self.assertTrue(_eligible(one, one.device))
            for x in (one.float(), one.repeat(2, 1, 1), one.reshape(2, 768),
                      torch.ones(1537, dtype=torch.float16)[1:].view(1, -1)):
                self.assertFalse(_eligible(x, one.device))

    def test_weight_format(self):
        w = torch.zeros(64, dtype=torch.uint8)
        state = SimpleNamespace(absmax=torch.ones(2), quant_type="nf4", nested=False,
                                blocksize=64, shape=(2, 64))
        w.quant_state = state
        layer = SimpleNamespace(weight=w, bias=None, compute_dtype=torch.float16)
        packed, scales = _buffers(layer, (2, 64), w.device)
        self.assertEqual(packed.data_ptr(), w.data_ptr())
        self.assertEqual(scales.data_ptr(), state.absmax.data_ptr())
        with patch.object(layer, "bias", torch.zeros(2, dtype=torch.float16)):
            self.assertEqual(len(_buffers(layer, (2, 64), w.device, bias=True)), 3)
            with self.assertRaises(ValueError):
                _buffers(layer, (2, 64), w.device)
        for key, val in (("nested", True), ("blocksize", 128), ("quant_type", "fp4"),
                         ("shape", (64, 2)), ("absmax", torch.ones(1))):
            with patch.object(state, key, val), self.assertRaises(ValueError):
                _buffers(layer, (2, 64), w.device)

    def test_kernel_word_layout_and_scales(self):
        # Reproduce the kernel's little-endian word offsets and per-lane scaling.
        gen = torch.Generator().manual_seed(7)
        for width in (1536, 8960):
            c = torch.randint(0, 256, (5, width // 2), dtype=torch.uint8, generator=gen)
            s = torch.rand(5, width // 64, generator=gen)
            x = torch.randn(width, generator=gen)
            expected = PackedWeight("nf4", c, s).dequantize() @ x
            words = c.view(torch.int32).long()
            idx = torch.stack([(words >> shift) & 15 for shift in (4, 0, 12, 8, 20, 16, 28, 24)], -1)
            sums = (torch.tensor(_NF4)[idx] * x.view(-1, 8)).sum(-1)
            actual = (sums * s[:, torch.arange(width // 8) >> 3]).sum(-1)
            self.assertLess(_check_close(actual, expected), 1e-5)
            with self.assertRaises(ValueError):
                _check_close(-actual, expected)

    def test_scoped_forward_and_prefill_fallback(self):
        mlp = torch.nn.Identity().eval()
        stats = DecodeStats()
        x = torch.ones(1, 1536, dtype=torch.float16)
        stream = SimpleNamespace(device=x.device, cuda_stream=4)
        replacement = _wrapper(mlp, lambda a, _: a + 1, lambda a, _: a * 2, stream, stats)
        with self.assertRaisesRegex(RuntimeError, "restore"):
            with ExitStack() as stack, torch.inference_mode(), patch("torch.cuda.current_device", return_value=None), patch("torch.cuda.current_stream", return_value=stream):
                _install(stack, mlp, replacement)
                torch.testing.assert_close(mlp(x), 4 * x)
                two = x.repeat(2, 1)
                torch.testing.assert_close(mlp(two), two)
                raise RuntimeError("restore")
        self.assertNotIn("forward", vars(mlp))
        self.assertEqual((stats.fused_calls, stats.fallback_calls), (1, 1))

    def test_attention_shares_input_and_restores(self):
        class Attention(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj, self.k_proj, self.v_proj, self.o_proj = [torch.nn.Identity() for _ in range(4)]

            def forward(self, hidden_states, fail=False):
                q = self.q_proj(hidden_states)
                if fail:
                    raise RuntimeError("attention interrupted")
                return self.o_proj(q), self.k_proj(hidden_states), self.v_proj(hidden_states)

        attn = Attention().eval()
        x = torch.ones(1, 1, 1536, dtype=torch.float16)
        stream = SimpleNamespace(device=x.device, cuda_stream=7)
        stats = DecodeStats()

        def qkv(a, handle):
            self.assertEqual(handle, 7)
            return torch.cat([a, a[..., :256] * 2, a[..., :256] * 3], -1)

        with ExitStack() as stack, torch.inference_mode():
            stack.enter_context(patch("torch.cuda.current_device", return_value=None))
            stack.enter_context(patch("torch.cuda.current_stream", return_value=stream))
            for layer, fn in _attention_wrappers(attn, qkv, lambda a, _: a + 3, stream, stats):
                _install(stack, layer, fn)
            q, k, v = attn(hidden_states=x)
            torch.testing.assert_close(q, x * 4)
            torch.testing.assert_close(k, x[..., :256] * 2)
            torch.testing.assert_close(v, x[..., :256] * 3)
            prefill = x.repeat(1, 3, 1)
            self.assertIs(attn(prefill)[0], prefill)
            self.assertEqual((stats.qkv_calls, stats.output_calls), (1, 1))
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                attn(x, fail=True)
            self.assertIs(attn.k_proj(x), x)
        self.assertIs(attn(x)[0], x)
