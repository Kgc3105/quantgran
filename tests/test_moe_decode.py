"""CPU checks for the grouped CUDA interface, without requiring CUDA or Transformers."""
from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from quantgran import moe_decode
from quantgran._moe import RoutedExperts
from quantgran.mixed import _MixedLinear, _pack
from quantgran.moe_cuda import MoEStats, _Grouped, _cache_attention, _descriptor, _layout


class MoEDecodeTests(unittest.TestCase):
    def test_attention_cache_restores_packed_layers_after_failure(self):
        block = torch.nn.Module()
        block.self_attn = torch.nn.Module()
        for dest, name in [(block.self_attn, "q_proj"), (block.self_attn, "k_proj"), (block, "other")]:
            base = torch.nn.Linear(64, 32, bias=False)
            codes, scales = _pack(base.weight.detach(), "nf4")
            setattr(dest, name, _MixedLinear(base, "nf4", codes, scales, torch.float16))
        model = torch.nn.Sequential(block).eval()
        x = torch.randn(3, 64).half()
        layers = (block.self_attn.q_proj, block.self_attn.k_proj)
        expected = [layer(x) for layer in layers]
        with self.assertRaisesRegex(RuntimeError, "cancel"), ExitStack() as stack:
            self.assertEqual(_cache_attention(model, stack, x.device), 2 * 64 * 32 * 2)
            self.assertNotIn("forward", vars(block.other))
            for layer, ref in zip(layers, expected):
                self.assertIn("forward", vars(layer))
                torch.testing.assert_close(layer(x), ref, rtol=0, atol=0)
            raise RuntimeError("cancel")
        for layer in layers:
            self.assertNotIn("forward", vars(layer))

    def test_prompt_route_workspace_and_partial_tiles(self):
        group = _Grouped.__new__(_Grouped)
        group.experts = SimpleNamespace(num_experts=128)
        group.stats, group.kernels, group.mid = MoEStats(), Mock(), 768
        group.desc, group.table = torch.empty(1), torch.empty(1)
        out = group._prompt(torch.empty(33, 2048).half(), torch.zeros(33, 8, dtype=torch.long),
                            torch.ones(33, 8))
        self.assertEqual(out.shape, (33, 2048))
        self.assertEqual(group.stats.prefill_calls, 1)
        route, gate, down, combine = group.kernels.call_args_list
        self.assertEqual(route.args[:2], ("route_prompt", 3))
        self.assertEqual(route.kwargs, {"count": 264})
        self.assertEqual([tuple(t.shape) for t in route.args[-3:]], [(130,), (128, 264), (137, 4)])
        self.assertEqual(gate.args[:2], ("prompt_gate_up", 137 * 24))
        self.assertEqual(down.args[:2], ("prompt_down", 137 * 64))
        self.assertEqual(combine.args[:2], ("prompt_combine", 33 * 16))

    def test_descriptor_storage_and_format_tags(self):
        base = torch.nn.Linear(64, 32, bias=False, dtype=torch.float16).eval()
        for tag, method in enumerate(("nf4", "uniform", "int8", "original")):
            with self.subTest(method=method):
                if method == "original":
                    layer = base
                    addresses = (base.weight.data_ptr(), 0, tag)
                else:
                    codes, scales = _pack(base.weight.detach(), method)
                    layer = _MixedLinear(base, method, codes, scales, torch.float16).eval()
                    addresses = (codes.data_ptr(), scales.data_ptr(), tag)
                desc, refs = _descriptor(layer, (32, 64), torch.device("cpu"))
                self.assertEqual(desc, addresses)
                self.assertEqual([t.data_ptr() for t in refs], [p for p in desc[:2] if p])

    def test_reject_invalid_packed_buffers(self):
        base = torch.nn.Linear(64, 32, bias=False)
        codes, scales = _pack(base.weight.detach(), "nf4")
        for data, factors, dtype in ((codes, scales.half(), torch.float16),
                                     (codes, scales, torch.bfloat16),
                                     (codes.T, scales, torch.float16),
                                     (codes[:, :-1], scales, torch.float16),
                                     (codes.to(torch.int8), scales, torch.float16)):
            layer = _MixedLinear(base, "nf4", data, factors, dtype).eval()
            with self.assertRaises(ValueError):
                _descriptor(layer, (32, 64), torch.device("cpu"))

    def test_pointer_table_order_and_layout(self):
        with torch.device("meta"):
            experts = RoutedExperts(SimpleNamespace(gate_up_proj=torch.empty(8, 1024, 2048),
                                    down_proj=torch.empty(8, 2048, 512), act_fn=torch.nn.SiLU()))
        # Share three weight tensors across the test experts to bound host memory.
        gate = torch.nn.Linear(2048, 512, bias=False, dtype=torch.float16)
        up = torch.nn.Linear(2048, 512, bias=False, dtype=torch.float16)
        down = torch.nn.Linear(512, 2048, bias=False, dtype=torch.float16)
        for i in range(8):
            expert = getattr(experts, str(i))
            expert.gate_proj, expert.up_proj, expert.down_proj = gate, up, down
        pointers, refs = _layout(experts.eval(), torch.device("cpu"))
        row = [v for m in (gate, up, down) for v in (m.weight.data_ptr(), 0, 3)]
        self.assertEqual(pointers, [8, 512] + row * 8)
        self.assertEqual(len(refs), 24)
        experts.act_fn = torch.nn.GELU()
        with self.assertRaisesRegex(ValueError, "SiLU"):
            _layout(experts, torch.device("cpu"))

    def test_context_rejects_incompatible_models(self):
        cfg = SimpleNamespace(model_type="qwen3_moe", num_experts_per_tok=8, hidden_act="silu", hidden_size=2048)
        embedding = torch.nn.Embedding(1, 2048)
        model = SimpleNamespace(training=False, config=cfg, _quantgran_mixed=True,
                                get_input_embeddings=lambda: embedding)
        with self.assertRaisesRegex(ValueError, "compute_dtype"), moe_decode(model):
            self.fail()
        embedding.half()
        with self.assertRaisesRegex(ValueError, "NVIDIA"), moe_decode(model):
            self.fail()
        cfg.num_experts_per_tok = 2
        with self.assertRaisesRegex(ValueError, "top-k"), moe_decode(model):
            self.fail()
        self.assertFalse(hasattr(model, "_quantgran_active"))

    def test_prefill_falls_back_and_closed_context_refuses_dispatch(self):
        group = _Grouped.__new__(_Grouped)
        group.experts = SimpleNamespace(training=False)
        group.active, group.stats, group.reference, group.prefill = True, MoEStats(), Mock(), False
        args = torch.empty(2, 2048), torch.zeros(2, 8, dtype=torch.long), torch.ones(2, 8)
        self.assertIs(group(*args), group.reference.return_value)
        self.assertEqual((group.stats.grouped_calls, group.stats.fallback_calls), (0, 1))
        group.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            group(*args)
        group.reference.assert_called_once_with(*args)
