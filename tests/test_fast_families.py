"""Exercise the actual decoder on CPU, replacing only the Triton attention operation."""
import importlib.util
import unittest
from unittest.mock import patch

import torch
from quantgran.errors import InvalidInputError, SessionError
from quantgran.fast_kv import _DirectState, _layout, _probe
from quantgran.kv import _pack, _unpack, _KVDecoder, KVConfig


def reference(store, q, k, v, position, scratch, block, scale):
    if any(not t.is_contiguous() or t.dtype != torch.float16 for t in (q, k, v)):
        raise AssertionError("GPU kernel requires contiguous FP16 inputs")
    ring = store.recent_keys.size(1)
    pos = position.item()
    prefix = pos - ring + 1
    states = []
    for x, raw, codes, scales, bits in (
            (k, store.recent_keys, store.keys, store.ks, 8),
            (v, store.recent_values, store.values, store.vs, 4)):
        encoded, step = _pack(raw[:, prefix % ring], bits)
        codes[:, prefix].copy_(encoded)
        scales[:, prefix].copy_(step[:, 0])
        raw[:, pos % ring].copy_(x[0, :, 0])
        restored = _unpack(codes[:, :prefix], scales[:, :prefix, None], bits, x.dtype)
        recent = raw.index_select(1, torch.arange(prefix, pos+1) % ring)
        full = torch.cat((restored, recent), 1)
        states.append(full.repeat_interleave(q.size(1)//x.size(1), 0)[None])
    return torch.nn.functional.scaled_dot_product_attention(q, *states, scale=scale)


@unittest.skipUnless(importlib.util.find_spec("transformers"), "needs transformers")
class FamilyTests(unittest.TestCase):
    @torch.inference_mode()
    def test_hybrid_wide_heads_and_fixed_addresses(self):
        import transformers as hf
        cfg = hf.Qwen3_5TextConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
            num_key_value_heads=1, num_attention_heads=2, head_dim=256,
            max_position_embeddings=256, attn_implementation="sdpa",
            linear_num_key_heads=2, linear_num_value_heads=2,
            linear_key_head_dim=32, linear_value_head_dim=32,
            layer_types=["linear_attention"] * 3 + ["full_attention"])
        torch.manual_seed(71)
        model = hf.Qwen3_5ForCausalLM(cfg).half().eval()
        ids = torch.arange(17)[None]
        with patch("quantgran.fast_kv._compatible"), patch("quantgran.fast_kv._kernel", return_value=reference):
            with self.assertRaisesRegex(InvalidInputError, "256-wide"):
                _DirectState(model, ids, 8, 4, 128)
            state = _DirectState(model, ids, 8, 4, 64, causal_mask=True)
        self.assertEqual(state.storage_bytes, (25-4)*(256+128+8) + 5*256*4)
        ref = _KVDecoder(model, KVConfig(8, 4, 4), 25, {})
        forced, expected = _probe(ref, ids, 8)
        _, actual = _probe(state, ids, 8, forced)
        torch.testing.assert_close(actual, expected, atol=.002, rtol=.002)
        self.assertGreater(state.recurrent_bytes, 0)
        state.prefill(ids.flip(1))
        # Simulate a backend replacing its recurrent storage after graph capture.
        buffers = state.cache.layers[0].recurrent_states
        name = next(iter(buffers))
        buffers[name] = buffers[name].clone()
        with self.assertRaisesRegex(SessionError, "Recurrent cache moved"):
            state.prefill(ids)

    @torch.inference_mode()
    def test_prefill_decode_and_reset(self):
        import transformers as hf
        common = dict(vocab_size=128, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_key_value_heads=1, num_attention_heads=2,
                      head_dim=32, max_position_embeddings=256, attn_implementation="sdpa")
        torch.manual_seed(352)
        for family in ("Qwen2", "Llama", "Qwen3", "Qwen3_5"):
            with self.subTest(family=family):
                if family == "Qwen3_5":
                    cfg = hf.Qwen3_5TextConfig(**common, linear_num_key_heads=2, linear_num_value_heads=2,
                        linear_key_head_dim=32, linear_value_head_dim=32,
                        layer_types=["linear_attention", "full_attention"])
                else:
                    cfg = getattr(hf, family+"Config")(**common)
                m = getattr(hf, family+"ForCausalLM")(cfg).half().eval()
                ids = torch.arange(16)[None]
                self.assertEqual(_layout(m)[1], 32)
                ref = _KVDecoder(m, KVConfig(8, 4, 4), 24, {})
                with patch("quantgran.fast_kv._compatible"), patch("quantgran.fast_kv._kernel", return_value=reference):
                    direct = _DirectState(m, ids, 8, 4, 32, causal_mask=True)
                for prompt in (ids, ids.flip(1), ids):
                    # The kernel stand-in above explicitly repeats KV heads. On Torch 2.8
                    # native CPU GQA can select a different FP16 math path. Use the same
                    # expansion in this cache-layout comparison, including prefill.
                    with patch("transformers.integrations.sdpa_attention.use_gqa_in_sdpa",
                               new=lambda *args, **kwargs: False):
                        tokens, expected = _probe(ref, prompt, 8)
                    actual_tokens, actual = _probe(direct, prompt, 8, tokens)
                    torch.testing.assert_close(actual_tokens[0], tokens[0])
                    torch.testing.assert_close(actual, expected, atol=.002, rtol=.002)
                self.assertEqual(direct.recurrent_bytes > 0, family == "Qwen3_5")
                self.assertEqual(sum(s is None for s in direct.stores), int(family == "Qwen3_5"))
