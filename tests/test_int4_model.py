"""INT4 projection packing and simultaneous weight/cache decoding."""
import importlib.util
import unittest
import torch
import quantgran as qg
from quantgran.int4_model import _Int4Linear


class PackedProjection(unittest.TestCase):
    def test_projection(self):
        torch.manual_seed(71)
        layer = torch.nn.Linear(128, 11).eval()
        packed = _Int4Linear(layer)
        self.assertEqual(packed.codes.shape, (11, 64))
        self.assertEqual(packed.scales.shape, (11, 2))
        w = qg.pack_weight(layer.weight, "uniform").dequantize()
        for t in (1, 91):
            x = torch.randn(1, t, 128)
            torch.testing.assert_close(packed(x), torch.nn.functional.linear(x, w, layer.bias))
        with self.assertRaises(qg.InvalidInputError):
            packed.half()(x.half())

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "requires Transformers")
    @torch.inference_mode()
    def test_joint_decoding(self):
        import transformers as hf
        torch.manual_seed(631)
        for name in ("Llama", "Qwen2", "Qwen3", "Qwen3_5"):
            with self.subTest(family=name):
                cfg = dict(vocab_size=128, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                           num_key_value_heads=1, num_attention_heads=2, head_dim=64,
                           max_position_embeddings=1024, tie_word_embeddings=True)
                if name == "Qwen3_5":
                    config = hf.Qwen3_5TextConfig(**cfg, linear_num_key_heads=2, linear_num_value_heads=2,
                        linear_key_head_dim=64, linear_value_head_dim=64,
                        layer_types=["linear_attention", "full_attention"])
                else:
                    config = getattr(hf, name+"Config")(**cfg)
                original = getattr(hf, name+"ForCausalLM")(config).half().eval()
                packed = qg.pack_int4_model(original)
                self.assertIs(packed.lm_head.weight, packed.model.embed_tokens.weight)
                self.assertNotEqual(original.lm_head.weight.data_ptr(), packed.lm_head.weight.data_ptr())
                self.assertIsInstance(original.model.layers[0].mlp.down_proj, torch.nn.Linear)
                self.assertIsInstance(packed.model.layers[0].mlp.down_proj, _Int4Linear)
                self.assertFalse(any(isinstance(l, torch.nn.Linear) for l in packed.model.layers.modules()))
                ids = torch.arange(96)[None]
                with qg.fast_kv_session(packed, ids, new_tokens=8) as session:
                    expected = session.generate(ids)
                    torch.testing.assert_close(torch.cat(list(session.stream(ids)), dim=1), expected)
                with qg.kv_session(packed, ids, new_tokens=8, config=qg.KVConfig(8, 4, 64)) as check:
                    torch.testing.assert_close(check.generate(ids), expected)
                with self.assertRaises(qg.InvalidInputError):
                    qg.pack_int4_model(packed)
