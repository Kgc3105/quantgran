import importlib.util
import json
import unittest

import torch
import quantgran as qg
from quantgran.kv import _History, _pack, _unpack, _choose


class HistoryTests(unittest.TestCase):
    def test_prefix_tail_and_accounting(self):
        for bits in (4, 8, None):
            for recent in (0, 1, 5, 30):
                buf = _History(bits, qg.KVConfig(recent_tokens=recent), 14)
                states = torch.randn(2, 3, 32, 14).transpose(-1, -2)
                before = 0
                for step in (6, 1, 4, 3):
                    p = max(0, before - recent) if bits else 0
                    result = buf.append(states[:, :, before:before+step])
                    expected = states[:, :, :before+step].clone()
                    if p:
                        codes, scale = _pack(states[:, :, :p], bits)
                        expected[:, :, :p] = _unpack(codes, scale, bits, states.dtype)
                    torch.testing.assert_close(result, expected, rtol=0, atol=0)
                    before += step
                full = 2 * 3 * 14 * 32 * 4
                savings = 6 * max(0, 14-recent) * (32*4 - 32*bits//8 - 4) if bits else 0
                self.assertEqual(buf.stats()["stored_bytes"], full - savings)
                with self.assertRaises(qg.InvalidInputError):
                    buf.append(states[:, :, :1])

    def test_nibbles_zero_and_bounds(self):
        x = torch.tensor([[[[7., -7., 0., 1.]]]])
        q, s = _pack(x, 4)
        self.assertEqual(q.flatten().tolist(), [241, 137])
        torch.testing.assert_close(_unpack(q, s, 4, x.dtype), x)
        self.assertEqual(_choose(x * 0, 0)[0], 4)
        self.assertIsNone(_choose(torch.tensor([1., .313]), 0)[0])
        with self.assertRaises(qg.InvalidInputError):
            _pack(x[..., :3], 4)

    def test_bad_settings(self):
        for kw in (dict(key_bits=2), dict(value_bits=8.), dict(backend="auto"), dict(recent_tokens=-1),
                   dict(layer_bits=((1, 4, 8), (1, 4, 4))), dict(recent_tokens=True)):
            with self.assertRaises(qg.InvalidInputError):
                qg.KVConfig(**kw)

    @unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip and
                         importlib.util.find_spec("triton"), "requires Triton CUDA")
    def test_triton(self):
        for bits in (4, 8):
            for recent in (0, 3):
                a, b = [_History(bits, qg.KVConfig(recent_tokens=recent, backend=backend), 23)
                        for backend in ("torch", "triton")]
                for n in (9, 2, 1, 11):
                    x = torch.randn(2, 3, n, 96, device="cuda", dtype=torch.float16)
                    torch.testing.assert_close(a.append(x), b.append(x), atol=0, rtol=0)


@unittest.skipUnless(importlib.util.find_spec("transformers"), "requires transformers")
class KVIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import LlamaConfig, LlamaForCausalLM
        cfg = LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2, vocab_size=128,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=128)
        cls.model = LlamaForCausalLM(cfg).eval()
        cls.ids = torch.arange(32)[None, :]

    def test_generation_and_reuse(self):
        ids = self.ids
        with qg.inference_session(self.model, ids, backend="eager", new_tokens=6) as ref:
            ref_tokens = ref.generate(ids)
        with qg.kv_session(self.model, ids, new_tokens=6) as s:
            self.assertTrue(torch.equal(ref_tokens, s.generate(ids)))
        cfg = qg.KVConfig(8, 4, recent_tokens=4, layer_bits=((0, None, 8),))
        with qg.kv_session(self.model, ids, config=cfg, new_tokens=6) as s:
            out = s.generate(ids)
            s.generate(ids.flip(1))
            self.assertTrue(torch.equal(out, torch.cat(list(s.stream(ids)), -1)))
            stats = s.measurements["kv"]
            self.assertEqual(stats["layers"][0]["keys"]["compressed_tokens"], 0)
            self.assertEqual(stats["layers"][1]["values"]["compressed_tokens"], 33)
            self.assertLess(stats["stored_bytes"], stats["original_bytes"])
            json.dumps(stats)
        with self.assertRaises(qg.SessionError):
            s.generate(ids)

    def test_calibrate_single_token_and_bad_layer(self):
        plan = qg.plan_kv_cache(self.model, self.ids, recent_tokens=2)
        self.assertEqual(len(plan.rows), 2)
        with qg.kv_session(self.model, self.ids[:, :1], config=plan.config, new_tokens=4) as s:
            for _ in range(2):
                s.generate(self.ids[:, :1])
                self.assertEqual(s.measurements["kv"]["tokens"], 4)
        with self.assertRaises(qg.InvalidInputError):
            qg.plan_kv_cache(self.model, self.ids)
        with qg.kv_session(self.model, self.ids, config=qg.KVConfig(layer_bits=((8, 4, 4),))) as s:
            with self.assertRaises(qg.InvalidInputError):
                s.generate(self.ids)
