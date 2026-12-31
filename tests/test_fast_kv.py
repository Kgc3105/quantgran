import importlib.util
import unittest
from unittest.mock import patch
import torch
import quantgran as qg
from quantgran.fast_kv import _Store, _tune
from quantgran.kv import _pack, _unpack


class DirectTests(unittest.TestCase):
    def test_recent_slots_and_split_reduction(self):
        torch.manual_seed(217)
        length, recent, extra = 43, 7, 21
        store = _Store(torch.device("cpu"), 2, 32, length + extra, recent)
        ks, vs = torch.randn(2, 1, 2, length + extra, 32).half()
        store.prefill(ks[:, :, :length], vs[:, :, :length])
        self.assertEqual(store.nbytes(), 2*((length+extra-recent)*(32+16+8)+(recent+1)*32*4))
        for pos in range(length, length+extra):
            p = pos-recent
            reconstructed = []
            for data, ring, codes, scales, bits in (
                    (ks, store.recent_keys, store.keys, store.ks, 8),
                    (vs, store.recent_values, store.values, store.vs, 4)):
                old = ring[:, (pos+1) % (recent+1)]
                torch.testing.assert_close(old, data[0, :, p])
                q, s = _pack(old, bits)
                codes[:, p].copy_(q)
                scales[:, p].copy_(s[:, 0])
                ring[:, pos % (recent+1)].copy_(data[0, :, pos])
                prefix = _unpack(codes[:, :p], scales[:, :p, None], bits, data.dtype)
                target = _unpack(*_pack(data[0, :, :p], bits), bits, data.dtype)
                torch.testing.assert_close(prefix, target)
                reconstructed.append(torch.cat((prefix, ring), 1).float())
            k, v = reconstructed
            query = torch.randn(2, 1, 32)
            scores = query @ k.transpose(-1, -2) / (32**.5)
            expected = scores.softmax(-1) @ v
            chunks = scores.split(16, dim=-1)
            peaks = [t.amax(-1, keepdim=True) for t in chunks]
            weights = [(t-peak).exp() for t, peak in zip(chunks, peaks)]
            factors = [(peak-torch.stack(peaks).amax(0)).exp() for peak in peaks]
            acc = sum(f*(w@values) for f, w, values in zip(factors, weights, v.split(16, 1)))
            denom = sum(f*w.sum(-1, keepdim=True) for f, w in zip(factors, weights))
            torch.testing.assert_close(acc/denom, expected)

    def test_auto_rejects_drift_and_uses_fast_valid_block(self):
        truth = torch.tensor([[1., 0.]])
        stats = {}
        with (patch("quantgran.fast_kv._KVDecoder"), patch("quantgran.fast_kv._DirectState") as build,
              patch("quantgran.fast_kv._probe", side_effect=[([truth], truth), ([truth], truth.flip(1)), ([truth], truth)]),
              patch("quantgran.fast_kv._time", side_effect=[3., 1.])):
            chosen = _tune(None, torch.ones(1, 2), 2, 1, (32, 64), 1, stats)
            self.assertIs(chosen, build.return_value)
            self.assertIn("reason", stats["graph_32"])
            self.assertEqual(stats["graph_64"]["ms_per_step"], 1.)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "requires Transformers")
    def test_cpu_fallback_and_constraints(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM
        cfg = Qwen2Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=128)
        model = Qwen2ForCausalLM(cfg).eval()
        x = torch.arange(12)[None]
        with qg.fast_kv_session(model, x, recent_tokens=4, new_tokens=4) as run:
            ids = run.generate(x)
            self.assertEqual(run.backend, "kv_torch")
            torch.testing.assert_close(ids, torch.cat(list(run.stream(x)), 1))
        with qg.kv_session(model, x, config=qg.KVConfig(8, 4, 4), new_tokens=4) as ref:
            torch.testing.assert_close(ids, ref.generate(x))
        for opts in (dict(block=5), dict(backend="direct"), dict(new_tokens=1), dict(repeats=False)):
            with self.assertRaises(qg.InvalidInputError):
                with qg.fast_kv_session(model, x, **opts):
                    pass
