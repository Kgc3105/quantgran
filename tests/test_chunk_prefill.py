import importlib.util
from pathlib import Path
import weakref
import unittest
from unittest.mock import patch
import torch
import quantgran as qg
from quantgran.fast_kv import _DirectState, _probe
from quantgran.kv import _KVDecoder


@unittest.skipUnless(importlib.util.find_spec("transformers"), "requires transformers")
class TestChunkedPrefill(unittest.TestCase):
    def test_benchmark_releases_sdpa_arguments(self):
        from transformers.integrations import sdpa_attention as sdpa
        original = sdpa.use_gqa_in_sdpa
        path = Path(__file__).resolve().parents[1]/"examples"/"joint_kv.py"
        spec = importlib.util.spec_from_file_location("joint_kv", path)
        example = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(example)
        class Probe:
            device = torch.device("cuda")
            indices = torch.arange(8192)
            max_steps = 1

            def prefill(self, ids):
                k = torch.zeros(1)
                self.reference = weakref.ref(k)
                self.use_gqa = sdpa.use_gqa_in_sdpa(None, k, k)
                del k
                self.released = self.reference() is None
        probe = Probe()
        example.prefill(probe, torch.zeros(1, 512))
        self.assertTrue(probe.released)
        self.assertFalse(probe.use_gqa)
        self.assertIs(sdpa.use_gqa_in_sdpa, original)

    @torch.inference_mode()
    def test_reference_and_direct(self):
        import transformers as hf
        torch.manual_seed(712)
        for family in ("Llama", "Qwen2", "Qwen3"):
            config = getattr(hf, family+"Config")(hidden_size=128, intermediate_size=256,
                num_attention_heads=2, num_key_value_heads=1, head_dim=64, vocab_size=256,
                num_hidden_layers=2, max_position_embeddings=512, attn_implementation="sdpa")
            model = getattr(hf, family+"ForCausalLM")(config).eval().half()
            ids = torch.randint(0,256,(1,83))
            for m in (model, qg.pack_int4_model(model)):
                ref = _KVDecoder(m, qg.KVConfig(8,4,16), 87, {})
                forced, expected = _probe(ref, ids, 4)
                for chunk in (1, 17, 83, 128):
                    with self.subTest(family=family, chunk=chunk):
                        dec = _KVDecoder(m, qg.KVConfig(8,4,16), 87, {})
                        dec.prefill_chunk_size = chunk
                        tokens, logits = _probe(dec, ids, 4, forced)
                        torch.testing.assert_close(logits, expected, atol=.006, rtol=.005)
                        torch.testing.assert_close(tokens[0], forced[0])
                with qg.fast_kv_session(m, ids, recent_tokens=16, new_tokens=5, prefill_chunk_size=17) as run:
                    first = run.generate(ids)
                    run.generate(ids.flip(1))
                    torch.testing.assert_close(first, torch.cat(list(run.stream(ids)),1))
                with patch("quantgran.fast_kv._compatible"), patch("quantgran.fast_kv._kernel"):
                    direct = _DirectState(m, ids, 4, 16, 64)
                direct.prefill_chunk_size = 17
                torch.testing.assert_close(direct.prefill(ids), first[:,:1])
                for store, layer in zip(direct.stores, dec.cache.layers):
                    self.assertEqual(layer.get_seq_length(),87)
                    self.assertTrue(torch.isfinite(store.ks[:, :67]).all())
            for invalid in (0, -2, True, 2.5):
                with self.assertRaises(qg.InvalidInputError):
                    with qg.fast_kv_session(model, ids, prefill_chunk_size=invalid):
                        pass
