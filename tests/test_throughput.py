import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from quantgran import measure_throughput, window_perplexity


class ThroughputTests(unittest.TestCase):
    def test_rates_and_cache(self):
        calls = []

        def model(input_ids, use_cache, past_key_values=0, logits_to_keep=None):
            self.assertTrue(use_cache)
            self.assertEqual(logits_to_keep, 1)
            calls.append((tuple(input_ids.shape), past_key_values))
            return SimpleNamespace(logits=torch.zeros(4, 1, 8), past_key_values=past_key_values + 1)

        with patch("quantgran.throughput.time.perf_counter", side_effect=[0, 5, 10, 11, 12, 12.5]):
            result = measure_throughput(model, torch.ones(4, 16, dtype=torch.long), steps=2, repeats=1)
        self.assertEqual(calls, [((4, 16), 0), ((4, 1), 1), ((4, 1), 2)] * 2)
        self.assertEqual(result["raw_prefill_ms"], [1000])
        self.assertEqual(result["decode_tokens_s"], 16)
        self.assertEqual(result["per_sequence_tokens_s"], 4)
        self.assertEqual(result["ms_per_step"], 250)

    def test_window_alignment_and_partial_chunk(self):
        tokens = torch.arange(200) % 7
        seen = []

        def model(input_ids, use_cache):
            self.assertFalse(use_cache)
            seen.append(input_ids[0].tolist())
            logits = torch.nn.functional.one_hot((input_ids + 1) % 7, 7).float() * 2
            return SimpleNamespace(logits=logits)

        result = window_perplexity(model, tokens, windows=2, length=65)
        self.assertEqual(result["starts"], [0, 134])
        self.assertEqual(result["positions"], 130)
        self.assertEqual(seen, [tokens[:65].tolist(), tokens[134:199].tolist()])
        self.assertAlmostEqual(result["perplexity"], 1 + 6 * math.exp(-2), places=6)

    def test_invalid_workloads(self):
        ids = torch.ones(2, 5, dtype=torch.long)
        for kwargs in (dict(steps=0), dict(repeats=True)):
            with self.assertRaises(ValueError):
                measure_throughput(None, ids, **kwargs)
        with self.assertRaises(ValueError):
            window_perplexity(None, ids.flatten(), windows=2, length=5)
        with self.assertRaises(ValueError):
            measure_throughput(torch.nn.Linear(4, 2), ids)
        with self.assertRaises(ValueError):
            measure_throughput(None, ids.float())
