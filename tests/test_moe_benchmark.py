from contextlib import contextmanager
from statistics import median
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from quantgran import benchmark_moe
from quantgran.moe_benchmark import _benchmark
from quantgran.moe_cuda import MoEStats


class CountingDecoder(torch.nn.Module):
    """Predict the successor of each input and record every cache reset."""
    _quantgran_mixed = True
    config = SimpleNamespace(model_type="qwen3_moe", vocab_size=32, max_position_embeddings=16)

    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(32, 4)
        self.calls = []
        self.group = None

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, use_cache, past_key_values=None, logits_to_keep=1):
        self.calls.append((input_ids.clone(), past_key_values))
        if self.group is not None:
            if input_ids.size(1) == 1:
                self.group.grouped_calls += 1
            else:
                self.group.fallback_calls += 1
        tokens = (input_ids[:, -1:] + 1) % 32
        logits = torch.nn.functional.one_hot(tokens, 32).float() * 10
        return SimpleNamespace(logits=logits, past_key_values=(past_key_values or 0) + input_ids.size(1))


class FullMoETests(unittest.TestCase):
    def test_holdout_is_teacher_forced_and_skips_prefill(self):
        model = CountingDecoder().eval()
        ids = torch.tensor([[1, 2, 7, 8, 20, 21]])
        report = benchmark_moe(model, [ids], steps=3, repeats=2, grouped=False)
        row = report["rows"][0]
        self.assertEqual(row["prompt_tokens"], 2)
        self.assertNotIn("grouped", row)
        self.assertNotIn("peak_allocated_bytes", row["eager"])
        self.assertEqual(len(row["eager"]["raw_decode_tokens_s"]), 2)
        quality = row["eager"]["teacher_forced"]
        self.assertEqual(quality["positions"], 3)
        self.assertEqual(quality["correct"], 2)
        self.assertEqual(quality["accuracy"], 2 / 3)
        self.assertEqual([p for _, p in model.calls], [None, 2, 3, 4] * 4)
        self.assertEqual([x.item() for x, _ in model.calls[-3:]], [7, 8, 20])

    def test_rejects_invalid_input_before_running(self):
        model = CountingDecoder().eval()
        ids = torch.ones(1, 7, dtype=torch.long)
        for samples in ([], [ids.float()], [ids, ids[0]], [ids * -1], [ids * 32],
                        [ids[:, :5]], [ids.repeat(1, 3)], [ids.repeat(2, 1)]):
            with self.assertRaises(ValueError):
                benchmark_moe(model, samples, steps=3, grouped=False)
        with self.assertRaisesRegex(ValueError, "CUDA"):
            benchmark_moe(model, [ids], steps=3)
        with self.assertRaises(ValueError):
            benchmark_moe(model.train(), [ids], steps=3, grouped=False)
        self.assertEqual(model.calls, [])

    def test_paired_summary_and_dispatch_guard(self):
        model = CountingDecoder().eval()
        samples = [torch.arange(6)[None], torch.arange(8)[None]]

        @contextmanager
        def fake_grouped(target):
            target.group = MoEStats(layers=1)
            try:
                yield target.group
            finally:
                target.group = None

        with patch("quantgran.moe_benchmark.moe_decode", fake_grouped):
            info = _benchmark(model, samples, torch.device("cpu"), 3, 2, True)
        self.assertIsNone(model.group)
        self.assertEqual(info["dispatch"]["grouped_calls"], 24)
        self.assertEqual(info["dispatch"]["fallback_calls"], 8)
        for row in info["rows"]:
            base = median(row["eager"]["raw_decode_tokens_s"] + row["eager_after"]["raw_decode_tokens_s"])
            self.assertAlmostEqual(row["decode_speedup"], row["grouped"]["decode_tokens_s"] / base)
            self.assertEqual(row["grouped"]["teacher_forced"]["top1_agreement"], 1.)
            self.assertEqual(row["grouped"]["teacher_forced"]["kl_from_packed_eager"], 0.)
        with patch("quantgran.moe_benchmark.moe_decode") as mocked:
            mocked.return_value.__enter__.return_value = MoEStats(layers=1)
            with self.assertRaisesRegex(RuntimeError, "fallback"):
                _benchmark(model, samples, torch.device("cpu"), 3, 2, True)
