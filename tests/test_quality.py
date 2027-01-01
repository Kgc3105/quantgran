"""Offline regressions for weight refinement and the perplexity limit."""
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import quantgran as qg
from quantgran._dispatch import score
from quantgran.int4_model import _Int4Linear


class ScaleTests(unittest.TestCase):
    def test_default_uniform_preserves_legacy_payload(self):
        x = torch.linspace(-2.75, 3.25, 512).view(4, 128)
        step = x.view(4, 2, 64).abs().amax(-1) / 7
        codes = (x.view(4, 2, 64) / step[..., None]).round().clamp(-7, 7)
        values = (codes.view_as(x) + 8).to(torch.uint8)
        expected = values[:, 0::2] * 16 + values[:, 1::2]
        for kwargs in ({}, {"refine_scales": False}):
            p = qg.pack_weight(x, "uniform", **kwargs)
            self.assertTrue(torch.equal(expected, p.codes))
            self.assertTrue(torch.equal(step, p.scales))

    def test_group_errors_and_format(self):
        g = torch.Generator().manual_seed(3105)
        x = torch.randn(37, 256, generator=g)
        x[0] = 0
        x[1] = -2
        x[2, 64] = 100
        for group in (32, 64, 128):
            with self.subTest(group=group):
                base = qg.pack_weight(x, "uniform", group=group)
                tuned = qg.pack_weight(x, "uniform", group=group, refine_scales=True)
                def errors(packed):
                    return (packed.dequantize() - x).square().view(-1, group).sum(1)
                a, b = errors(base), errors(tuned)
                self.assertTrue(torch.all(b <= a))
                self.assertLess(b.sum().item(), a.sum().item())
                self.assertEqual(tuned.payload_bytes, base.payload_bytes)
                self.assertEqual(tuned.method, "uniform")
                self.assertTrue(torch.equal(tuned.dequantize()[:2], x[:2]))
                with tempfile.TemporaryDirectory() as td:
                    path = Path(td) / "refined.safetensors"
                    tuned.save(path)
                    self.assertTrue(torch.equal(qg.PackedWeight.load(path).dequantize(), tuned.dequantize()))

    def test_projection_paths_and_input_validation(self):
        layer = torch.nn.Linear(64, 16, bias=False).half().eval()
        tuned = qg.pack_weight(layer.weight, "uniform", refine_scales=True)
        fast = _Int4Linear(layer, refine_scales=True)
        self.assertTrue(torch.equal(fast.codes, tuned.codes))
        self.assertTrue(torch.equal(fast.scales, tuned.scales))
        for method, flag in (("nf4", True), ("uniform", 1)):
            with self.assertRaises(qg.InvalidInputError):
                qg.pack_weight(layer.weight, method, refine_scales=flag)
        for value in (True, -.01, math.nan, math.inf, "0.1"):
            with self.assertRaises(qg.InvalidInputError):
                qg.load("invalid/model", validation=[torch.ones(1, 8)], max_perplexity_increase=value)
        with self.assertRaises(qg.InvalidInputError):
            qg.load("invalid/model", max_perplexity_increase=.05)


@unittest.skipUnless(importlib.util.find_spec("transformers"), "needs transformers")
class ValidationTests(unittest.TestCase):
    def setUp(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        torch.manual_seed(1)
        self.model = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=128,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
            intermediate_size=256, max_position_embeddings=512, attn_implementation="sdpa")).eval()
        self.ids = torch.arange(45)[None]

    def test_suffix_and_token_weighted_perplexity(self):
        samples = [self.ids, self.ids[:, :6]]
        hits, count, ppl = score(self.model, samples, None, 3)
        losses, expected = [], 0
        with torch.inference_mode():
            for ids in samples:
                logits = self.model(ids[:, :-1], use_cache=False).logits[0, -32:]
                labels = ids[0, -len(logits):]
                expected += int((logits.argmax(-1) == labels).sum())
                losses.append(torch.nn.functional.cross_entropy(logits, labels, reduction="none"))
        self.assertEqual((hits, count), (expected, 37))
        self.assertAlmostEqual(ppl, math.exp(torch.cat(losses).double().mean().item()), places=4)

    def test_refinement_plan_and_guarded_execution(self):
        with qg.load(self.model, weights="int4", kv_cache="k8v4") as baseline:
            size = baseline.summary()["plan"]["estimated_bytes"]
        with qg.load(self.model, weights="int4_mse", kv_cache="k8v4", recent_tokens=64,
                     validation=[torch.arange(96)[None] % 64], max_perplexity_increase=1) as run:
            info = run.summary()
            self.assertEqual(info["plan"]["weights"], "int4_mse")
            self.assertEqual(size, info["plan"]["estimated_bytes"])
            self.assertGreater(info["validation"]["candidate_perplexity"], 0)
            self.assertEqual(run.generate(self.ids, max_new_tokens=2, stop_on_eos=False).shape, (1, 2))
            self.assertEqual(run.summary()["backend"], "reference")
            json.dumps(run.summary(), allow_nan=False)

    def test_unchanged_accuracy_can_hide_worse_loss(self):
        opts = dict(validation=[self.ids], objective="memory", kv_cache="original",
                    prefill="full", max_accuracy_loss=0, max_perplexity_increase=.05)
        with patch("quantgran.serving.score", side_effect=[(10,32,20.), (10,32,25.), (10,32,21.)]):
            with qg.load(self.model, **opts) as run:
                report = run.summary()
                self.assertEqual(report["plan"]["weights"], "int8")
                v = report["validation"]
                self.assertEqual(v["perplexity_increase"], .05)
                self.assertEqual(v["attempts"][0]["rejected"], ["perplexity_increase"])
        for invalid in ((10, 32, 25.), (10, 32, None), (9, 32, 18.)):
            with patch("quantgran.serving.score", side_effect=[(10,32,20.), invalid]):
                with self.assertRaises(qg.QualityError):
                    qg.load(self.model, weights="int4", **opts)
        with patch("quantgran.serving.score", return_value=(10,32,None)):
            with self.assertRaises(qg.QualityError):
                qg.load(self.model, **opts)

    def test_recovery_preserves_perplexity_limit(self):
        with qg.load(self.model, validation=[self.ids], max_perplexity_increase=.05,
                     prefill="full", kv_cache="original") as run:
            with patch("quantgran.serving.choose_backend", side_effect=qg.BudgetError("measured")), \
                 patch("quantgran.serving.score", side_effect=[(10,32,10.), (10,32,12.), (10,32,15.)]):
                with self.assertRaises(qg.QualityError):
                    run.generate(self.ids, max_new_tokens=1)
            with self.assertRaises(qg.SessionError):
                run.generate(self.ids, max_new_tokens=1)
