"""Offline checks for planning, measured selection and quality gates."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from quantgran import BudgetError, QualityError, export_mixed, optimize, plan_runtime
from quantgran.types import QualityReport
from quantgran.optimizer import _check_quality
from quantgran.runtime import _state
from quantgran.inference import _cpu_cache, _tune
from quantgran.mixed import _MixedLinear, _pack


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.folder = Path(td.name)
        self.cfg = dict(model_type="llama", num_hidden_layers=1, num_key_value_heads=2, num_attention_heads=4,
                        hidden_size=128, intermediate_size=256, vocab_size=96, max_position_embeddings=256)
        (self.folder / "config.json").write_text(json.dumps(self.cfg))
        weights = {f"model.layers.0.{k}_proj.weight": torch.randn(64,128).half()
                   for k in ("mlp.gate","mlp.up","mlp.down","self_attn.q","self_attn.k","self_attn.v","self_attn.o")}
        save_file(weights,self.folder/"model.safetensors")

    def test_full_cache_and_budget(self):
        plan = plan_runtime(self.folder, memory_budget="2GiB", prompt_tokens=120, new_tokens=9, batch_size=3)
        self.assertEqual(plan["capacity"],128)
        self.assertEqual(plan["kv_cache_bytes"], 2 * 2 * 32 * 128 * 3 * 2)
        self.assertEqual(plan["minimum_payload_bytes"], 7*64*128*9//16)
        self.assertTrue(plan["fits"])
        self.assertFalse(plan["cache_fits"])
        self.assertEqual(plan["estimated_bytes"], sum(plan[k+"_bytes"] for k in
                         ("payload","kv_cache","recurrent","table","workspace","headroom")))
        for opts in ({"new_tokens":0}, {"new_tokens":200}, {"batch_size":True}, {"device":"meta"},
                     {"headroom":-1}):
            with self.assertRaises(ValueError):
                plan_runtime(self.folder, memory_budget="2GiB", prompt_tokens=120, **opts)

    def test_hybrid_and_sliding(self):
        cfg = dict(self.cfg, num_hidden_layers=3, layer_types=["sliding_attention","linear_attention","full_attention"],
                   linear_key_head_dim=16, linear_num_key_heads=4, linear_value_head_dim=32,
                   linear_num_value_heads=8, linear_conv_kernel_dim=3, head_dim=64)
        kv, recurrent = _state(cfg, 120, 2, 2)
        self.assertEqual(kv, 2*2*2*120*2*64*2)
        self.assertEqual(recurrent,2*(8*16*32*4+(2*4*16+8*32)*3*2))

    def test_packed_preflight_and_attention_limit(self):
        dest = self.folder/"packed"
        report = export_mixed(self.folder,dest,memory_budget=7*64*128*9//16)
        plan = plan_runtime(dest,memory_budget="2GiB",prompt_tokens=5)
        self.assertEqual(plan["payload_bytes"],report["payload_bytes"])
        self.assertTrue(plan["packed"])
        # Synthetic header only. No model allocation or CUDA needed.
        cfg = dict(self.cfg,model_type="qwen3_moe",hidden_size=2048,num_experts_per_tok=8,
                   num_experts=128,moe_intermediate_size=768)
        (dest/"config.json").write_text(json.dumps(cfg))
        path = dest/"quantgran.json"
        data = json.loads(path.read_bytes())
        data["plan"]["model_type"] = "qwen3_moe"
        path.write_text(json.dumps(data))
        full = plan_runtime(dest,memory_budget="2GiB",prompt_tokens=5,headroom=1024)
        self.assertTrue(full["cache_fits"])
        self.assertEqual(full["attention_cache_bytes"],4*64*128*2)
        fits = plan_runtime(dest,memory_budget=full["estimated_bytes"]-1,prompt_tokens=5,headroom=1024)
        self.assertTrue(fits["fits"])
        self.assertFalse(fits["cache_fits"])

    def test_refuse_before_export(self):
        with patch("quantgran.optimizer.export_mixed") as export:
            for kw in (dict(max_accuracy_loss=.01),dict(objective="bad"),dict(repeats=False),dict(validation=[])):
                with self.assertRaises(ValueError):
                    optimize(self.folder,device="cpu",memory_budget="2GiB",prompt_tokens=5,**kw)
            with self.assertRaisesRegex(BudgetError,"estimated"):
                optimize(self.folder,device="cpu",memory_budget=1024,prompt_tokens=5)
            export.assert_not_called()

    def test_memory_guard_and_owned_export(self):
        fake = SimpleNamespace(get_input_embeddings=lambda: SimpleNamespace(weight=torch.ones(1)))
        with patch("quantgran.optimizer.load_mixed",return_value=fake):
            with optimize(self.folder,memory_budget="1GiB",device="cpu",objective="memory",prompt_tokens=8) as run:
                path = run.path
                self.assertTrue(path.is_dir())
                self.assertEqual(run.report["runtime"]["payload_bytes"],7*64*128*9//16)
                with self.assertRaisesRegex(ValueError,"capacity"):
                    run.generate(torch.ones(1,9,dtype=torch.long))
            self.assertFalse(path.exists())
            with self.assertRaisesRegex(RuntimeError,"closed"):
                run.generate(torch.ones(1,5,dtype=torch.long))
            dest = self.folder/"permanent"
            with optimize(self.folder,memory_budget="1GiB",device="cpu",destination=dest,prompt_tokens=8):
                pass
            with optimize(dest,memory_budget="1GiB",device="cpu",prompt_tokens=8) as run:
                self.assertTrue(run.report["reused"])
            self.assertTrue(dest.is_dir())

    def test_threshold_is_absolute_next_token_loss(self):
        def baseline(input_ids, **opts):
            return torch.nn.functional.one_hot((input_ids+1)%4,4).float()
        def candidate(input_ids, **opts):
            out = baseline(input_ids)
            out[:,0,:] = out[:,0,:].roll(1,-1)
            return out
        samples = [torch.tensor([[0,1,2,3,0]])]
        report = _check_quality(baseline,candidate,samples,.25)
        self.assertEqual(report["accuracy_loss"],.25)
        self.assertTrue(QualityReport.__required_keys__ <= report.keys())
        with self.assertRaisesRegex(QualityError,"accuracy loss"):
            _check_quality(baseline,candidate,samples,.2499)

    def test_cpu_cache_is_scoped_and_preserves_weights(self):
        base = torch.nn.Linear(64, 8, bias=False)
        model = torch.nn.Module()
        model._quantgran_mixed = True
        for method in ("nf4", "uniform", "int8"):
            values = _pack(base.weight.detach(), method)
            setattr(model,method,_MixedLinear(base,method,*values,torch.float32))
        model.eval()
        x = torch.randn(5,64)
        refs = [layer(x) for layer in model.children()]
        with _cpu_cache(model):
            for layer, expected in zip(model.children(),refs):
                self.assertIn("forward", vars(layer))
                torch.testing.assert_close(layer(x),expected)
            with self.assertRaises(ValueError), _cpu_cache(model):
                self.fail()
        for layer in model.children():
            self.assertNotIn("forward", vars(layer))
        self.assertFalse(hasattr(model,"_quantgran_active"))

    def test_rejected_quality_does_not_publish_export(self):
        dest = self.folder / "unverified"
        with patch("quantgran.optimizer.load_mixed"), patch("quantgran.optimizer._check_quality",
                                                            side_effect=ValueError("quality failed")):
            with self.assertRaisesRegex(ValueError,"quality failed"):
                optimize(self.folder,device="cpu",memory_budget="1GiB",prompt_tokens=16,reference=object(),
                         validation=[torch.ones(1,5,dtype=torch.long)],destination=dest)
        self.assertFalse(dest.exists())

    def test_measured_reserved_peak_can_disqualify_fastest(self):
        with patch("quantgran.inference._open"), patch("quantgran.inference._trace",return_value=(None,None)), \
                patch("quantgran.inference._quality",return_value={}), \
                patch("quantgran.inference._time_requests",side_effect=[[50],[12],[1]]), \
                patch("torch.cuda.device"), patch("torch.cuda.empty_cache"), patch("torch.cuda.reset_peak_memory_stats"), \
                patch("torch.cuda.max_memory_reserved",side_effect=[100,150,201]):
            chosen, rows = _tune(None, torch.ones(1,2), 3, 1, ["eager","moe","moe_graph"],budget=200)
        self.assertEqual(chosen,"moe")
        self.assertIn("error",rows["moe_graph"])
