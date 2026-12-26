import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from safetensors.torch import load_file, save_file
import torch

from quantgran import (analyze_model, export_mixed, inference_options, inference_session,
                       plan_mixed, plan_model, profile_routing, restore_mixed)
from quantgran.__main__ import main
from quantgran._moe import RoutedExperts


class ExpertCheckpoint(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / "model.safetensors"
        self.cfg = dict(model_type="qwen3_moe", num_experts=3, num_experts_per_tok=2,
                        num_hidden_layers=1, hidden_size=64, moe_intermediate_size=64)
        self.prefix = "model.layers.0.mlp.experts."
        self.router = "model.layers.0.mlp.gate.weight"
        rng = torch.Generator().manual_seed(47)
        self.weights = {self.router: torch.randn(3, 64, generator=rng),
                        self.prefix + "gate_up_proj": torch.randn(3, 128, 64, generator=rng),
                        self.prefix + "down_proj": torch.randn(3, 64, 64, generator=rng)}
        for key in ("q", "k", "v", "o"):
            self.weights[f"model.layers.0.self_attn.{key}_proj.weight"] = torch.randn(64, 64, generator=rng)
        self.save()

    def save(self):
        (self.root / "config.json").write_text(json.dumps(self.cfg))
        save_file(self.weights, self.file)

    def test_route_weighted_upgrades_under_fixed_budget(self):
        for name, tensor in self.weights.items():
            if name.startswith(self.prefix):
                tensor[1:].copy_(tensor[0].clone().expand_as(tensor[1:]))
            elif "self_attn" in name:
                tensor.zero_()
        self.save()
        info = plan_model(self.root)
        budget = info["retained_bytes"] + info["projection_weights"] * 9 // 16 + 2048
        profile = dict(model_type="qwen3_moe", tokens=10,
                       layers=[dict(layer=0, top_k=2, counts=[1, 9, 10])])
        plain = plan_mixed(self.root, memory_budget=budget)
        weighted = export_mixed(self.root, self.root / "packed", memory_budget=budget, routing_profile=profile)
        for plan, index in ((plain, 0), (weighted, 2)):
            self.assertEqual(plan["payload_bytes"], budget)
            upgrades = [r for r in plan["rows"] if r["method"] == "int8"]
            self.assertEqual(len(upgrades), 1)
            self.assertIn(f".experts.{index}.", upgrades[0]["name"])
        self.assertNotIn("routing", plain)
        self.assertAlmostEqual(upgrades[0]["routing_weight"], (10 + 2 / 3) / 11)
        self.assertAlmostEqual(weighted["routing"]["weighted_squared_error"],
                               sum(r["routing_weight"] * r["squared_error"] for r in weighted["rows"]))
        with self.assertRaisesRegex(ValueError, "infeasible"):
            plan_mixed(self.root, memory_budget=budget, max_relative_mse=0., routing_profile=profile)

    def test_cli_profile_keeps_unseen_experts_eligible(self):
        from quantgran.mixed_cli import main as mixed
        path, out = self.root / "traffic.json", self.root / "plan.json"
        profile = dict(tokens=5, layers=[dict(layer=0, top_k=2, counts=[0, 5, 5])])
        path.write_text(json.dumps(profile))
        with contextlib.redirect_stdout(io.StringIO()):
            mixed(["plan", str(self.root), "--memory-budget", "1GB",
                   "--routing-profile", str(path), "--json", str(out)])
        plan = json.loads(out.read_bytes())
        self.assertEqual(plan["routing"]["tokens"], 5)
        for row in plan["rows"]:
            if ".experts.0." in row["name"]:
                self.assertAlmostEqual(row["routing_weight"], 1/9)
            elif ".self_attn." in row["name"]:
                self.assertEqual(row["routing_weight"], 1.)

    def test_reject_incompatible_routing_profiles(self):
        layer = dict(layer=0, top_k=2, counts=[1, 9, 10])
        profile = dict(tokens=10, layers=[layer])
        invalid = [dict(profile, tokens=True), dict(profile, model_type="mixtral"),
                   dict(profile, layers=[]), dict(profile, layers=[layer, layer])]
        for change in (dict(top_k=1), dict(layer=1), dict(counts=[10, 10]),
                       dict(counts=[0, 9, 10]), dict(counts=[0, 9, 11]), dict(counts=[True, 9, 10])):
            invalid.append(dict(profile, layers=[dict(layer, **change)]))
        for value in invalid:
            with self.subTest(profile=value), self.assertRaisesRegex(ValueError, "routing|Routing"):
                plan_mixed(self.root, memory_budget="1GB", routing_profile=value)
        with self.assertRaisesRegex(ValueError, "memory budget"):
            plan_mixed(self.root, max_relative_mse=.01, routing_profile=profile)

    def test_topk_changes_usage_only(self):
        a = plan_model(self.root)
        self.cfg["num_experts_per_tok"] = 1
        self.save()
        b = plan_model(self.root)
        self.assertEqual(a["retained_bytes"], 3 * 64 * 4)
        self.assertEqual(a["moe"]["routed_expert_weights"], 9 * 64**2)
        self.assertEqual(a["moe"]["active_routed_weights_per_token"], 6 * 64**2)
        self.assertEqual(b["moe"]["active_routed_weights_per_token"], 3 * 64**2)
        self.assertEqual(a["storage"], b["storage"])
        self.assertEqual(a["checkpoint_bytes"], sum(x.numel() * 4 for x in self.weights.values()))
        self.assertEqual(a["projection_count"], 13)

    def test_only_selected_slice_is_read(self):
        from quantgran.qwen35 import _Source
        calls = []
        read = _Source.read

        def track(source, file, offset, size):
            calls.append(size)
            return read(source, file, offset, size)

        with patch.object(_Source, "read", track):
            report = analyze_model(self.root, experts=[2])
        self.assertEqual(len(calls), 5)
        self.assertEqual(calls[2:], [64 * 64 * 4] * 3)
        self.assertEqual(report["matrices"], 3)
        self.assertEqual(report["analyzed_bytes"], 3 * 64 * 64 * 4)
        self.assertTrue(all(".experts.2." in r["name"] for r in report["rows"]))
        self.assertEqual(report["storage"], plan_model(self.root)["storage"])

    def test_remote_a3b_headers_only(self):
        raw = self.file.read_bytes()
        reads = []
        def fake(url, start=None, size=None):
            if "/api/models/" in url:
                return dict(sha="c" * 40, siblings=[dict(rfilename="model.safetensors")])
            if url.endswith("config.json"):
                return self.cfg
            reads.append((start, size))
            return raw[start:start + size], len(raw)
        with patch("quantgran.qwen35._remote", side_effect=fake):
            self.assertEqual(plan_model("Qwen/Qwen3-30B-A3B")["moe"]["stacked_layers"], 1)
        self.assertEqual(reads, [(0, 8), (8, int.from_bytes(raw[:8], "little"))])

    def test_stacks_preserved_across_shards(self):
        for limit in (0., .02):
            dest, restored = self.root / f"packed{limit}", self.root / f"restored{limit}"
            with patch("quantgran.mixed._SHARD_BYTES", 5000):
                result = export_mixed(self.root, dest, max_relative_mse=limit)
                restore_mixed(dest, restored)
            data = {n: t for file in restored.glob("*.safetensors") for n, t in load_file(file).items()}
            self.assertEqual(data.keys(), self.weights.keys())
            self.assertTrue(torch.equal(data[self.router], self.weights[self.router]))
            self.assertEqual(result["moe"]["stacked_layers"], 1)
            for name, original in self.weights.items():
                self.assertEqual(data[name].shape, original.shape)
                delta = (data[name] - original).double().square().sum()
                self.assertLessEqual(delta.item(), limit * original.double().square().sum().item())
            if limit:
                self.assertLess(result["payload_bytes"], result["checkpoint_bytes"])

    def test_malformed_stack_and_unsupported_config(self):
        for k, bad in (("num_experts_per_tok", 4), ("num_experts", 2), ("num_experts", True),
                       ("hidden_size", 128), ("model_type", "unsupported_moe")):
            with self.subTest(k=k), patch.dict(self.cfg, {k: bad}):
                self.save()
                with self.assertRaises(ValueError):
                    plan_model(self.root)
        self.weights[self.prefix + "down_proj"] = torch.zeros(3, 63, 64)
        self.save()
        with self.assertRaisesRegex(ValueError, "down_proj"):
            plan_model(self.root)

    def test_filters_cli_and_router_protection(self):
        for opt in (dict(experts=[3]), dict(experts=[-1]), dict(experts=[True]), dict(experts=[]),
                    dict(experts=[0], components=["mlp"]), dict(components=["router"])):
            with self.assertRaises(ValueError):
                analyze_model(self.root, **opt)
        out, html = self.root / "rows.json", self.root / "rows.html"
        with contextlib.redirect_stdout(io.StringIO()):
            main(["--model", str(self.root), "--experts", "0", "1", "--json", str(out), "--html", str(html)])
        self.assertEqual(json.loads(out.read_text())["matrices"], 6)
        self.assertIn("2 of 3 experts", html.read_text(encoding="utf8"))
        del self.weights[self.router]
        self.save()
        with self.assertRaisesRegex(ValueError, "gate.weight"):
            plan_model(self.root)


class Gate(torch.nn.Module):
    top_k = 2
    num_experts = 4

    def __init__(self, picks):
        super().__init__()
        self.picks = torch.tensor(picks)

    def forward(self, ids):
        return None, None, self.picks


class RoutingTests(unittest.TestCase):
    def model(self, picks):
        gate = Gate(picks)
        block = SimpleNamespace(mlp=SimpleNamespace(gate=gate, experts=object()))
        class Model(torch.nn.Module):
            config = SimpleNamespace(model_type="mixtral", max_position_embeddings=128)
            model = SimpleNamespace(layers=[block])
            def get_input_embeddings(self):
                return SimpleNamespace(weight=torch.zeros(1))
            def forward(self, input_ids, **kwargs):
                gate(input_ids)
        return Model().eval(), gate

    def test_overlap_and_hook_cleanup(self):
        x = torch.tensor([[1, 2]])
        model, gate = self.model([[0, 1], [1, 2]])
        reference, _ = self.model([[1, 0], [1, 3]])
        row = profile_routing(model, [x, x], reference=reference)["layers"][0]
        self.assertEqual(row["counts"], [2, 4, 2, 0])
        self.assertEqual(row["top_k_overlap"], .75)
        self.assertFalse(gate._forward_hooks)
        self.assertEqual(inference_options(model, x)["candidates"], ["eager"])
        with self.assertRaisesRegex(ValueError, "eager"), inference_session(model, x, backend="stock"):
            self.fail()
        gate.picks = torch.tensor([[1, 1], [1, 2]])
        with self.assertRaises(ValueError):
            profile_routing(model, [x])
        self.assertFalse(gate._forward_hooks)
        gate.picks = torch.ones(1, 1)
        with self.assertRaises(ValueError):
            profile_routing(model, [x])
        self.assertFalse(gate._forward_hooks)

    def test_inactive_experts_are_skipped(self):
        module = SimpleNamespace(gate_up_proj=torch.empty(3, 8, 4), down_proj=torch.empty(3, 4, 4),
                                 act_fn=torch.nn.SiLU())
        experts = RoutedExperts(module)
        for i in (0, 2):
            for key in ("gate_proj", "up_proj", "down_proj"):
                setattr(getattr(experts, str(i)), key, torch.nn.Identity())
        x = torch.ones(2, 4)
        y = experts(x, torch.tensor([[0, 2], [2, 0]]), torch.tensor([[.2, .8], [.9, .1]]))
        torch.testing.assert_close(y, module.act_fn(x) * x)
