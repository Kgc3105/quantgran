import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from quantgran import export_mixed, plan_mixed, plan_model, restore_mixed
from quantgran.mixed import _MixedLinear, _allocate, _pack, _unpack
from quantgran.mixed_cli import main
from quantgran.packing import _NF4


class MixedTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source, self.packed, self.restored = [self.root / n for n in ("input", "out", "dense")]
        self.source.mkdir()
        cfg = dict(model_type="llama", num_hidden_layers=1)
        (self.source / "config.json").write_text(json.dumps(cfg))
        (self.source / "tokenizer.json").write_text("{}")
        (self.source / "modeling_custom.py").write_text("raise RuntimeError()")
        gen = torch.Generator().manual_seed(19)
        self.weights = {f"model.layers.0.{name}_proj.weight": torch.randn(2, 64, generator=gen).half()
                        for name in ("mlp.gate", "mlp.up", "mlp.down", "self_attn.q",
                                     "self_attn.k", "self_attn.v", "self_attn.o")}
        self.weights["model.layers.0.mlp.up_proj.weight"] = torch.tensor(_NF4).repeat(2, 4).half()
        self.weights["model.layers.0.mlp.gate_proj.weight"] = torch.arange(-7, 8).repeat(10)[:128].reshape(2, 64).half()
        self.weights["lm_head.weight"] = torch.randn(3, 64, generator=gen)
        self.file = self.source / "model.safetensors"
        save_file(self.weights, self.file)
        self.minimum = 7 * (64 + 8) + 3 * 64 * 4

    def test_progress_counts_and_interrupted_export(self):
        events = []
        result = export_mixed(self.source, self.packed, memory_budget=self.minimum,
                              progress=lambda *item: events.append(item))
        self.assertEqual(result["payload_bytes"], self.minimum)
        self.assertEqual(events, [("measure", i, 7) for i in range(1, 8)]
                         + [("encode", i, 8) for i in range(1, 9)])

        def stop(stage, done, total):
            if stage == "encode":
                raise RuntimeError("interrupted")
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            export_mixed(self.source, self.restored, memory_budget=self.minimum, progress=stop)
        self.assertFalse(self.restored.exists())
        with self.assertRaisesRegex(TypeError, "callable"):
            plan_mixed(self.source, memory_budget=self.minimum, progress=True)

    def test_dense_checkpoint_rejects_route_profile(self):
        with self.assertRaisesRegex(ValueError, "MoE checkpoint"):
            plan_mixed(self.source, memory_budget="1GB", routing_profile={})

    def test_automatic_formats_and_threshold(self):
        plan = plan_mixed(self.source, max_relative_mse=0.)
        self.assertEqual(plan["counts"], {"uniform": 1, "nf4": 1, "original": 5})
        self.assertTrue(all(row["relative_mse"] == 0 for row in plan["rows"]))
        self.assertEqual(plan["retained_bytes"], 3 * 64 * 4)
        with self.assertRaisesRegex(ValueError, "infeasible"):
            plan_mixed(self.source, max_relative_mse=0., memory_budget=self.minimum)

    def test_budget_and_determinism(self):
        a = plan_mixed(self.source, memory_budget=self.minimum)
        b = plan_mixed(self.source, memory_budget=self.minimum + 64)
        self.assertEqual(a["payload_bytes"], self.minimum)
        self.assertEqual(b["counts"]["int8"], 1)
        self.assertEqual(b["payload_bytes"], self.minimum + 64)
        self.assertLess(sum(r["squared_error"] for r in b["rows"]), sum(r["squared_error"] for r in a["rows"]))
        self.assertEqual(b, plan_mixed(self.source, memory_budget=self.minimum + 64))
        self.assertEqual(plan_mixed(self.source, memory_budget="1GiB")["counts"]["original"], 5)

    def test_allocate_skips_expensive_upgrades_and_stale_entries(self):
        def options(a, b):
            return [dict(method=m, bytes=size, squared_error=loss, relative_mse=loss)
                    for m, size, loss in (("uniform", 1, a), ("int8", 3, b), ("original", 6, 0))]
        used, picks = _allocate({"a": options(10, 1), "b": options(4, 2)}, 3, 9, None)
        self.assertEqual(used, 9)
        self.assertEqual([r["method"] for r in picks.values()], ["int8", "int8"])

    def test_reconstruction_and_payload(self):
        plan = export_mixed(self.source, self.packed, memory_budget=self.minimum + 64)
        self.assertFalse((self.packed / "modeling_custom.py").exists())
        packed_bytes = sum(x.numel() * x.element_size() for file in self.packed.glob("*.safetensors")
                           for x in load_file(file).values())
        self.assertEqual(plan["payload_bytes"], packed_bytes)
        self.assertEqual(restore_mixed(self.packed, self.restored), plan["checkpoint_bytes"])
        self.assertTrue((self.restored / "tokenizer.json").is_file())
        self.assertEqual(plan_model(self.restored)["projection_count"], 7)
        restored = {k: v for file in self.restored.glob("*.safetensors") for k, v in load_file(file).items()}
        self.assertEqual(restored.keys(), self.weights.keys())
        self.assertTrue(torch.equal(restored["lm_head.weight"], self.weights["lm_head.weight"]))
        for row in plan["rows"]:
            key = row["name"]
            self.assertEqual(restored[key].dtype, self.weights[key].dtype)
            diff = restored[key].double() - self.weights[key].double()
            self.assertAlmostEqual(row["squared_error"], diff.square().sum().item())

    def test_all_precisions_and_output_chunks(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            w = torch.randn(4, 128).to(dtype)
            w[0].zero_()
            for method in ("uniform", "nf4", "int8"):
                codes, scales = _pack(w, method)
                decoded = _unpack(method, codes, scales, dtype)
                self.assertFalse(decoded[0].any())
                self.assertTrue(torch.isfinite(decoded).all())
                self.assertEqual(dtype, decoded.dtype)
                layer = torch.nn.Linear(128, 4, dtype=dtype)
                packed = _MixedLinear(layer, method, codes, scales, dtype)
                x = torch.ones(1, 128, dtype=dtype)
                torch.testing.assert_close(packed(x), torch.nn.functional.linear(x, decoded, layer.bias))

    def test_corrupt_shard_is_rejected(self):
        export_mixed(self.source, self.packed, memory_budget=self.minimum)
        shard = next(self.packed.glob("*.safetensors"))
        data = {k: v.clone() for k, v in load_file(shard).items()}
        data[next(k for k in data if k.endswith(".scales"))][0, 0] = float("nan")
        save_file(data, shard, metadata={"format": "quantgran-mixed-v1"})
        with self.assertRaisesRegex(ValueError, "scales"):
            restore_mixed(self.packed, self.restored)
        self.assertFalse(self.restored.exists())

    def test_sharded_input_and_output(self):
        with patch("quantgran.mixed._SHARD_BYTES", 100):
            first = export_mixed(self.source, self.packed, memory_budget=self.minimum + 64)
            restore_mixed(self.packed, self.restored)
        self.assertGreater(len(list(self.packed.glob("*.safetensors"))), 1)
        self.assertGreater(len(list(self.restored.glob("*.safetensors"))), 1)
        next_plan = plan_mixed(self.restored, memory_budget=self.minimum)
        self.assertEqual(first["checkpoint_bytes"], next_plan["checkpoint_bytes"])
        self.assertEqual(next_plan["payload_bytes"], self.minimum)

    def test_unsafe_manifest_and_overwrite(self):
        export_mixed(self.source, self.packed, memory_budget=self.minimum)
        with self.assertRaises(FileExistsError):
            export_mixed(self.source, self.packed, memory_budget=self.minimum)
        path = self.packed / "quantgran.json"
        meta = json.loads(path.read_text())
        next(iter(meta["tensors"].values()))["file"] = "../model.safetensors"
        path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "shard"):
            restore_mixed(self.packed, self.restored)
        self.assertFalse(self.restored.exists())

    def test_interrupted_export_is_not_published(self):
        with patch("quantgran.mixed._write", side_effect=OSError("disk full")), self.assertRaises(OSError):
            export_mixed(self.source, self.packed, max_relative_mse=.02)
        self.assertFalse(self.packed.exists())
        self.assertEqual(list(self.root.iterdir()), [self.source])

    def test_bad_inputs(self):
        for args in ({}, {"max_relative_mse": float("nan")}, {"max_relative_mse": True},
                     {"memory_budget": True}, {"memory_budget": 0}, {"memory_budget": self.minimum - 1}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                plan_mixed(self.source, **args)
        next(iter(self.weights.values()))[0, 0] = float("inf")
        save_file(self.weights, self.file)
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            plan_mixed(self.source, max_relative_mse=.1)

    def test_cli(self):
        path = self.root / "plan.json"
        with contextlib.redirect_stdout(io.StringIO()):
            main(["plan", str(self.source), "--json", str(path), "--max-relative-mse", ".02"])
            main(["export", str(self.source), str(self.packed), "--max-relative-mse", ".02"])
            main(["restore", str(self.packed), str(self.restored)])
        meta = json.loads((self.packed / "quantgran.json").read_text())
        self.assertEqual(json.loads(path.read_text()), meta["plan"])
