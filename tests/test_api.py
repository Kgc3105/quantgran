"""The baseline is independent of today's __all__, signatures and type annotations."""
from contextlib import redirect_stderr
from importlib.resources import files
from importlib.util import find_spec
import inspect
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import torch
from safetensors.torch import load_file

import quantgran as qg
from quantgran import experimental, types
from quantgran.optimize_cli import main
from api_v1 import CALLS, REQUIRED
from fixtures.make_legacy import digest


def unpack(version, folder):
    archive = Path(__file__).parent / "fixtures" / f"synthetic-{version}.zip"
    with ZipFile(archive) as z:
        for name in z.namelist():
            if Path(name).name != name:
                raise ValueError("Expected flat fixture files")
            (folder / name).write_bytes(z.read(name))
    expected = json.loads((folder / "expected.json").read_bytes())
    assert expected["version"] == version
    return expected["digest"]


class Decoder(torch.nn.Module):
    config = SimpleNamespace(model_type="qwen2", max_position_embeddings=128)

    def __init__(self):
        super().__init__()
        self.table = torch.nn.Embedding(16, 16)
        self.eval()

    def get_input_embeddings(self):
        return self.table

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.table(input_ids), past_key_values=1)


class PublicAPI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.ids = torch.tensor([[1, 2, 3]])

    def test_legacy_names_parameters_defaults_and_annotations(self):
        self.assertTrue(files("quantgran").joinpath("py.typed").is_file())
        self.assertEqual(len(set(qg.__all__)), len(qg.__all__))
        with qg.inference_session(Decoder(), self.ids) as session:
            session_type = type(session)
        for name, expected in CALLS.items():
            with self.subTest(name=name):
                owner, _, member = name.partition(".")
                if owner != "Session":
                    self.assertIn(owner, qg.__all__)
                target = session_type if owner == "Session" else getattr(qg, owner)
                if member:
                    target = getattr(target, member)
                if not expected:
                    continue
                sig = inspect.signature(target)
                for p in sig.parameters.values():
                    if p.name != "self":
                        self.assertIsNot(p.annotation, sig.empty, p.name)
                self.assertIsNot(sig.return_annotation, sig.empty)
                if name == "pack_weight":
                    # The new conversion pass is strictly opt-in. Keep comparing
                    # every legacy parameter against the frozen 1.0 signature.
                    extra = sig.parameters["refine_scales"]
                    self.assertEqual(extra.kind, inspect.Parameter.KEYWORD_ONLY)
                    self.assertIs(extra.default, False)
                    sig = sig.replace(parameters=[p for p in sig.parameters.values() if p != extra])
                if name == "optimize":
                    # Only loaded models can omit the checkpoint budget.
                    budget = sig.parameters["memory_budget"]
                    self.assertIsNone(budget.default)
                    self.assertEqual(budget.kind, inspect.Parameter.KEYWORD_ONLY)
                    with self.assertRaisesRegex(TypeError, "memory_budget"):
                        qg.optimize("checkpoint")
                    sig = sig.replace(parameters=[p.replace(default=sig.empty) if p == budget else p
                                                  for p in sig.parameters.values()])
                    batch = sig.parameters["batch_size"]
                    self.assertEqual(batch.kind, inspect.Parameter.KEYWORD_ONLY)
                    self.assertEqual(batch.default, 1)
                    sig = sig.replace(parameters=[p for p in sig.parameters.values() if p != batch])
                bare = sig.replace(parameters=[p.replace(annotation=sig.empty) for p in sig.parameters.values()],
                                   return_annotation=sig.empty)
                self.assertEqual(str(bare), expected)
        self.assertIs(qg.qwen_inference, qg.inference_session)
        self.assertEqual(set(experimental.__all__),
                         {"qwen_nf4_decode", "qwen_decode_graph", "moe_decode", "benchmark_moe"})
        for name in experimental.__all__:
            self.assertIs(getattr(qg, name), getattr(experimental, name))

    def test_read_02_projections(self):
        expected = unpack("0.2.0", self.folder)
        weights = {p.stem: qg.PackedWeight.load(p).dequantize()
                   for p in self.folder.glob("*.safetensors")}
        self.assertEqual(set(weights), {"nf4", "uniform", "awq", "gptq"})
        self.assertEqual(digest(weights), expected)

    def test_required_report_fields(self):
        for name, fields in REQUIRED.items():
            with self.subTest(report=name):
                self.assertTrue(set(fields.split()) <= getattr(types, name).__required_keys__)

    def test_corrupt_data_has_a_checkpoint_error(self):
        unpack("0.7.0", self.folder)
        path = next(self.folder.glob("*.safetensors"))
        path.write_bytes(b"truncated")
        with self.assertRaises(qg.CheckpointError):
            qg.PackedWeight.load(path)
        with self.assertRaises(qg.CheckpointError):
            qg.restore_mixed(self.folder, self.folder / "invalid")
        self.assertFalse((self.folder / "invalid").exists())

    @unittest.skipUnless(find_spec("accelerate") and find_spec("transformers"), "requires the mixed extra")
    def test_run_old_dense_and_routed_exports(self):
        for version in ("0.7.0", "0.9.0.dev0"):
            with self.subTest(version=version):
                folder = self.folder / version
                folder.mkdir()
                unpack(version, folder)
                model = qg.load_mixed(folder)
                with qg.inference_session(model, self.ids, new_tokens=2) as session:
                    expected = session.generate(self.ids)
                with qg.optimize(folder, device="cpu", prompt_tokens=8, new_tokens=2,
                                 objective="memory", memory_budget="1GiB") as optimized:
                    self.assertTrue(optimized.report["reused"])
                    self.assertTrue(torch.equal(expected, optimized.generate(self.ids)))

    def test_restore_old_dense_and_routed_exports(self):
        for version in ("0.7.0", "0.9.0.dev0"):
            with self.subTest(version=version):
                folder = self.folder / version
                folder.mkdir()
                expected = unpack(version, folder)
                plan = qg.plan_runtime(folder, memory_budget="1GiB", prompt_tokens=8)
                self.assertTrue(plan["packed"] and plan["fits"])
                self.assertIs(type(plan["estimated_bytes"]), int)
                self.assertTrue(types.RuntimePlan.__required_keys__ <= plan.keys())
                out = folder / "dense"
                size = qg.restore_mixed(folder, out)
                weights = {k: t for p in out.glob("*.safetensors") for k, t in load_file(p).items()}
                self.assertEqual(digest(weights), expected)
                self.assertEqual(size, sum(w.numel() * w.element_size() for w in weights.values()))

    def test_report_and_plan_contracts(self):
        unpack("0.7.0", self.folder)
        src = self.folder / "dense"
        qg.restore_mixed(self.folder, src)
        report = qg.analyze_model(src, max_relative_mse=.02)
        self.assertIsInstance(report, qg.ModelReport)
        fields = {"model", "model_type", "revision", "checkpoint_bytes", "retained_bytes",
                  "projection_count", "projection_weights", "components", "budget_bytes",
                  "storage", "highest_fitting_bits"}
        self.assertTrue(fields <= qg.plan_model(src).keys())
        self.assertTrue(fields | {"device", "analyzed_bytes", "matrices", "weights", "rows",
                                  "width_summary", "no_passing_width"} <= report.keys())
        self.assertTrue({"bits", "bytes", "fits"} <= report["storage"][0].keys())
        self.assertTrue({"name", "shape", "g64", "tensor", "minimum_bits_g64"} <= report["rows"][0].keys())
        plan = qg.plan_mixed(src, memory_budget="1GiB")
        self.assertTrue(types.MixedPlan.__required_keys__ <= plan.keys())
        self.assertTrue(types.ProjectionPlan.__required_keys__ <= plan["rows"][0].keys())
        self.assertEqual(qg.export_mixed(src, self.folder / "copy", memory_budget="1GiB"), plan)
        self.assertEqual(json.loads(json.dumps(plan)), plan)

    def test_optimizer_return_shapes_and_lifetime(self):
        unpack("0.7.0", self.folder)
        with patch("quantgran.optimizer.load_mixed", return_value=Decoder()):
            with qg.optimize(self.folder, memory_budget="1GiB", prompt_tokens=5, new_tokens=3,
                             objective="memory", device="cpu") as handle:
                self.assertTrue(types.OptimizationReport.__required_keys__ <= handle.report.keys())
                self.assertTrue(handle.report["reused"])
                self.assertNotIn("quality", handle.report)
                with self.assertRaisesRegex(qg.InvalidInputError, "torch.long"):
                    handle.generate(self.ids.float())
                output = handle.generate(self.ids)
                self.assertEqual(output.shape, (1, 3))
                self.assertEqual(output.dtype, torch.long)
                with handle.session(self.ids) as (session, prompt):
                    self.assertTrue(torch.equal(output, torch.cat(list(session.stream(prompt)), dim=1)))
                    with self.assertRaises(qg.SessionError):
                        handle.close()
                self.assertEqual(handle.report["selections"]["3"]["backend"], "eager")
                with self.assertRaises(qg.SessionError):
                    session.generate(prompt)
            handle.close()
            with self.assertRaises(qg.SessionError):
                handle.generate(self.ids)

    def test_measurement_return_contracts(self):
        model = Decoder()
        samples = [self.ids]
        self.assertTrue(types.InferenceOptions.__required_keys__ <= qg.inference_options(model, self.ids).keys())
        throughput = qg.measure_throughput(model, self.ids, steps=1, repeats=1)
        self.assertTrue(types.ThroughputReport.__required_keys__ <= throughput.keys())
        self.assertEqual(len(throughput["raw_prefill_ms"]), 1)
        perplexity = qg.window_perplexity(model, self.ids[0], windows=1, length=2)
        self.assertTrue(types.PerplexityReport.__required_keys__ <= perplexity.keys())
        fisher = qg.empirical_fisher(model, samples, ["table.weight"])
        self.assertEqual(fisher["table.weight"].shape, model.table.weight.shape)
        self.assertEqual(fisher["table.weight"].dtype, torch.float32)
        rows = qg.layer_sensitivity(model, samples, {"table.weight": {"same": model.table.weight}}, fisher=fisher)
        self.assertEqual(rows, [dict(name="table.weight", trial="same", kl=0., positions=2, mse=0., fisher_score=0.)])

    def test_errors_and_future_format(self):
        for exc in (qg.BudgetError, qg.CheckpointError, qg.QualityError, qg.InvalidInputError):
            self.assertTrue(issubclass(exc, ValueError))
            self.assertTrue(issubclass(exc, qg.QuantGranError))
        self.assertTrue(issubclass(qg.SessionError, RuntimeError))
        self.assertTrue(issubclass(qg.DeviceMemoryError, MemoryError))
        unpack("0.7.0", self.folder)
        with self.assertRaises(qg.BudgetError):
            qg.optimize(self.folder, memory_budget=1, device="cpu", prompt_tokens=5)
        with self.assertRaises(qg.InvalidInputError):
            qg.plan_runtime(self.folder, memory_budget=1, device="typo", prompt_tokens=5)
        path = self.folder / "quantgran.json"
        meta = json.loads(path.read_bytes())
        for invalid in ("{", json.dumps(dict(meta, format="quantgran-mixed-v99")),
                        json.dumps(dict(meta, tensors={"x": None})), json.dumps(dict(meta, plan={"group": 64}))):
            path.write_text(invalid)
            with self.assertRaises(qg.CheckpointError):
                qg.restore_mixed(self.folder, self.folder / "invalid")
            with self.assertRaises(qg.CheckpointError):
                qg.load_mixed(self.folder)
            with self.assertRaises(qg.CheckpointError):
                qg.plan_runtime(self.folder, memory_budget=999, prompt_tokens=5)
            self.assertFalse((self.folder / "invalid").exists())

    def test_cli_errors_are_actionable(self):
        unpack("0.7.0", self.folder)
        err = io.StringIO()
        with redirect_stderr(err), self.assertRaises(SystemExit) as exit_code:
            main([str(self.folder), "--plan", "--memory-budget", "0GiB"])
        self.assertEqual(exit_code.exception.code, 2)
        self.assertIn("budget", err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())
