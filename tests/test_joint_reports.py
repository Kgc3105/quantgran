"""Keep example checks independent of imports from a GPU runtime."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import unittest


def report_module():
    path = Path(__file__).resolve().parents[1]/"examples"/"joint_report.py"
    spec = importlib.util.spec_from_file_location("joint_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class JointReport(unittest.TestCase):
    def test_five_model_gpu_evidence(self):
        root = Path(__file__).resolve().parents[1]
        data = json.loads((root/"benchmarks/joint-rtx8000.json").read_bytes())
        report = report_module()
        self.assertEqual(set(data["models"]), {"qwen2", "qwen3", "qwen35", "tiny", "smol"})
        self.assertFalse(data["long_only"])
        self.assertTrue(all("skipped" not in model for model in data["models"].values()))
        report.render(data)
        for model in data["models"].values():
            for name, path in model["paths"].items():
                for length, row in path["runs"].items():
                    self.assertLessEqual(int(length)+row["generated"]-1, model["context"])
                    source = model["paths"][name.split("_")[0]+"_fp16"]["runs"][length]
                    self.assertEqual(row["endpoint_ids"][0], source["endpoint_ids"][0])
        data["models"]["qwen3"]["paths"]["int4_k8v4"]["runs"].pop("32768")
        with self.assertRaisesRegex(ValueError, "Unmatched timing"):
            report.render(data)

    def test_timing_includes_first_token_once(self):
        report = report_module()
        row = dict(prompt=512, generated=256, repeats=2, peak_bytes=1024, kv_bytes=60, fp16_kv_bytes=120,
                   prefill_ms=10., samples=[{"prefill_ms": 10., "256": 255.}]*2,
                   points={"256": dict(tokens_s=1000., total_ms=265., decode_ms=255.)})
        report.validate_run(row, True)
        with self.assertRaises(ValueError):
            report.validate_run(row, False)
        row["points"]["256"]["tokens_s"] = 256000/255
        with self.assertRaises(ValueError):
            report.validate_run(row, True)

    def test_quality_pairs(self):
        report = report_module()
        task = dict(indices=list(range(64)), labels=[0]*64, predictions=[0]*64, correct=64, accuracy=1.)
        result = dict(positions=512, windows=[dict(correct=64, nll=0., start=i*321) for i in range(8)],
                      perplexity=1., arc=task, boolq=deepcopy(task))
        report.validate_quality(result, result)
        broken = deepcopy(result)
        broken["arc"]["indices"].reverse()
        with self.assertRaises(ValueError):
            report.validate_quality(broken, result)
        broken = deepcopy(result)
        broken["perplexity"] = 1.1
        with self.assertRaises(ValueError):
            report.validate_quality(broken, result)
