"""Keep example checks independent of imports from a GPU runtime."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import unittest


def report_module():
    path = Path(__file__).resolve().parents[1]/"examples"/"joint_report.py"
    spec = importlib.util.spec_from_file_location("joint_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class JointReport(unittest.TestCase):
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
