"""Check the archived trials and GPU benchmark protocol without a GPU."""
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
import unittest
from unittest.mock import Mock, patch

# Installed-wheel CI runs outside the checkout. Keep the wheel first on sys.path.
with patch.object(sys, "path", [*sys.path, str(Path(__file__).resolve().parents[1])]):
    from examples import qwen35_engines as engines
    from examples.engine_compare import fingerprint


class GPUTrialTests(unittest.TestCase):
    def test_recorded_trials(self):
        data = json.loads(engines.REFERENCE.read_bytes())
        prompts = engines.frozen_prompts(data)
        self.assertEqual(data["errors"], {})
        self.assertGreaterEqual(data["results"]["llama.cpp"]["process_gpu_mib"], 4096)
        for i, prompt in enumerate(prompts):
            rows = {key: result["rows"][i] for key, result in data["results"].items()}
            for row in rows.values():
                raw = row["raw_request_ms"]
                self.assertEqual(row["prompt_sha256"], fingerprint(prompt))
                self.assertEqual(len(row["output_ids"]), engines.COUNT)
                self.assertEqual(len(raw), engines.REPEATS)
                self.assertTrue(all(0 < t < math.inf for t in raw))
                self.assertEqual(row["request_ms"], median(raw))
                self.assertAlmostEqual(row["end_to_end_tokens_s"], 1000 * engines.COUNT / median(raw))
            self.assertEqual(rows["quantgran"]["output_ids"], rows["nf4"]["output_ids"])
            self.assertEqual(rows["llama.cpp"]["output_ids"], rows["fp16"]["output_ids"])
        data["prompts"][0][0] += 1
        with self.assertRaises(ValueError):
            engines.frozen_prompts(data)

    def test_llama_requires_residency_in_own_process(self):
        module = Mock()
        model = module.Llama.return_value
        model.generate.side_effect = lambda *args, **kwargs: iter(range(engines.COUNT))
        prompts = [list(range(n)) for n in engines.LENGTHS]
        with patch.dict(sys.modules, {"llama_cpp": module}), patch.object(engines, "version", return_value="test"), \
                patch.object(engines.subprocess, "check_output") as query, \
                patch.object(engines, "file_digest", return_value="test"):
            query.return_value = f"{os.getpid()+1}, 9000\n{os.getpid()}, 200\n"
            with self.assertRaisesRegex(RuntimeError, "residency"):
                engines.benchmark("llama.cpp", engines.REFERENCE, prompts)
            model.reset.reset_mock()
            query.return_value = f"{os.getpid()}, 8826\n"
            result = engines.benchmark("llama.cpp", engines.REFERENCE, prompts)
            self.assertEqual(result["process_gpu_mib"], 8826)
            self.assertEqual(model.reset.call_count, len(prompts) * (engines.REPEATS + 1))
            self.assertEqual(module.Llama.call_args.kwargs["n_gpu_layers"], -1)
