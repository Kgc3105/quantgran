from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from safetensors.torch import save_file

from quantgran import read_packed_linear


def pack_rows(values, order=range(8)):
    # Independent fixture writer using Python integer operations.
    return torch.tensor([sum(int(row[j]) << (4 * i) for i, j in enumerate(order))
                         for row in values], dtype=torch.int64).int().view(-1, 1)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.values = torch.arange(64).reshape(8, 8).mul(3).add(torch.arange(8)[:, None]) % 16
        self.scales = torch.arange(1, 17).float().reshape(2, 8) / 16
        self.zeros = torch.arange(1, 17).reshape(2, 8).clamp_max(15)

    def write(self, data, file="a"):
        save_file({"proj." + k: v.contiguous() for k, v in data.items()},
                  self.path / f"{file}.safetensors")

    def test_gptq_versions_and_nonconsecutive_groups(self):
        ids = torch.tensor([0, 1] * 4, dtype=torch.int32)
        self.write(dict(scales=self.scales, g_idx=ids), "b")
        for layout, offset in (("gptq-v1", 1), ("gptq-v2", 0)):
            self.write(dict(qweight=pack_rows(self.values.T).T, qzeros=pack_rows(self.zeros-offset)))
            result = read_packed_linear(self.path, "proj", layout=layout)
            expected = ((self.values - self.zeros[ids]) * self.scales[ids]).T
            torch.testing.assert_close(result, expected)

    def test_awq_interleaving_and_signed_words(self):
        order = [0, 2, 4, 6, 1, 3, 5, 7]
        self.write(dict(qweight=pack_rows(self.values, order), qzeros=pack_rows(self.zeros, order),
                        scales=self.scales.half()))
        result = read_packed_linear(self.path, "proj", layout="awq-gemm")
        ids = torch.arange(8) // 4
        torch.testing.assert_close(result, ((self.values - self.zeros[ids]) * self.scales[ids]).T)

    def test_reject_missing_unsupported_and_ambiguous(self):
        for layout in ("awq-gemv", "awq-gemm", "gptq-v1"):
            with self.assertRaises(ValueError):
                read_packed_linear(self.path, "proj", layout=layout)
        self.write(dict(qweight=pack_rows(self.values.T).T, qzeros=pack_rows(self.zeros),
                        scales=self.scales))
        with self.assertRaisesRegex(ValueError, "overflow"):
            read_packed_linear(self.path, "proj", layout="gptq-v1")
