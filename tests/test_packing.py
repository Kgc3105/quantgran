from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from safetensors.torch import save_file

from quantgran import PackedWeight, pack_weight, simulate


class PackTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(41)
        self.w = torch.randn(12, 128, generator=generator)
        self.x = torch.randn(20, 128, generator=generator)

    def test_payload_roundtrip(self):
        original = self.w.clone()
        with TemporaryDirectory() as folder:
            for method in ("uniform", "gptq", "awq", "nf4"):
                p = pack_weight(self.w, method, calibration=self.x)
                path = Path(folder) / f"{method}.safetensors"
                p.save(path)
                restored = PackedWeight.load(path)
                self.assertEqual(restored.method, method)
                self.assertEqual(restored.shape, self.w.shape)
                self.assertEqual(restored.group, 64)
                self.assertEqual(p.payload_bytes, 12 * (64 + 8) + (512 if method == "awq" else 0))
                self.assertGreater(path.stat().st_size, p.payload_bytes)
                torch.testing.assert_close(restored.dequantize(), p.dequantize(), rtol=0, atol=0)
                with self.assertRaises(FileExistsError):
                    restored.save(path)
            wrong = Path(folder) / "wrong.safetensors"
            save_file({"weight": self.w}, wrong)
            with self.assertRaises(ValueError):
                PackedWeight.load(wrong)
        self.assertTrue(torch.equal(original, self.w))

    def test_uniform_matches_existing_simulator(self):
        self.w[0].zero_()
        p = pack_weight(self.w, "uniform")
        self.assertEqual(p.bpw, 4.5)
        torch.testing.assert_close(p.dequantize(), simulate(self.w, group=64))
        self.assertTrue((p.codes[0] == 0x88).all())

    def test_nf4_nibbles(self):
        w = torch.tensor([[-1., 1., 0., .07958029955625534]])
        p = pack_weight(w, "nf4", group=4)
        self.assertEqual(p.codes.tolist(), [[0x0f, 0x78]])
        torch.testing.assert_close(p.dequantize(), w)

    @unittest.skipUnless(find_spec("bitsandbytes"), "optional bitsandbytes integration")
    def test_bitsandbytes_parity(self):
        import bitsandbytes.functional as bnb
        for group in (64, 128):
            ours = pack_weight(self.w, "nf4", group=group)
            other = pack_weight(self.w, "nf4", group=group, backend="bitsandbytes")
            raw, state = bnb.quantize_4bit(self.w, blocksize=group, quant_type="nf4")
            self.assertTrue(torch.equal(ours.codes, other.codes))
            torch.testing.assert_close(other.dequantize(), bnb.dequantize_4bit(raw, state))

    def test_gptq_identity_and_dead_channels(self):
        for x in (torch.eye(128), torch.zeros_like(self.x)):
            result = pack_weight(self.w, "gptq", calibration=x)
            torch.testing.assert_close(result.dequantize(), simulate(self.w, group=64))

    def test_gptq_matches_sequential_reference_across_blocks(self):
        w = torch.cat((self.w, self.w[:, :64]), dim=1)
        x = torch.cat((self.x, self.x[:, :64]), dim=1)
        gram = x.T @ x / len(x)
        order = gram.diag().argsort(descending=True, stable=True)
        gram.diagonal().add_(gram.diag().mean() * .01)
        chol = torch.linalg.cholesky(gram[order][:, order])
        upper = torch.linalg.cholesky(torch.cholesky_inverse(chol), upper=True)
        steps = w.reshape(len(w), -1, 64).abs().amax(-1) / 7
        work = w[:, order].clone()
        out = torch.empty_like(w)
        for i, idx in enumerate(order):
            step = steps[:, idx // 64]
            q = (work[:, i] / step).round().clamp(-7, 7) * step
            out[:, idx] = q
            work[:, i:] -= torch.outer((work[:, i] - q) / upper[i, i], upper[i, i:])
        packed = pack_weight(w, "gptq", calibration=x)
        torch.testing.assert_close(packed.dequantize(), out)

    def test_awq_retains_unscaled_candidate(self):
        x = self.x.clone()
        x[:, 1] *= 25
        p = pack_weight(self.w, "awq", calibration=x)
        baseline = simulate(self.w, group=64)
        loss = lambda y: ((self.w - y) @ x.T).square().mean()
        self.assertLessEqual(loss(p.dequantize()), loss(baseline))
        self.assertTrue((p.input_scale > 0).all())

    def test_invalid_calibration_and_formats(self):
        for method in ("awq", "gptq"):
            for bad in [None, self.x[:, :-1], self.x[:0], self.x * float("nan")]:
                with self.assertRaises(ValueError):
                    pack_weight(self.w, method, calibration=bad)
        with self.assertRaises(ValueError):
            pack_weight(self.w, "nf4", group=62)
        with self.assertRaises(ValueError):
            pack_weight(self.w, "custom")
        with self.assertRaises(ValueError):
            PackedWeight("uniform", torch.zeros(2, 4, dtype=torch.uint8), torch.ones(2, 1))
