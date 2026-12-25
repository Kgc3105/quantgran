from types import SimpleNamespace
import unittest

import torch

from quantgran import empirical_fisher, layer_sensitivity


class Bigram(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(2, 2))

    def forward(self, input_ids, use_cache=False):
        return SimpleNamespace(logits=self.weight[input_ids])


class SensitivityTests(unittest.TestCase):
    def setUp(self):
        self.model = Bigram().eval()
        self.samples = [torch.tensor([[0, 0]]), torch.tensor([[0, 1]])]

    def test_squared_gradient_before_average(self):
        # Opposite scores cancel if averaged before squaring.
        w = self.model.weight
        w.grad = torch.ones_like(w)
        fisher = empirical_fisher(self.model, self.samples, ["weight"])
        expected = torch.tensor([[0.25, 0.25], [0., 0.]])
        torch.testing.assert_close(fisher["weight"], expected)
        self.assertIs(self.model.weight, w)
        self.assertTrue(torch.equal(w.grad, torch.ones_like(w)))

    def test_known_forward_kl_and_diagonal_score(self):
        w = self.model.weight.requires_grad_(False)
        replacement = torch.tensor([[1., -1.], [0., 0.]])
        fisher = empirical_fisher(self.model, self.samples, ["weight"])
        rows = layer_sensitivity(self.model, self.samples,
                                 {"weight": {"base": w, "changed": replacement}}, fisher=fisher)
        self.assertEqual(rows[0]["kl"], 0.)
        self.assertAlmostEqual(rows[1]["kl"], torch.tensor(1.).cosh().log().item(), places=6)
        self.assertEqual(rows[1]["fisher_score"], .25)
        self.assertIs(self.model.weight, w)
        self.assertFalse(w.requires_grad)
        self.assertFalse(w.any())

    def test_reject_invalid_inputs(self):
        with self.assertRaises(ValueError):
            layer_sensitivity(self.model, self.samples, {"weight": {"bad": torch.ones(1, 2)}})
        with self.assertRaises(ValueError):
            empirical_fisher(self.model.train(), self.samples, ["weight"])
