"""No downloads or optional transformers dependency required."""
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from quantgran import InvalidInputError, SessionError, optimize, plan_runtime
from quantgran.optimize_cli import main
from test_api import unpack


class CounterModel(torch.nn.Module):
    """Next token depends on both the last token and its logical position."""
    config = SimpleNamespace(model_type="qwen2", vocab_size=16, max_position_embeddings=128)

    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(16, 2)
        self.calls = []
        self.eval()

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, attention_mask, position_ids, past_key_values, **kwargs):
        self.calls.append((input_ids.clone(), attention_mask.clone(), position_ids.clone(), past_key_values))
        pred = (input_ids[:, -1:] + position_ids[:, -1:] + 1) % 16
        return SimpleNamespace(logits=torch.nn.functional.one_hot(pred, 16).float(),
                               past_key_values=attention_mask.size(1))


class Tokenizer:
    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=torch.tensor([[int(c) for c in text]], dtype=torch.long))

    def decode(self, ids, **kwargs):
        return ",".join(map(str, ids.tolist()))


class BatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        unpack("0.7.0", self.path)
        self.model = CounterModel()
        loader = patch("quantgran.optimizer.load_mixed", return_value=self.model)
        loader.start()
        self.addCleanup(loader.stop)
        self.options = dict(memory_budget="1GiB", prompt_tokens=6, new_tokens=4, device="cpu")
        self.handle = optimize(self.path, **self.options, batch_size=2)
        self.addCleanup(self.handle.close)
        self.handle._tokenizer = Tokenizer()

    def test_masks_positions_cache_and_memory(self):
        plan = self.handle.report["runtime"]
        self.assertEqual(plan["batch_size"], 2)
        single = plan_runtime(self.path, **self.options)
        self.assertEqual(plan["kv_cache_bytes"], single["kv_cache_bytes"] * 2)
        self.assertGreater(plan["estimated_bytes"], single["estimated_bytes"])
        result = self.handle.generate_batch(["2", "025", "4"], new_tokens=[1, 3, 2])
        self.assertEqual(result, ["3", "8,12,1", "5,7"])
        self.assertEqual(len(self.model.calls), 5)
        first, second, third, fourth, _ = self.model.calls
        self.assertEqual(first[0].tolist(), [[0, 0, 2], [0, 2, 5]])
        self.assertEqual(first[1].tolist(), [[0, 0, 1], [1, 1, 1]])
        self.assertEqual(first[2].tolist(), [[0, 0, 0], [0, 1, 2]])
        self.assertIsNone(first[3])
        self.assertEqual(second[1][:, -1].tolist(), [0, 1])
        self.assertEqual(third[3], 4)
        self.assertIsNone(fourth[3])
        self.assertEqual(self.handle.report["selections"], {})

    def test_independent_stopping_and_owned_storage(self):
        ids = torch.tensor([[2], [8]])
        out = self.handle.generate_batch(ids, eos_token_id=[3, 11])
        self.assertEqual([r.tolist() for r in out], [[[3]], [[9, 11]]])
        self.assertEqual(len(self.model.calls), 2)
        self.assertTrue(all(r.dtype == torch.long and r.device == ids.device for r in out))
        out[0].zero_()
        self.assertEqual(self.handle.generate_batch([ids[:1]], new_tokens=2)[0].tolist(), [[3, 5]])
        self.assertEqual(ids.tolist(), [[2], [8]])

    def test_input_guards_and_cleanup(self):
        for prompts in ([], "single", ["2", 3], [torch.ones(1, 1)], [""], ["1234567"],
                        torch.empty(0, 3, dtype=torch.long), torch.tensor([1]), torch.tensor([[-1, 16]])):
            with self.subTest(prompts=prompts), self.assertRaises(InvalidInputError):
                self.handle.generate_batch(prompts)
        for n in (0, 5, True, [1], [2, 7], [True, 2], 1.1):
            with self.assertRaises(InvalidInputError):
                self.handle.generate_batch(["2", "3"], new_tokens=n)
        for eos in (-1, 16, [], [False]):
            with self.assertRaises(InvalidInputError):
                self.handle.generate_batch(["2"], eos_token_id=eos)
        self.assertFalse(self.model.calls)
        self.assertEqual(self.handle.generate_batch(["2"], new_tokens=1), ["3"])
        self.handle.close()
        with self.assertRaises(SessionError):
            self.handle.generate_batch(["2"])
        with self.assertRaises(InvalidInputError):
            optimize(self.path, **self.options, batch_size=0)

    def test_batch_cli_and_json(self):
        args = [str(self.path), "--device", "cpu", "--memory-budget", "1GiB", "--prompt-tokens", "6",
                "--batch-size", "2", "--new-tokens", "2", "--prompt", "2", "--prompt", "025",
                "--eos-token-id", "3"]
        transformers = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: Tokenizer()))
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.dict(sys.modules, transformers=transformers), redirect_stdout(stdout), redirect_stderr(stderr):
            main(args)
        self.assertEqual(json.loads(stdout.getvalue()), ["3", "8,12"])
        report = json.loads(stderr.getvalue())
        self.assertEqual(report["runtime"]["batch_size"], 2)
        self.assertNotIn("025", stderr.getvalue())
