"""End-to-end checks never use the network or a pretrained checkpoint."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import quantgran as qg
from quantgran._dispatch import fingerprint, read_profile, write_profile


class Profiles(unittest.TestCase):
    def test_decode_stream_reuse_and_device_isolation(self):
        from threading import local
        from quantgran import _streams
        with patch.object(_streams, "_state", local()), patch("torch.cuda.Stream", side_effect=[object(), object()]) as create:
            first = _streams.decode_stream(torch.device("cuda:0"))
            self.assertIs(first, _streams.decode_stream(torch.device("cuda:0")))
            self.assertIsNot(first, _streams.decode_stream(torch.device("cuda:1")))
            self.assertEqual(create.call_count, 2)

    def test_hardware_and_policy_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            def key(cuda, bits):
                return fingerprint(folder, {"device": "cuda:0", "capability": cuda}, {"bits": bits})
            a = key([7, 5], 4)
            self.assertNotEqual(a, key([8, 0], 4))
            self.assertNotEqual(a, key([7, 5], 8))
            write_profile(folder / "profiles", a, "stock")
            self.assertIsNone(read_profile(folder / "profiles", a, ["reference"]))
            self.assertEqual(read_profile(folder / "profiles", a, ["stock"]), "stock")

    def test_bad_policies_do_not_download(self):
        for options in (dict(recent_tokens=False), dict(prefill=-1), dict(kv_cache="int2"),
                        dict(memory_budget="0GiB"), dict(max_context=1), dict(max_accuracy_loss=.01),
                        dict(weights="foo"), dict(device="mps"), dict(objective="other")):
            with self.assertRaises(qg.InvalidInputError):
                qg.load("invalid/model", **options)


@unittest.skipUnless(importlib.util.find_spec("transformers"), "needs transformers")
class Inference(unittest.TestCase):
    def setUp(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        torch.manual_seed(42)
        self.model = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=128,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=64,
            max_position_embeddings=1024, intermediate_size=256, attn_implementation="sdpa")).eval()
        self.ids = torch.arange(15)[None]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_original_and_stream_lifetime(self):
        with qg.inference_session(self.model, self.ids, new_tokens=4, backend="eager") as session:
            expected = session.generate(self.ids)
        with qg.load(self.model, max_context=19) as run:
            self.assertEqual(run.summary()["plan"]["weights"], "original")
            self.assertTrue(torch.equal(expected, run.generate(self.ids, max_new_tokens=4, stop_on_eos=False)))
            stream = run.stream(self.ids, max_new_tokens=4, stop_on_eos=False)
            self.assertTrue(torch.equal(expected[:, :1], next(stream)))
            self.assertFalse(torch.is_inference_mode_enabled())
            with self.assertRaises(qg.SessionError):
                run.generate(self.ids, max_new_tokens=1)
            with self.assertRaises(qg.SessionError):
                run.close()
            stream.close()
            with self.assertRaises(qg.InvalidInputError):
                run.generate(self.ids, max_new_tokens=5)
            self.model.generation_config.eos_token_id = [expected[0, 0].item()]
            self.assertEqual(run.generate(self.ids, max_new_tokens=4).numel(), 1)
        with self.assertRaises(qg.SessionError):
            run.generate(self.ids)
        self.assertFalse(self.model.training)

    def test_packed_matches_existing_implementation(self):
        packed = qg.pack_int4_model(self.model)
        with qg.fast_kv_session(packed, self.ids, new_tokens=5, recent_tokens=3,
                                prefill_chunk_size=7) as session:
            expected = session.generate(self.ids)
        with qg.load(self.model, weights="int4", kv_cache="k8v4", prefill=7, recent_tokens=3) as run:
            self.assertTrue(torch.equal(expected, run.generate(self.ids, max_new_tokens=5, stop_on_eos=False)))
            self.assertEqual(run.summary()["plan"]["chunk"], 7)
        self.assertIsInstance(self.model.model.layers[0].mlp.up_proj, torch.nn.Linear)

    def test_memory_and_budget(self):
        with qg.load(self.model, objective="memory", recent_tokens=4) as run:
            plan = run.summary()["plan"]
            self.assertEqual((plan["weights"], plan["kv_cache"], plan["chunk"]), ("int4", "k8v4", 256))
            run.generate(self.ids, max_new_tokens=3)
        with self.assertRaises(qg.BudgetError):
            qg.load(self.model, memory_budget=plan["estimated_bytes"]-1, recent_tokens=4)
        with qg.load(self.model, memory_budget=plan["estimated_bytes"], recent_tokens=4) as run:
            self.assertEqual(run.summary()["plan"], plan)

    def test_placement_oom_and_pinned_formats(self):
        from quantgran.serving import convert
        def fail_original(model, fmt, device):
            if fmt == "original":
                raise torch.cuda.OutOfMemoryError("simulated placement failure")
            return convert(model, fmt, device)
        with patch("quantgran.serving.convert", side_effect=fail_original):
            with qg.load(self.model, kv_cache="original", prefill="full") as run:
                self.assertEqual(run.summary()["plan"]["weights"], "int8")
                self.assertEqual(run.summary()["recoveries"][0]["stage"], "placement")
                run.generate(self.ids, max_new_tokens=2)
            with self.assertRaises(qg.DeviceMemoryError):
                qg.load(self.model, weights="original")

    def test_prefill_oom_and_validation(self):
        with qg.load(self.model, weights="original", max_accuracy_loss=1,
                     validation=[self.ids], recent_tokens=3) as run:
            with patch("quantgran.serving.choose_backend", side_effect=[
                    torch.cuda.OutOfMemoryError(), torch.cuda.OutOfMemoryError(),
                    ("reference", {}, False)]):
                run.generate(self.ids, max_new_tokens=2)
            report = run.summary()
            self.assertEqual(len(report["recoveries"]), 2)
            self.assertEqual(report["plan"]["weights"], "original")
            self.assertEqual(report["plan"]["chunk"], 512)
            self.assertEqual(report["validation"]["attempts"][-1]["chunk"], 512)

    def test_no_replay_or_error_masking(self):
        with qg.load(self.model, weights="original", prefill="full", kv_cache="original") as run:
            with patch("quantgran.inference._Eager.step", side_effect=torch.cuda.OutOfMemoryError()):
                stream = run.stream(self.ids, max_new_tokens=3, stop_on_eos=False)
                next(stream)
                with self.assertRaisesRegex(qg.DeviceMemoryError, "partial output"):
                    next(stream)
            self.assertFalse(run.summary()["recoveries"])
            with patch("quantgran.serving.choose_backend", side_effect=RuntimeError("bad operator")):
                with self.assertRaisesRegex(RuntimeError, "bad operator"):
                    run.generate(self.ids)
            with patch("quantgran.serving.choose_backend", side_effect=torch.cuda.OutOfMemoryError()):
                with self.assertRaisesRegex(qg.DeviceMemoryError, "No smaller"):
                    run.generate(self.ids)
            self.assertEqual(run.generate(self.ids, max_new_tokens=1).numel(), 1)

    def test_measured_budget_cannot_retry_same_reference(self):
        with qg.load(self.model, weights="original", kv_cache="original", prefill="full") as run:
            with patch("quantgran.serving.choose_backend", side_effect=qg.BudgetError("measured")) as check:
                with self.assertRaises(qg.BudgetError):
                    run.generate(self.ids)
                check.assert_called_once()
        with qg.load(self.model, weights="original", kv_cache="original") as run:
            with patch("quantgran.serving.choose_backend", side_effect=[
                    qg.BudgetError("measured"), ("reference", {}, False)]):
                run.generate(self.ids, max_new_tokens=2)
            self.assertEqual(run.summary()["plan"]["chunk"], 512)

    def test_turing_grouped_attention_estimate(self):
        from quantgran._policy import candidates
        def plan():
            return candidates(self.model, 1024, torch.device("cuda:0"), None, "original",
                              "original", "full", 64, "balanced")[0]
        with patch("torch.cuda.get_device_capability", return_value=(7, 5)):
            older = plan()
        with patch("torch.cuda.get_device_capability", return_value=(8, 0)):
            newer = plan()
        self.assertEqual(older.workspace_bytes - newer.workspace_bytes, 8*2*1024**2)

    def test_qwen35_turing_context_budget(self):
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
        from quantgran._policy import candidates

        # Match Qwen3.5-4B text shapes without allocating weights or using CUDA.
        config = Qwen3_5TextConfig(
            vocab_size=248320, hidden_size=2560, intermediate_size=9216,
            num_hidden_layers=32, num_attention_heads=16, num_key_value_heads=4,
            head_dim=256, tie_word_embeddings=True,
            layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 8,
            linear_key_head_dim=128, linear_value_head_dim=128,
            linear_num_key_heads=16, linear_num_value_heads=32, linear_conv_kernel_dim=4,
        )
        with torch.device("meta"):
            model = Qwen3_5ForCausalLM(config).half().eval()

        def plans(prompt):
            return candidates(model, prompt + 256, torch.device("cuda:0"), 40 * 2**30,
                              "int4", "k8v4", "auto", 64, "throughput")

        with patch("torch.cuda.get_device_capability", return_value=(7, 5)):
            self.assertIsNone(plans(8192)[0].chunk)
            for prompt in (16384, 32768):
                with self.subTest(prompt=prompt), self.assertRaises(qg.BudgetError):
                    plans(prompt)

    def test_runtime_repack_and_quality_rejection(self):
        self.model.save_pretrained(self.folder)
        opts = dict(device="cpu", kv_cache="original", prefill="full")
        with qg.load(self.folder, **opts) as run:
            with patch("quantgran.serving.choose_backend", side_effect=[
                    qg.DeviceMemoryError(), ("reference", {}, False)]):
                run.generate(self.ids, max_new_tokens=1)
            self.assertEqual(run.summary()["plan"]["weights"], "int8")
        with qg.load(self.model, **opts, validation=[self.ids], max_accuracy_loss=0) as run:
            with patch("quantgran.serving.choose_backend", side_effect=qg.DeviceMemoryError()), \
                 patch("quantgran.serving.score", side_effect=[(10,14,5.),(9,14,5.),(8,14,5.)]):
                with self.assertRaises(qg.QualityError):
                    run.generate(self.ids)
            with self.assertRaises(qg.SessionError):
                run.generate(self.ids)

    def test_joint_search(self):
        with qg.load(self.model, tune_prompt=self.ids, repeats=1, recent_tokens=4,
                     objective="throughput", max_context=64) as run:
            report = run.summary()
            self.assertEqual(len(report["trials"]), 9)
            fastest = min(report["trials"], key=lambda row: row["median_ms"])
            self.assertEqual(report["plan"], fastest["plan"])
            run.generate(self.ids, max_new_tokens=8)
        with self.assertRaises(qg.InvalidInputError):
            qg.load(self.model, max_context=22, tune_prompt=self.ids)

    def test_validation(self):
        with qg.load(self.model, weights="int8", kv_cache="k8v8", recent_tokens=4,
                     validation=[self.ids], max_accuracy_loss=1) as run:
            self.assertEqual(run.summary()["validation"]["positions"], 14)
            run.generate(self.ids, max_new_tokens=4)
        with self.assertRaises(qg.InvalidInputError):
            qg.load(self.model, kv_cache="k8v4", validation=[self.ids], max_accuracy_loss=.1)
        with patch("quantgran.serving.score", side_effect=[(10, 14, 5.), (9, 14, 5.)]):
            with self.assertRaises(qg.QualityError):
                qg.load(self.model, weights="int4", kv_cache="original", prefill="full",
                        validation=[self.ids], max_accuracy_loss=0)
        with patch("quantgran.serving.score", side_effect=[(10, 14, 5.), (9, 14, 5.), (11, 14, 5.)]):
            with qg.load(self.model, objective="memory", kv_cache="original", prefill="full",
                         validation=[self.ids], max_accuracy_loss=0) as run:
                self.assertEqual(run.summary()["plan"]["weights"], "int8")

    def test_text_checkpoint_and_profiles(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast
        self.model.save_pretrained(self.folder)
        base = Tokenizer(WordLevel({"[UNK]": 0, **{f"t{i}": i for i in range(1,64)}}, unk_token="[UNK]"))
        base.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=base, unk_token="[UNK]")
        tokenizer.save_pretrained(self.folder)
        profiles = self.folder / "profiles"
        for i in range(3):
            with qg.load(self.folder, profile_dir=profiles, device="cpu") as run:
                result = run.generate("t5 t6", max_new_tokens=4, stop_on_eos=False)
                self.assertEqual(run.summary()["profile_reused"], i == 1)
                json.dumps(run.summary(), allow_nan=False)
                tokens = torch.cat(list(run.stream("t5 t6", max_new_tokens=4, stop_on_eos=False)), 1)
                self.assertEqual(result, tokenizer.decode(tokens[0].tolist(), skip_special_tokens=True))
            if i == 1:
                next(profiles.glob("*.json")).write_text("{corrupt")
        with patch("huggingface_hub.snapshot_download", return_value=str(self.folder)) as snapshot:
            with qg.load("owner/model", revision="abc", local_files_only=True, device="cpu") as run:
                self.assertIsInstance(run.generate("t6", max_new_tokens=1), str)
            self.assertTrue(snapshot.call_args.kwargs["local_files_only"])
            self.assertEqual(snapshot.call_args.kwargs["revision"], "abc")

    def test_search_profile(self):
        self.model.save_pretrained(self.folder)
        opts = dict(device="cpu", profile_dir=self.folder / "cache", max_context=64,
                    kv_cache="original", weights="int8", tune_prompt=self.ids, repeats=1)
        with qg.load(self.folder, **opts) as run:
            self.assertEqual(len(run.summary()["trials"]), 1)
        with qg.load(self.folder, **opts) as run:
            self.assertTrue(run.summary()["plan_reused"])
            self.assertEqual(run.summary()["trials"], [])
        with qg.load(self.folder, **opts, validation=[self.ids], max_accuracy_loss=1) as run:
            self.assertFalse(run.summary()["plan_reused"])
            self.assertIsNotNone(run.summary()["validation"])
        with qg.load(self.folder, **dict(opts, max_context=65)) as run:
            self.assertFalse(run.summary()["plan_reused"])

    def test_export_and_bad_inputs(self):
        self.model.save_pretrained(self.folder)
        export = self.folder / "packed"
        qg.export_mixed(self.folder, export, memory_budget="1GiB", minimize_size=True)
        with qg.load(export, device="cpu") as run:
            self.assertEqual(run.summary()["plan"]["weights"], "packed")
            run.generate(self.ids, max_new_tokens=2)
        with qg.load(self.model) as run:
            for bad in (self.ids.float(), self.ids-1, self.ids+64, self.ids.expand(2,-1), self.ids[:,:0], "x"):
                with self.assertRaises(qg.InvalidInputError):
                    run.generate(bad)
        with self.assertRaises(qg.InvalidInputError):
            qg.load(self.model.train())

    def test_sliding_window(self):
        from transformers import MistralConfig, MistralForCausalLM
        model = MistralForCausalLM(MistralConfig(hidden_size=64, intermediate_size=128,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            max_position_embeddings=512, sliding_window=128, vocab_size=64)).eval()
        with qg.load(model, objective="memory") as run:
            self.assertEqual(run.summary()["plan"]["kv_cache"], "original")
            run.generate(self.ids, max_new_tokens=2)
        with self.assertRaises(qg.InvalidInputError):
            qg.load(model, kv_cache="k8v4")

    def test_hybrid_and_moe(self):
        import transformers as hf
        common = dict(hidden_size=128, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=32,
                      vocab_size=128, max_position_embeddings=128)
        hybrid = hf.Qwen3_5TextConfig(**common, linear_num_key_heads=2, linear_num_value_heads=2,
            linear_key_head_dim=32, linear_value_head_dim=32, layer_types=["linear_attention", "full_attention"])
        moe = hf.Qwen3MoeConfig(**common, num_experts=4, moe_intermediate_size=64, num_experts_per_tok=2)
        for config in (hybrid, moe):
            with self.subTest(family=config.model_type):
                model = hf.AutoModelForCausalLM.from_config(config).eval()
                with qg.load(model, objective="memory", recent_tokens=4) as run:
                    self.assertEqual(run.summary()["plan"]["kv_cache"], "k8v4")
                    self.assertIsNone(run.summary()["plan"]["chunk"])
                    out = run.generate(self.ids, max_new_tokens=3, stop_on_eos=False)
                    self.assertEqual(out.shape, (1, 3))
