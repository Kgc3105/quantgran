"""Offline end-to-end export checks on small random Transformers decoders."""
import argparse
import json
from pathlib import Path
import tempfile

import torch
import transformers
from safetensors.torch import save_file
from transformers import (AutoModelForCausalLM, LlamaConfig, MistralConfig, Qwen2Config,
                          Qwen3Config, Qwen3_5TextConfig)

from quantgran import (__version__, compare_models, export_mixed, inference_session,
                       load_mixed, plan_mixed, restore_mixed)


def tiny(config):
    opts = {}
    if config is Qwen3_5TextConfig:
        opts.update(linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=32,
                    linear_value_head_dim=32, layer_types=["linear_attention", "full_attention"])
    return config(hidden_size=128, intermediate_size=256, vocab_size=256, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=32, max_position_embeddings=256,
                  tie_word_embeddings=config in (LlamaConfig, Qwen2Config), **opts)


@torch.inference_mode()
def check(config, folder, dtype=torch.float32):
    source, packed, restored = [folder / name for name in ("source", "packed", "restored")]
    model = AutoModelForCausalLM.from_config(config).eval().to(dtype)
    model.save_pretrained(source)
    cheap = plan_mixed(source, max_relative_mse=1.)
    budget = cheap["payload_bytes"] + 32768
    plan = export_mixed(source, packed, memory_budget=budget)
    assert plan["payload_bytes"] <= budget
    assert "int8" in plan["counts"] and any(k in plan["counts"] for k in ("nf4", "uniform"))
    assert restore_mixed(packed, restored) == plan["checkpoint_bytes"]
    reference = AutoModelForCausalLM.from_pretrained(restored, local_files_only=True, dtype=dtype).eval()
    direct = load_mixed(packed)
    assert not any(p.is_meta for p in direct.parameters())
    ids = torch.tensor([[1, 4, 7, 3, 5]])
    actual = direct(ids, use_cache=False).logits
    expected = reference(ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    with inference_session(direct, ids, new_tokens=4) as session:
        tokens = session.generate(ids)
    baseline = reference.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=4,
                                  eos_token_id=None, pad_token_id=0, do_sample=False)
    torch.testing.assert_close(tokens, baseline[:, ids.size(1):])
    if config.model_type == "qwen3_5_text":
        # Mimic the multimodal checkpoint's key prefix without building a vision encoder.
        full = folder / "full"
        full.mkdir()
        (full / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "text_config": config.to_dict()}))
        weights = {n.replace("model.", "model.language_model.", 1): w for n, w in model.state_dict().items()}
        weights["model.visual.test"] = torch.ones(1)
        weights["mtp.test"] = torch.zeros(1)
        save_file(weights, full / "model.safetensors")
        export_mixed(full, folder / "decoder", memory_budget=budget + 8)
        decoder = load_mixed(folder / "decoder")
        torch.testing.assert_close(decoder(ids).logits, expected, atol=1e-6, rtol=1e-5)
    difference = (actual - expected).abs().max().item()
    drift = compare_models(model, {"packed": direct}, [ids, ids.flip(1)])["results"]["packed"]
    print(config.model_type, plan["counts"], plan["checkpoint_bytes"], "->", plan["payload_bytes"],
          "bytes, max logit difference", difference, flush=True)
    return dict(model_type=config.model_type, dtype=str(dtype), counts=plan["counts"],
                original_bytes=plan["checkpoint_bytes"], budget_bytes=budget,
                packed_bytes=plan["payload_bytes"], max_logit_difference=difference,
                kl_from_original=drift["kl"], kl_positions=drift["positions"],
                greedy_matches=int((tokens == baseline[:, ids.size(1):]).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="Save results to a fresh file")
    args = parser.parse_args()
    torch.manual_seed(5)
    torch.set_num_threads(2)
    results = []
    for config in (LlamaConfig, MistralConfig, Qwen2Config, Qwen3Config, Qwen3_5TextConfig):
        with tempfile.TemporaryDirectory() as temp:
            results.append(check(tiny(config), Path(temp)))
    for dtype in (torch.float16, torch.bfloat16):
        with tempfile.TemporaryDirectory() as temp:
            results.append(check(tiny(LlamaConfig), Path(temp), dtype))
    if args.json:
        with args.json.open("x", encoding="utf8") as f:
            json.dump(dict(quantgran=__version__, torch=str(torch.__version__), transformers=transformers.__version__,
                           seed=5, scope="Random tiny CPU models, packed versus restored, four greedy tokens",
                           results=results), f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
