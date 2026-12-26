"""Run offline MoE planning, mixed export, inference and routing checks on tiny random models."""
import argparse
import json
from pathlib import Path
import tempfile

from safetensors.torch import save_file
import torch
import transformers
from transformers import (AutoModelForCausalLM, MixtralConfig, Qwen2MoeConfig,
                          Qwen3MoeConfig, Qwen3_5MoeTextConfig)

from quantgran import (__version__, analyze_model, export_mixed, inference_session, load_mixed,
                       plan_model, profile_routing, restore_mixed)


def tiny(cls):
    options = {"num_local_experts": 4} if cls is MixtralConfig else {"num_experts": 4, "moe_intermediate_size": 64}
    if cls in (Qwen2MoeConfig, Qwen3_5MoeTextConfig):
        options["shared_expert_intermediate_size"] = 64
    if cls is Qwen3_5MoeTextConfig:
        options.update(linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=32,
                       linear_value_head_dim=32, layer_types=["linear_attention", "full_attention"])
    if cls is Qwen3MoeConfig:
        options["mlp_only_layers"] = [0]
    return cls(hidden_size=128, intermediate_size=128, num_hidden_layers=2,
               num_attention_heads=4, num_key_value_heads=2, head_dim=32,
               num_experts_per_tok=2, vocab_size=128, max_position_embeddings=128, **options)


@torch.inference_mode()
def check(cls, folder):
    src, packed, out = [folder / n for n in ("src", "packed", "restored")]
    cfg = tiny(cls)
    model = AutoModelForCausalLM.from_config(cfg).eval()
    if cls is Qwen3_5MoeTextConfig:
        # Exercise the stacked tensors used by Qwen3.5-35B-A3B.
        src.mkdir()
        cfg.save_pretrained(src)
        save_file(model.state_dict(), src / "model.safetensors")
    else:
        model.save_pretrained(src)
    info = plan_model(src)
    assert info["moe"]["experts_per_token"] == 2
    assert info["moe"]["experts_per_layer"] == 4
    scan = analyze_model(src, layers=[1], experts=[2])
    assert scan["matrices"] == 3
    budget = info["retained_bytes"] + info["projection_weights"] * 9 // 16 + 8192
    plan = export_mixed(src, packed, memory_budget=budget)
    assert plan["payload_bytes"] <= budget < info["checkpoint_bytes"]
    assert "int8" in plan["counts"] and len(plan["counts"]) > 1
    assert restore_mixed(packed, out) == info["checkpoint_bytes"]
    direct = load_mixed(packed)
    restored = AutoModelForCausalLM.from_pretrained(out, local_files_only=True).eval()
    ids = torch.tensor([[1, 5, 6, 8, 13, 21, 34, 55]])
    a = direct(ids, use_cache=False).logits
    b = restored(ids, use_cache=False).logits
    torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-5)
    with inference_session(direct, ids, new_tokens=4) as session:
        assert session.backend == "eager"
        predicted = session.generate(ids)
    with inference_session(restored, ids, new_tokens=4) as session:
        torch.testing.assert_close(predicted, session.generate(ids))
    paths = profile_routing(direct, [ids, ids.flip(1)], reference=restored)
    assert all(sum(r["counts"]) == 32 and r["top_k_overlap"] == 1. for r in paths["layers"])
    original = profile_routing(direct, [ids, ids.flip(1)], reference=model)
    if cls is Qwen3_5MoeTextConfig:
        full = folder / "full"
        full.mkdir()
        (full / "config.json").write_text(json.dumps({"model_type": "qwen3_5_moe", "text_config": cfg.to_dict()}))
        weights = {n.replace("model.", "model.language_model.", 1): v for n, v in model.state_dict().items()}
        weights["model.visual.test"] = torch.ones(1)
        weights["mtp.test"] = torch.zeros(1)
        save_file(weights, full / "model.safetensors")
        export_mixed(full, folder / "decoder", memory_budget=budget + 8)
        decoder = load_mixed(folder / "decoder")
        torch.testing.assert_close(decoder(ids, use_cache=False).logits, b, atol=2e-6, rtol=1e-5)
    result = dict(model_type=cfg.model_type, moe=info["moe"], counts=plan["counts"], budget_bytes=budget,
                  original_bytes=info["checkpoint_bytes"], payload_bytes=plan["payload_bytes"],
                  max_logit_difference_from_restored=float((a - b).abs().max()),
                  greedy_matches_from_restored=4, routing_vs_original=original, routing_vs_restored=paths)
    print(cfg.model_type, plan["counts"], "maximum logit difference from restoration",
          result["max_logit_difference_from_restored"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="Fresh file for the results")
    args = parser.parse_args()
    torch.manual_seed(9)
    torch.set_num_threads(2)
    results = []
    for cls in (Qwen3MoeConfig, Qwen2MoeConfig, MixtralConfig, Qwen3_5MoeTextConfig):
        with tempfile.TemporaryDirectory() as folder:
            results.append(check(cls, Path(folder)))
    if args.json:
        with args.json.open("x", encoding="utf8") as f:
            json.dump(dict(quantgran=__version__, torch=str(torch.__version__),
                           transformers=transformers.__version__, seed=9,
                           scope="Tiny random CPU models", results=results), f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
