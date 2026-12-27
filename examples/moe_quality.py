"""Compare a local BF16 Qwen3-MoE checkpoint with its mixed export on identical text."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time

import torch

from examples.gpu import environment, save
from quantgran import __version__, compare_models, load_mixed, moe_decode
from quantgran._moe import install_experts
from quantgran.mixed import _weights
from quantgran.qwen35 import _prepare


def load_reference(folder):
    """Keep tensor storage backed by the original safetensors files on CPU."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    if cfg.model_type != "qwen3_moe" or getattr(cfg, "quantization_config", None):
        raise ValueError("Expected a local unquantized Qwen3-MoE snapshot")
    _, tensors, _, report = _prepare(folder, None, None)
    if any(t.dtype != torch.bfloat16 for t in tensors.values()):
        raise ValueError("Expected BF16 source tensors")
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16, trust_remote_code=False,
                                                 attn_implementation="eager")
    install_experts(model)
    state = dict(_weights(folder, tensors, tensors))
    if cfg.tie_word_embeddings and "lm_head.weight" not in state:
        state["lm_head.weight"] = state["model.embed_tokens.weight"]
    model.load_state_dict(state, strict=True, assign=True)
    model.requires_grad_(False)
    return model.eval(), report


@torch.inference_mode()
def evaluate(source, packed, sample, *, device="cuda:0", grouped=True):
    if (source / "config.json").read_bytes() != (packed / "config.json").read_bytes():
        raise ValueError("The export configuration differs from the reference")
    plan = json.loads((packed / "quantgran.json").read_bytes())["plan"]
    ref, info = load_reference(source)
    if plan["checkpoint_bytes"] != info["checkpoint_bytes"]:
        raise ValueError("The export and source sizes disagree")
    model = load_mixed(packed, device=device, compute_dtype=torch.float16)
    candidates = {"packed_eager": model}
    if grouped:
        def fast(input_ids, use_cache):
            with moe_decode(model, prefill=True, cache_attention=True) as stats:
                out = model(input_ids=input_ids.to(device), use_cache=use_cache)
                if stats.prefill_calls != stats.layers or stats.fallback_calls:
                    raise RuntimeError("Grouped prefill did not run in every routed layer")
                return out
        candidates["packed_prefill"] = fast
    print("Scoring BF16 on CPU and packed FP16-compute candidates on", device, flush=True)
    start = time.perf_counter()
    result = compare_models(ref, candidates, [sample])
    return dict(scope="One unpadded text window, teacher-forced next-token predictions",
                source_dtype="bfloat16", reference_device="cpu", packed_compute="float16",
                source_bytes=info["checkpoint_bytes"], payload_bytes=plan["payload_bytes"],
                counts=plan["counts"], scoring_seconds=time.perf_counter()-start, **result)


def smoke():
    from transformers import AutoModelForCausalLM, Qwen3MoeConfig
    from examples.moe_smoke import tiny
    from quantgran import export_mixed, plan_model
    from quantgran.decode_graph import _DecodeState
    from quantgran.inference import _Eager, _quality, _trace

    torch.manual_seed(903)
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as folder, torch.inference_mode():
        source, packed = Path(folder) / "source", Path(folder) / "packed"
        model = AutoModelForCausalLM.from_config(tiny(Qwen3MoeConfig)).bfloat16().eval()
        model.save_pretrained(source)
        plan = plan_model(source)
        budget = plan["retained_bytes"] + plan["projection_weights"] * 9 // 16 + 16384
        export_mixed(source, packed, memory_budget=budget)
        ids = torch.randint(0, 128, (1, 25))
        result = evaluate(source, packed, ids, device="cpu", grouped=False)
        assert result["results"]["packed_eager"]["positions"] == 24
        decoder = load_mixed(packed, compute_dtype=torch.float16)
        prompt = ids[:, :8]
        for mode in ("eager", "sdpa"):
            decoder.config._attn_implementation = mode
            state = _DecodeState(decoder, prompt, 6)
            for tokens in (prompt, prompt.flip(1)):
                _quality(state, tokens, 7, _trace(_Eager(decoder), tokens, 7))
        print("Passed CPU BF16 comparison and static cache checks on random Qwen3-MoE")


def main():
    from transformers import AutoTokenizer
    from examples.moe_speed import kernel_hash

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="Run on a tiny random CPU model")
    mode.add_argument("--source", type=Path)
    parser.add_argument("--packed", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--text", type=Path, default=Path(__file__).resolve().parents[1] / "benchmarks" / "moe-input.txt")
    parser.add_argument("--positions", type=int, default=512)
    args = parser.parse_args()
    if args.smoke:
        return smoke()
    if not args.packed or not args.output:
        parser.error("Supply --packed and --output")
    if args.output.exists() or not 2 <= args.positions <= 2048:
        parser.error("Choose a fresh output and 2 to 2048 positions")
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.mem_get_info(0)[0] < 22 << 30:
        parser.error("Use an NVIDIA GPU with at least 22 GiB free")
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    text = args.text.read_text(encoding="utf8")
    tok = AutoTokenizer.from_pretrained(args.source, trust_remote_code=False, local_files_only=True)
    sample = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[:, :args.positions + 1]
    if sample.size(1) != args.positions + 1:
        parser.error("Provide a longer text sample")
    env = environment(torch)
    result = evaluate(args.source, args.packed, sample)
    result.update(version=__version__, environment=env, text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                  kernel_sha256=kernel_hash())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, result)
    for name, row in [("bf16", result["baseline"]), *result["results"].items()]:
        print(f"{name:16} PPL {row['perplexity']:.3f}    KL {row['kl']:.5f}    "
              f"next-token accuracy {row['next_token_accuracy']:.3%}", flush=True)


if __name__ == "__main__":
    main()
