"""Offline GPU checks, projection diagnostics and real FP16 versus NF4 inference."""

import argparse
import gc
import json
import os
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "qwen": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "pythia": ("EleutherAI/pythia-1.4b", "fedc38a16eea3bd36a96b906d78d11d2ce18ed79"),
    "phi": ("microsoft/phi-2", "810d367871c1d460086d9f82db8696f2e0a0fcd0"),
}
PROJECTIONS = {
    "qwen2": ["model.layers.0.self_attn.q_proj.weight", "model.layers.5.mlp.up_proj.weight"],
    "gpt_neox": ["gpt_neox.layers.0.attention.query_key_value.weight",
                 "gpt_neox.layers.5.mlp.dense_h_to_4h.weight"],
    "phi": ["model.layers.0.self_attn.q_proj.weight", "model.layers.5.mlp.fc1.weight"],
}


def usable(folder):
    if not (folder / "config.json").is_file() or not (folder / "tokenizer.json").is_file():
        return False
    if (folder / "model.safetensors").is_file():
        return True
    index = folder / "model.safetensors.index.json"
    if not index.is_file():
        return False
    shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
    return bool(shards) and all((folder / name).is_file() for name in shards)


def find_model(key):
    repo, rev = MODELS[key]
    hubs = [ROOT / "hf_home/hub", Path.home() / ".cache/huggingface/hub"]
    if os.environ.get("QG_HUB"):
        hubs.insert(0, Path(os.environ["QG_HUB"]).expanduser())
    for hub in hubs:
        snapshots = hub / ("models--" + repo.replace("/", "--")) / "snapshots"
        for folder in [snapshots / rev, *sorted(snapshots.glob("*"))]:
            if usable(folder):
                return folder
    return None


def environment(torch):
    packages = {}
    for package in ("torch", "transformers", "accelerate", "bitsandbytes", "numpy", "safetensors"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    info = dict(python=platform.python_version(), packages=packages,
                cuda_build=torch.version.cuda, cuda_available=torch.cuda.is_available())
    if info["cuda_available"]:
        info["gpu"] = torch.cuda.get_device_name(0)
        info["capability"] = torch.cuda.get_device_capability(0)
        info["free_bytes"], info["total_bytes"] = torch.cuda.mem_get_info(0)
    return info


def save(path, data):
    text = json.dumps(data, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as f:
        f.write(text + "\n")


def load_model(path, device, nf4=False):
    import torch
    from transformers import AutoModelForCausalLM
    options = dict(local_files_only=True, trust_remote_code=False, use_safetensors=True,
                   dtype=torch.float16 if device == "cuda" else torch.float32)
    if nf4:
        from transformers import BitsAndBytesConfig
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=False)
        options["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(path, **options).eval()
    if not nf4:
        model.to(device)
    return model


def probe_names(model):
    """Choose probes using the parameter names of the loaded text decoder."""
    if model.config.model_type in ("qwen3_5_text", "qwen3_5"):
        names = [name for name, _ in model.named_parameters()
                 if name.startswith(("model.layers.", "model.language_model.layers."))]
        probes = []
        for suffix in (".linear_attn.in_proj_qkv.weight", ".self_attn.q_proj.weight"):
            match = next((name for name in names if name.endswith(suffix)), None)
            if not match:
                raise ValueError(f"No matching Qwen3.5 projection for {suffix}")
            probes.append(match)
        return probes
    if model.config.model_type not in PROJECTIONS:
        raise ValueError(f"No smoke projection list for {model.config.model_type}")
    return PROJECTIONS[model.config.model_type]


def smoke(path, samples, device, dest):
    import torch
    from quantgran import compare_projections
    from quantgran.compare_cli import render_comparison
    print("Checking four projection methods on", path.name, flush=True)
    model = load_model(path, device)
    names = probe_names(model)
    result = compare_projections(model, names, samples[:2], samples[2:])
    result.update(checkpoint_folder=path.name, device=device, dtype=str(model.dtype),
                  model_type=model.config.model_type, calibration=["prose", "code"],
                  evaluation=["arithmetic", "dialogue"])
    save(dest / "projections.json", result)
    (dest / "projections.html").write_text(render_comparison(result), encoding="utf-8")
    for name, metrics in result["results"].items():
        print(f"{name:8} KL {metrics['kl']:.6f}   bits/weight {metrics['bpw']:.4f}")
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def timed_forward(model, ids, steps, repeats):
    """Keep the original full-logit, single-sequence timing protocol."""
    from quantgran.throughput import measure_throughput
    if ids.shape[0] != 1:
        raise ValueError("Use measure_throughput directly for multiple sequences")
    return measure_throughput(model, ids, steps=steps, repeats=repeats, last_only=False)


def benchmark(path, samples, dest, args):
    import torch
    from bitsandbytes.nn import Linear4bit
    from quantgran.evaluation import _forward, _scores
    ref, summary = [], {}
    for label in ("fp16", "nf4"):
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Loading {label} for the full-model benchmark", flush=True)
        model = load_model(path, "cuda", nf4=(label == "nf4"))
        packed = sum(isinstance(module, Linear4bit) for module in model.modules())
        if (label == "nf4") != bool(packed):
            raise RuntimeError(f"Unexpected number of Linear4bit modules for {label}: {packed}")
        if any(p.device.type != "cuda" for p in model.parameters()):
            raise RuntimeError("Model was offloaded. GPU-only results would be misleading.")
        ids = samples[0].to("cuda")
        torch.cuda.synchronize()
        resident = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        row = timed_forward(model, ids, args.steps, args.repeats)
        row.update(allocated_before_forward_bytes=resident,
                   peak_forward_allocated_bytes=torch.cuda.max_memory_allocated(),
                   peak_forward_reserved_bytes=torch.cuda.max_memory_reserved(),
                   linear4bit_modules=packed)
        scores = []
        with torch.inference_mode():
            for i, tokens in enumerate(samples[2:]):
                logits = _forward(model, tokens[:, :-1], label).cpu()
                if label == "fp16":
                    ref.append(logits)
                scores.append(_scores(logits, tokens[0, 1:], ref[i]))
        positions = sum(s["positions"] for s in scores)
        row.update(positions=positions, forward_kl=sum(s["kl_sum"] for s in scores) / positions,
                   next_token_accuracy=sum(s["correct"] for s in scores) / positions,
                   mean_nll=sum(s["nll_sum"] for s in scores) / positions)
        summary[label] = row
        save(dest / f"{label}.json", row)
        print(f"{label}   {row['prefill_ms']:.2f} ms prefill   {row['decode_tokens_s']:.2f} tokens/s"
              f"   {row['peak_forward_allocated_bytes'] / 2**30:.3f} GiB peak   KL {row['forward_kl']:.5f}")
        del model, ids
    save(dest / "benchmark.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="check", choices=["check", "smoke", "benchmark", "run"])
    parser.add_argument("--model", default="qwen", help="qwen, pythia, phi, or a local snapshot directory")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.steps, args.repeats) < 1:
        parser.error("Use positive --steps and --repeats")
    if args.device == "cpu" and args.mode in ("benchmark", "run"):
        parser.error("Full-model FP16/NF4 benchmarking requires CUDA. Use smoke --device cpu.")
    import torch
    env = environment(torch)
    print(json.dumps(env, indent=2))
    if args.mode == "check":
        for key in MODELS:
            print(key, find_model(key) or "not found")
        print("Use --model /path/to/snapshot or set QG_HUB for a different offline cache.")
        return
    if args.device == "cuda" and not env["cuda_available"]:
        parser.error("No CUDA device. Check the Python environment or use smoke --device cpu.")
    path = find_model(args.model) if args.model in MODELS else Path(args.model).expanduser()
    if not path or not usable(path):
        parser.error("Missing local model. Run check and choose --model qwen, pythia, phi or a snapshot directory.")
    from transformers import AutoTokenizer
    from examples.validate import PROBES
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    samples = [tokenizer(s, return_tensors="pt").input_ids for s in PROBES.values()]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    dest = ROOT / "results" / stamp
    dest.mkdir(parents=True, exist_ok=False)
    print("Results directory", dest, flush=True)
    save(dest / "manifest.json", dict(mode=args.mode, snapshot=path.name,
                                     model=args.model if args.model in MODELS else "local",
                                     device=args.device, environment=env, probe_names=list(PROBES)))
    if args.mode in ("smoke", "run"):
        smoke(path, samples, args.device, dest)
    if args.mode in ("benchmark", "run"):
        benchmark(path, samples, dest, args)
    print("DONE", dest)


if __name__ == "__main__":
    main()
