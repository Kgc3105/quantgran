"""Benchmark a local Qwen3-30B-A3B export or exercise the CPU path offline."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time

import torch

from examples.gpu import environment, save
from quantgran import __version__, benchmark_moe, export_mixed, load_mixed, plan_model

REVISION = "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
BUDGET = 18 << 30


def smoke():
    from transformers import AutoModelForCausalLM, Qwen3MoeConfig
    from examples.moe_smoke import tiny

    torch.manual_seed(708)
    with tempfile.TemporaryDirectory() as workspace:
        root = Path(workspace)
        model = AutoModelForCausalLM.from_config(tiny(Qwen3MoeConfig)).eval()
        model.save_pretrained(root / "source")
        info = plan_model(root / "source")
        budget = info["retained_bytes"] + info["projection_weights"] * 9 // 16 + 16384
        export_mixed(root / "source", root / "packed", memory_budget=budget)
        packed = load_mixed(root / "packed", compute_dtype=torch.float16)
        samples = [torch.randint(0, 128, (1, n + 5)) for n in (8, 16)]
        report = benchmark_moe(packed, samples, steps=4, repeats=2, grouped=False)
        assert [r["prompt_tokens"] for r in report["rows"]] == [8, 16]
        assert all(r["eager"]["teacher_forced"]["positions"] == 4 for r in report["rows"])
        return dict(scope="Tiny random Qwen3-MoE, CPU eager only", benchmark=report)


def run(source, packed, text, steps, repeats):
    from transformers import AutoTokenizer

    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability(0) < (7, 5):
        raise ValueError("Use a supported NVIDIA CUDA GPU")
    torch.cuda.set_device(0)
    if torch.cuda.mem_get_info(0)[0] < BUDGET + (4 << 30):
        raise ValueError("Allow at least 22 GiB free on CUDA device 0 for this run")
    info = plan_model(source)
    if (info["model_type"] != "qwen3_moe" or info["checkpoint_bytes"] != 61064245248
            or info["projection_count"] != 18624 or info["moe"]["experts_per_layer"] != 128
            or info["moe"]["routed_layers"] != 48 or info["moe"]["experts_per_token"] != 8):
        raise ValueError("Expected the Qwen3-30B-A3B checkpoint layout")

    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)
    content = text.read_text(encoding="utf8")
    ids = tokenizer(content, return_tensors="pt", add_special_tokens=False).input_ids
    samples, offset = [], 0
    for length in (64, 512):
        end = offset + length + steps + 1
        if end > ids.size(1):
            raise ValueError(f"Provide a longer text file with at least {576 + 2*(steps + 1)} tokens")
        samples.append(ids[:, offset:end].contiguous())
        offset = end

    start = time.perf_counter()
    reused = packed.exists()
    if reused:
        manifest = json.loads((packed / "quantgran.json").read_bytes())
        plan = manifest["plan"]
        # The recorded 30B run used the same mixed-v1 layout in the development build.
        if (manifest.get("format") != "quantgran-mixed-v1"
                or manifest.get("version") not in (__version__, "0.8.0.dev0", "0.8.0") or plan["budget_bytes"] != BUDGET
                or plan["checkpoint_bytes"] != info["checkpoint_bytes"]
                or (packed / "config.json").read_bytes() != (source / "config.json").read_bytes()):
            raise ValueError("Packed directory differs from this run. Choose a fresh path.")
        del manifest
    else:
        print("Packing projections under an 18 GiB payload budget", flush=True)
        def progress(stage, done, total):
            if done == 1 or done == total or done % 500 == 0:
                print(f"{stage} {done:,}/{total:,} ({done/total:.1%})   elapsed {time.perf_counter()-start:.0f}s",
                      flush=True)
        plan = export_mixed(source, packed, memory_budget=BUDGET, progress=progress)
    preparation = time.perf_counter() - start
    print("Loading packed model", plan["counts"], flush=True)
    model = load_mixed(packed, device="cuda:0", compute_dtype=torch.float16)
    print("Running eager, grouped and eager again", flush=True)
    results = benchmark_moe(model, samples, steps=steps, repeats=repeats)
    return dict(scope="Qwen3-30B-A3B packed eager and grouped full-model decode",
                snapshot_directory=source.name if source.name == REVISION else None,
                text_sha256=hashlib.sha256(content.encode()).hexdigest(),
                packed=dict(reused=reused, preparation_seconds=preparation,
                            budget_bytes=BUDGET, payload_bytes=plan["payload_bytes"], counts=plan["counts"]),
                benchmark=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--source", type=Path, help="Local floating-point Qwen3-30B-A3B snapshot")
    parser.add_argument("--packed", type=Path, help="New export or matching previous export")
    parser.add_argument("--text", type=Path, default=Path(__file__).resolve().parents[1] / "benchmarks" / "moe-input.txt")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.source and (not args.packed or not args.output or args.steps < 1 or args.repeats < 1):
        parser.error("Supply --packed, --output, positive steps and repeats")
    if args.output:
        if args.output.exists():
            parser.error("Choose a new output file")
        args.output.parent.mkdir(parents=True, exist_ok=True)
    info = environment(torch)
    if args.smoke:
        torch.set_num_threads(2)
        data = smoke()
    else:
        data = run(args.source, args.packed, args.text, args.steps, args.repeats)
    data.update(version=__version__, environment=info)
    if args.output:
        save(args.output, data)
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
