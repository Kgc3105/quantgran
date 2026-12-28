"""Run in a fresh interpreter with a previous QuantGran wheel on sys.path.

Generate small, synthetic compatibility fixtures. No downloaded weights.
The expected digest is computed by the historical reader, never the new one.
"""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import torch
from safetensors.torch import load_file
import quantgran as qg


def digest(weights):
    result = hashlib.sha256()
    for name, tensor in sorted(weights.items()):
        result.update(f"{name} {tensor.dtype} {tuple(tensor.shape)}".encode())
        result.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def generate(root):
    version = qg.__version__
    torch.set_num_threads(1)
    packed = root / "packed"
    if version == "0.2.0":
        packed.mkdir()
        x = torch.arange(128, dtype=torch.float32).view(2, 64) - 57
        for fmt in ("nf4", "uniform", "awq", "gptq"):
            qg.pack_weight(x, fmt, calibration=torch.eye(64)).save(packed / f"{fmt}.safetensors")
        weights = {p.stem: qg.PackedWeight.load(p).dequantize() for p in packed.iterdir()}
    else:
        from transformers import AutoModelForCausalLM, Qwen2Config, Qwen3MoeConfig
        opts = dict(vocab_size=16, hidden_size=64, intermediate_size=64, num_hidden_layers=1,
                    num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=128)
        if version == "0.7.0":
            cfg = Qwen2Config(**opts)
        elif version == "0.9.0.dev0":
            cfg = Qwen3MoeConfig(**opts, num_experts=4, num_experts_per_tok=2,
                                 moe_intermediate_size=64, head_dim=32)
        else:
            raise ValueError("Generate with the original wheel")
        model = AutoModelForCausalLM.from_config(cfg).eval()
        with torch.no_grad():
            for i, (name, p) in enumerate(model.named_parameters()):
                # Repeated patterns keep the fixtures small.
                p.copy_(((torch.arange(p.numel()).view_as(p) + i) % (13+i%7) - 6) / 128)
                if name.endswith("q_proj.weight"):
                    from quantgran.packing import _NF4
                    p.copy_(torch.tensor(_NF4).repeat(p.numel() // 16).view_as(p))
        source = root / "source"
        model.save_pretrained(source)
        info = qg.plan_model(source)
        budget = info["retained_bytes"] + info["projection_weights"] * 9 // 16 + 2048
        plan = qg.export_mixed(source, packed, memory_budget=budget)
        print(version, plan["counts"])
        qg.restore_mixed(packed, root / "restored")
        weights = {k: t for p in (root / "restored").glob("*.safetensors")
                   for k, t in load_file(p).items()}

    target = Path(__file__).with_name(f"synthetic-{version}.zip")
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as out:
        for p in sorted(packed.iterdir()):
            out.write(p, p.name)
        out.writestr("expected.json", json.dumps({"version": version, "digest": digest(weights)}))


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        generate(Path(directory))
