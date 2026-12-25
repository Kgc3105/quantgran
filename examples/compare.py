"""Run the small offline four-method integration check on Qwen2.5-0.5B-Instruct."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from examples.validate import PROBES
from quantgran import compare_projections
from quantgran.compare_cli import render_comparison


def run(path, backend):
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.float32
    ).eval()
    inputs = {k: tokenizer(v, return_tensors="pt").input_ids for k, v in PROBES.items()}
    names = ["model.layers.0.self_attn.q_proj.weight", "model.layers.5.mlp.up_proj.weight"]
    result = compare_projections(model, names, [inputs["prose"], inputs["code"]],
                                 [inputs["arithmetic"], inputs["dialogue"]], nf4_backend=backend)
    result.update(checkpoint_folder=path.name, torch=torch.__version__, dtype="float32",
                  transformers=version("transformers"), device="cpu",
                  bitsandbytes=version("bitsandbytes") if backend == "bitsandbytes" else None,
                  calibration=["prose", "code"], evaluation=["arithmetic", "dialogue"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--nf4-backend", choices=["torch", "bitsandbytes"], default="torch")
    args = parser.parse_args()
    html = args.output.with_suffix(".html")
    if args.output.suffix != ".json" or args.output.exists() or html.exists():
        parser.error("Choose a new .json file with an unused .html sibling")
    data = run(args.checkpoint, args.nf4_backend)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    html.write_text(render_comparison(data), encoding="utf-8")
    for name, metrics in data["results"].items():
        print(name, metrics["kl"], metrics["bpw"])
