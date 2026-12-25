"""Probe six matrices stratified by peak retention on a local causal LM."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from examples.validate import PROBES
from quantgran import empirical_fisher, layer_sensitivity, simulate, simulate_codebook


def run(path, scan):
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.float32
    ).eval().requires_grad_(False)
    weights = dict(model.named_parameters())
    ordered = sorted((r for r in scan["rows"] if r["codebook"]["peak_retained"] is not None),
                     key=lambda r: r["codebook"]["peak_retained"])
    if len(ordered) < 6:
        raise ValueError("Need six matrices with defined peak retention")
    mid = len(ordered) // 2
    chosen = ordered[:2] + ordered[mid-1:mid+1] + ordered[-2:]
    candidates = {}
    for row in chosen:
        name = row["name"]
        x = weights[name]
        if list(x.shape) != row["shape"] or x[tuple(row["peak_index"])].item() != row["peak_value"]:
            raise ValueError(f"Checkpoint and scan disagree for {name}")
        levels = row["codebook"]["levels"]
        candidates[name] = dict(g64=simulate(x, group=64), learned=simulate_codebook(x, levels),
                                top100=simulate_codebook(x, levels, ppm=100))
    tokens = {k: tokenizer(v, return_tensors="pt").input_ids for k, v in PROBES.items()}
    calibration = [tokens["prose"], tokens["code"]]
    evaluation = [tokens["arithmetic"], tokens["dialogue"]]
    fisher = empirical_fisher(model, calibration, list(candidates))
    rows = layer_sensitivity(model, evaluation, candidates, fisher=fisher)
    return dict(checkpoint_folder=path.name, calibration=["prose", "code"],
                evaluation=["arithmetic", "dialogue"], rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "scan", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    if args.output.suffix != ".json" or args.output.resolve() == args.scan.resolve():
        p.error("Supply a separate JSON output file")
    result = run(args.checkpoint, json.loads(args.scan.read_text(encoding="utf-8")))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
