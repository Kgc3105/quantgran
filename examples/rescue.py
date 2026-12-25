"""Matched sparse restoration trials using a local model and WikiText-2 parquet."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import re

import numpy as np
import pyarrow.parquet as pq
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from quantgran import matrices, simulate, simulate_codebook


def passages(parquet, tokenizer, count, length):
    """First qualifying paragraph from each of the first qualifying articles."""
    selected = {}
    article = None
    for idx, line in enumerate(pq.read_table(parquet, columns=["text"])["text"].to_pylist()):
        line = line.strip()
        if re.fullmatch(r"= [^=].*? =", line):
            article = idx
        elif article is not None and line and not line.startswith("="):
            tokens = tokenizer.encode(line, add_special_tokens=False)
            if len(tokens) >= length + 1:
                selected[idx] = torch.tensor([tokens[:length + 1]])
                article = None
                if len(selected) == count:
                    return selected
    raise ValueError(f"Found only {len(selected)} qualifying articles")


def intervals(values):
    """Percentile interval for the paired document mean, for exploration only."""
    vals = np.asarray(values)
    means = np.random.default_rng(42).choice(vals, (5000, len(vals))).mean(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


@torch.inference_mode()
def run(path, scan, parquet, count=12, length=96):
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    ids = passages(parquet, tokenizer, count, length)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.float32
    ).eval()
    params = dict(model.named_parameters())
    rows = {r["name"]: r for r in scan["rows"]}
    if "codebook" not in scan or not rows:
        raise ValueError("Scan this checkpoint with --codebook first")

    def logp(tokens):
        logits = model(input_ids=tokens[:, :-1], use_cache=False).logits[0]
        return logits.log_softmax(dim=-1)

    def nll(log_probs, tokens):
        return -log_probs.gather(1, tokens[0, 1:, None]).mean().item()

    ref = {idx: logp(t) for idx, t in ids.items()}
    baseline = math.exp(np.mean([nll(ref[i], t) for i, t in ids.items()]))
    results = {}
    for label, ppm in [("g64", 0), ("channel", 0), ("learned", 0), ("top10", 10),
                       ("top100", 100), ("random100", 100)]:
        seen = set()
        sse = energy = 0.0
        for name, x in matrices(path):
            if name not in rows or name not in params:
                raise ValueError(f"Missing matrix {name}")
            r = rows[name]
            if list(x.shape) != r["shape"] or x[tuple(r["peak_index"])].item() != r["peak_value"]:
                raise ValueError(f"Checkpoint and scan disagree for {name}")
            if label in ("g64", "channel"):
                y = simulate(x, group=64 if label == "g64" else x.shape[1])
            else:
                seed = f"42:{name}" if label.startswith("random") else None
                y = simulate_codebook(x, r["codebook"]["levels"], ppm=ppm, random_seed=seed)
            params[name].copy_(y)
            energy += x.float().square().sum(dtype=torch.float64).item()
            sse += (x.float() - y).square_().sum(dtype=torch.float64).item()
            seen.add(name)
        if seen != set(rows):
            raise ValueError("Use a scan covering all default projections")
        kls, losses = [], []
        for idx, tokens in ids.items():
            p, q = ref[idx], logp(tokens)
            kls.append((p.exp() * (p - q)).sum(dim=-1).mean().item())
            losses.append(nll(q, tokens))
        bpw = scan["codebook"]["storage"][str(ppm)]["bpw"]
        if label == "g64":
            bpw = 4.25
        if label == "channel":
            bpw = 4 + 16 * sum(r["shape"][0] for r in rows.values()) / scan["weights"]
        results[label] = dict(kl=float(np.mean(kls)), kl_by_article=kls,
                              perplexity=math.exp(np.mean(losses)), bpw=bpw,
                              relative_mse=sse / energy)
        print(label, results[label]["kl"], results[label]["perplexity"], flush=True)
    for label in ("top10", "top100", "random100"):
        diffs = np.subtract(results["learned"]["kl_by_article"], results[label]["kl_by_article"])
        results[label]["improved_articles"] = int((diffs > 0).sum())
        results[label]["kl_reduction_ci95"] = intervals(diffs)
    return dict(checkpoint_folder=path.name, torch=torch.__version__,
                transformers=transformers.__version__, python=platform.python_version(),
                dataset_sha256=hashlib.sha256(parquet.read_bytes()).hexdigest(),
                parquet_rows=list(ids), positions_per_article=length,
                baseline_perplexity=baseline, results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "scan", "parquet", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--articles", type=int, default=12)
    p.add_argument("--length", type=int, default=96)
    args = p.parse_args()
    if args.output.suffix != ".json" or args.output.resolve() == args.scan.resolve():
        p.error("Supply a separate JSON output file")
    if min(args.articles, args.length) < 1:
        p.error("Expected positive article count and length")
    result = run(args.checkpoint, json.loads(args.scan.read_text(encoding="utf-8")),
                 args.parquet, args.articles, args.length)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
