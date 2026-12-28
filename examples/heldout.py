"""Evaluate one packed model on disjoint WikiText-2 windows against the source weights."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import time

import torch

from examples.gpu import environment, save
from quantgran import __version__, compare_models, load_mixed, moe_decode


def windows(ids, count, length):
    if (ids.ndim != 1 or ids.dtype != torch.long or type(count) is not int or count < 1
            or type(length) is not int or length < 2 or ids.numel() < count * length + 1):
        raise ValueError("Insufficient test tokens for the requested disjoint prediction windows")
    last = ids.numel() - length - 1
    return [(i * last // max(1, count-1)) for i in range(count)]


def summarize(rows):
    n = sum(r["positions"] for r in rows)
    return dict(positions=n, correct=sum(r["correct"] for r in rows),
                accuracy=sum(r["correct"] for r in rows) / n,
                perplexity=math.exp(math.fsum(r["nll_sum"] for r in rows)/n),
                kl=math.fsum(r["kl_sum"] for r in rows)/n, windows=rows)


@torch.inference_mode()
def run(reference, model, ids, count, length, *, accelerated=False):
    starts = windows(ids, count, length)
    groups = {"source": [], "packed_eager": []}
    candidates = {"packed_eager": model}
    if accelerated:
        groups["packed_prefill"] = []
        def fast(input_ids, use_cache):
            with moe_decode(model, prefill=True, cache_attention=True) as stats:
                out = model(input_ids=input_ids.to(model.get_input_embeddings().weight.device), use_cache=use_cache)
                if stats.prefill_calls != stats.layers or stats.fallback_calls:
                    raise RuntimeError("Unexpected expert fallback")
                return out
        candidates["packed_prefill"] = fast
    begin = time.perf_counter()
    for i, start in enumerate(starts):
        sample = ids[start:start+length+1].unsqueeze(0)
        scores = compare_models(reference, candidates, [sample])
        for name, data in {"source": scores["baseline"], **scores["results"]}.items():
            groups[name].append(data["samples"][0])
        print(f"Window {i+1}/{count}, elapsed {time.perf_counter()-begin:.1f}s", flush=True)
    return dict(starts=starts, window_length=length, total_tokens=len(ids),
                scores={k: summarize(rows) for k, rows in groups.items()})


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "packed", "text", "output"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--windows", type=int, default=8)
    p.add_argument("--length", type=int, default=512)
    p.add_argument("--cuda", action="store_true", help="Evaluate packed CUDA prefill as well as packed eager")
    args = p.parse_args()
    if args.output.exists() or (args.source/"config.json").read_bytes() != (args.packed/"config.json").read_bytes():
        p.error("Choose a new output and an export of the same source")
    torch.set_num_threads(4)
    raw = args.text.read_bytes()
    if args.text.suffix == ".gz":
        raw = gzip.decompress(raw)
    tok = AutoTokenizer.from_pretrained(args.source, local_files_only=True, trust_remote_code=False)
    ids = tok(raw.decode("utf8"), add_special_tokens=False, return_tensors="pt", verbose=False).input_ids[0]
    windows(ids, args.windows, args.length)
    config = json.loads((args.source/"config.json").read_bytes())
    if config["model_type"] == "qwen3_moe":
        from examples.moe_quality import load_reference
        ref, _ = load_reference(args.source)
    else:
        ref = AutoModelForCausalLM.from_pretrained(args.source, local_files_only=True, trust_remote_code=False,
                                                  use_safetensors=True, dtype="auto").eval()
    if args.cuda and (not torch.cuda.is_available() or torch.cuda.mem_get_info(0)[0] < 22 << 30):
        p.error("The CUDA comparison requires 22 GiB free")
    model = load_mixed(args.packed, device="cuda:0" if args.cuda else "cpu",
                       compute_dtype=torch.float16 if args.cuda else None)
    data = run(ref, model, ids, args.windows, args.length, accelerated=args.cuda)
    plan = json.loads((args.packed/"quantgran.json").read_bytes())["plan"]
    data.update(version=__version__, environment=environment(torch), model_type=config["model_type"],
                text_sha256=hashlib.sha256(raw).hexdigest(), payload_bytes=plan["payload_bytes"],
                counts=plan["counts"], reference_dtype=str(ref.get_input_embeddings().weight.dtype),
                compute_dtype=str(model.get_input_embeddings().weight.dtype))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    save(args.output, data)
    for name, s in data["scores"].items():
        print(f"{name:16} PPL {s['perplexity']:.3f}   KL {s['kl']:.5f}   accuracy {s['accuracy']:.3%}")


if __name__ == "__main__":
    main()
