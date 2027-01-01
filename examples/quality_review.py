"""Compare weight vs KV changes, then test a plan chosen on disjoint validation IDs."""
import argparse
import gc
import gzip
import hashlib
import json
from pathlib import Path

import torch
import transformers as hf
import quantgran as qg

if __package__:
    from .stability_gpu import quality, locate, PINS
else:
    from stability_gpu import quality, locate, PINS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Prepared stability data.gz")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--hub", type=Path, action="append", help="Hub cache with pinned Qwen2.5-1.5B")
    source.add_argument("--checkpoint", type=Path, help="A local dense checkpoint")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--output", type=Path, default=Path("quality.json"))
    parser.add_argument("--choices", action="store_true", help="Include the two letter probes")
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--only", nargs="+", choices=("source", "cache", "weights", "joint",
                        "refined", "int8", "guarded"), help="Optional subset of rows")
    args = parser.parse_args()
    checkpoint = args.checkpoint or locate(args.hub, "qwen2")
    raw = args.data.read_bytes()
    data = json.loads(gzip.decompress(raw))
    tok = hf.AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    ids = torch.tensor(tok.encode(data["wiki"], add_special_tokens=False, verbose=False))
    if ids.numel() < 4897:
        raise ValueError("Need at least 4,897 tokens for evaluation and disjoint validation")
    # Evaluation uses four 289-token windows starting at 0, 512, 1024 and 1536.
    validation = [ids[None, i:i+289] for i in (4096, 4608)]
    cases = dict(source=("original", "original"), cache=("original", "k8v4"),
                 weights=("int4", "original"), joint=("int4", "k8v4"),
                 refined=("int4_mse", "k8v4"), int8=("int8", "k8v4"),
                 guarded=("auto", "k8v4"))
    report = dict(version=qg.__version__, torch=str(torch.__version__), transformers=hf.__version__,
                  device=args.device, model=PINS["qwen2"][0] if args.hub else "local",
                  revision=PINS["qwen2"][1] if args.hub else None, finished=False,
                  data_sha256=hashlib.sha256(raw).hexdigest(), cases={})
    if args.device == "cuda":
        report["gpu"] = torch.cuda.get_device_name()
    def save():
        raw_report = json.dumps(report, allow_nan=False)
        temp = args.output.with_suffix(".tmp")
        temp.write_text(raw_report)
        temp.replace(args.output)
        if args.progress:
            print("QGQUALITY", raw_report, flush=True)

    # Keep all guard comparisons on the same compute device. File loads in the
    # public API normally compare to the source on the host instead.
    dtype = torch.float16 if args.device == "cuda" else torch.float32
    model = hf.AutoModelForCausalLM.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=dtype, attn_implementation="sdpa").eval().to(args.device)
    for name in args.only or cases:
        gc.collect()
        weights, cache = cases[name]
        guard = dict(validation=validation, max_perplexity_increase=.05) if name == "guarded" else {}
        print("Scoring", name, flush=True)
        with qg.load(model, tokenizer=tok, max_context=1024, objective="memory", weights=weights,
                     kv_cache=cache, prefill="full", recent_tokens=64, **guard) as run:
            row = quality(run, data, ids, n=32 if args.choices else 0)
            state = run.summary()
            row["plan"] = state["plan"]
            row["validation"] = state["validation"]
            if guard and row["validation"]["perplexity_increase"] > .05:
                raise RuntimeError("Quality limit bypassed")
            report["cases"][name] = row
            print(name, row["plan"]["weights"], row["perplexity"], row["correct"], flush=True)
        save()
    report["finished"] = True
    save()


if __name__ == "__main__":
    main()
