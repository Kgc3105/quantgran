"""Measure FP16 and bitsandbytes NF4 for several static batches and prompt lengths."""

import argparse
import gc
import gzip
import hashlib
import json
from pathlib import Path

from quantgran import measure_throughput, window_perplexity
from examples.gpu import MODELS, environment, find_model, load_model, save

TEST_SHA256 = "3ee89cd6a2ab912afd5d01e98867b46a67d9ec7a9eca0910e5e4c3cdd4cc1925"
BATCHES = (1, 4, 8)
LENGTHS = (64, 512, 1536)


def prepare(parquet, output):
    """Convert the pinned WikiText-2 raw test split locally. The GPU needs no pyarrow."""
    import pyarrow.parquet as pq

    if hashlib.sha256(parquet.read_bytes()).hexdigest() != TEST_SHA256:
        raise ValueError("Expected the pinned WikiText-2 raw test parquet")
    text = "\n\n".join(pq.read_table(parquet, columns=["text"])["text"].to_pylist())
    with output.open("xb") as f:
        f.write(gzip.compress(text.encode("utf-8"), mtime=0))


def prompts(tokens, batch, length):
    """Keep each request's start fixed across the entire grid."""
    import torch

    if len(tokens) < max(BATCHES) * max(LENGTHS):
        raise ValueError("Token stream too short")
    return torch.stack([tokens[i * max(LENGTHS):i * max(LENGTHS) + length]
                        for i in range(batch)])


def profile(model, tokens, steps, repeats):
    import torch
    from bitsandbytes.nn import Linear4bit

    if any(p.device.type != "cuda" for p in model.parameters()):
        raise ValueError("Offload would invalidate the GPU timings")
    if max(LENGTHS) + steps > model.config.max_position_embeddings:
        raise ValueError("Requested length exceeds the model context")
    rows = []
    for length in LENGTHS:
        for batch in BATCHES:
            ids = prompts(tokens, batch, length)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                row = measure_throughput(model, ids, steps=steps, repeats=repeats)
                row.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                           peak_reserved_bytes=torch.cuda.max_memory_reserved())
                print(f"B={batch} L={length}  {row['decode_tokens_s']:.2f} total tokens/s  "
                      f"{row['per_sequence_tokens_s']:.2f} per request  "
                      f"{row['peak_allocated_bytes']/2**30:.3f} GiB", flush=True)
            except torch.cuda.OutOfMemoryError:
                row = dict(batch_size=batch, prompt_tokens=length, error="CUDA OOM")
                print(f"B={batch} L={length}  CUDA OOM", flush=True)
            rows.append(row)
            del ids
    torch.cuda.empty_cache()
    quality = window_perplexity(model, tokens)
    print(f"WikiText-2 sample · {quality['positions']} targets · perplexity {quality['perplexity']:.4f}",
          flush=True)
    return dict(timings=rows, quality=quality,
                linear4bit_modules=sum(isinstance(m, Linear4bit) for m in model.modules()))


def run(key, text, dest, steps, repeats):
    import torch
    from transformers import AutoTokenizer

    path = find_model(key)
    if not path or path.name != MODELS[key][1]:
        raise ValueError(f"Missing pinned snapshot for {key}")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    ids = tokenizer.encode(text, add_special_tokens=False, verbose=False)
    tokens = torch.tensor(ids, dtype=torch.long, device="cuda")
    data = dict(model=key, snapshot=path.name, environment=environment(torch),
                dataset="WikiText-2 raw test", parquet_sha256=TEST_SHA256,
                text_sha256=hashlib.sha256(text.encode()).hexdigest(), token_count=len(ids),
                token_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                decode_steps=steps, repeats=repeats, formats={})
    for label in ("fp16", "nf4"):
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Loading {key} {label}", flush=True)
        model = load_model(path, "cuda", nf4=label == "nf4")
        result = profile(model, tokens, steps, repeats)
        if bool(result["linear4bit_modules"]) != (label == "nf4"):
            raise ValueError(f"Unexpected 4-bit module count for {label}")
        data["formats"][label] = result
        del model
    save(dest / f"{key}.json", data)
    print("DONE", key, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path, help="Prepared gzip text file")
    parser.add_argument("--prepare", type=Path, metavar="PARQUET", help="Convert locally and exit")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    if args.prepare:
        prepare(args.prepare, args.corpus)
        return
    if min(args.steps, args.repeats) < 1:
        parser.error("Positive steps and repeats required")
    import torch
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    text = gzip.decompress(args.corpus.read_bytes()).decode("utf-8")
    args.output.mkdir(exist_ok=True, parents=True)
    failed = []
    for key in dict.fromkeys(args.models):
        if (args.output / f"{key}.json").exists():
            raise FileExistsError(f"Choose a new output folder for {key}")
        try:
            run(key, text, args.output, args.steps, args.repeats)
        except Exception as exc:
            print(f"Failed {key} ({type(exc).__name__}) {exc}", flush=True)
            failed.append(key)
    if failed:
        raise SystemExit("Failed models " + ", ".join(failed))


if __name__ == "__main__":
    main()
