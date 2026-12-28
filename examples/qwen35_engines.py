"""Reproduce the Qwen3.5-4B single-request GPU comparison, one engine per process."""
import argparse
import hashlib
from importlib.metadata import version
from itertools import islice
import json
import os
from pathlib import Path
import subprocess
import time

from .engine_compare import fingerprint, trial
from .gpu import load_model, save

LENGTHS = (64, 512)
COUNT, REPEATS = 32, 5
REFERENCE = Path(__file__).resolve().parents[1] / "benchmarks/qwen35-engines.json"


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def measure_torch(name, model, prompts, device="cuda"):
    import torch
    from quantgran import inference_session
    rows = []
    for ids in prompts:
        prompt = torch.tensor([ids], device=device)
        backend = "auto" if name == "quantgran" else "eager"
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        with inference_session(model, prompt, new_tokens=COUNT, backend=backend, repeats=3) as session:
            if device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            setup_ms = (time.perf_counter() - start) * 1000

            def generate(tokens):
                # Include input transfer and output synchronization in every request.
                return session.generate(torch.tensor([tokens], device=device))[0].tolist()

            row = trial(generate, ids, COUNT, REPEATS)
            row.update(backend=session.backend, setup_ms=setup_ms, tuning=session.measurements)
            if device == "cuda":
                row["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
            rows.append(row)
    return rows


def measure_llama(path, prompts):
    capacity = max(LENGTHS) + COUNT
    import llama_cpp
    if not llama_cpp.llama_supports_gpu_offload():
        raise RuntimeError("llama.cpp has no GPU offload support")
    model = llama_cpp.Llama(model_path=str(path), n_ctx=capacity, n_batch=capacity,
                            n_gpu_layers=-1, seed=0, verbose=True)

    def generate(ids):
        model.reset()
        return list(map(int, islice(model.generate(ids, temp=0., repeat_penalty=1., reset=True), COUNT)))

    metadata = dict(version=version("llama-cpp-python"), weights="separate GGUF, verify converter",
                    gguf_sha256=file_digest(path), requested_gpu_layers=-1)
    rows = [trial(generate, ids, COUNT, REPEATS) for ids in prompts]
    # An offload-capable build alone does not prove that the model used CUDA.
    lines = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                     "--format=csv,noheader,nounits"], text=True)
    allocated = [int(m) for pid, m in (line.split(",") for line in lines.splitlines())
                 if pid.strip() == str(os.getpid()) and m.strip().isdigit()]
    if max(allocated, default=0) < 4096:
        raise RuntimeError("Could not verify substantial llama.cpp GPU residency")
    metadata["process_gpu_mib"] = max(allocated)
    return dict(rows=rows, **metadata)


def benchmark(name, path, prompts):
    if name == "llama.cpp":
        return measure_llama(path, prompts)
    if name not in ("quantgran", "nf4", "fp16"):
        raise ValueError("Unknown engine")
    import torch
    import quantgran
    if not torch.cuda.is_available() or torch.version.hip:
        raise RuntimeError("This benchmark requires NVIDIA CUDA")
    model = load_model(path, "cuda", nf4=name != "fp16")
    return dict(version=quantgran.__version__, weights="FP16" if name == "fp16" else "bitsandbytes NF4",
                rows=measure_torch(name, model, prompts))


def frozen_prompts(reference):
    prompts = reference["prompts"]
    rows = reference["results"]["quantgran"]["rows"]
    if ([len(ids) for ids in prompts] != list(LENGTHS) or len(rows) != len(prompts)
            or reference["new_tokens"] != COUNT or reference["repeats"] != REPEATS
            or any(fingerprint(ids) != row["prompt_sha256"] for ids, row in zip(prompts, rows))):
        raise ValueError("Unexpected Qwen3.5 benchmark workload")
    return prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("fp16", "nf4", "quantgran", "llama.cpp"), required=True)
    parser.add_argument("--model", type=Path, required=True, help="Local source snapshot or its F16 GGUF")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    reference = json.loads(REFERENCE.read_bytes())
    prompts = frozen_prompts(reference)
    if args.engine == "llama.cpp":
        if not args.model.is_file():
            parser.error("Expected the F16 GGUF file")
    elif not (args.model / "config.json").is_file():
        parser.error("Expected a local Qwen3.5-4B snapshot")
    data = benchmark(args.engine, args.model, prompts)
    if args.engine == "llama.cpp" and data["gguf_sha256"] != reference["results"]["llama.cpp"]["gguf_sha256"]:
        print("GGUF differs from the recorded file. Check its source revision and precision.")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    save(args.output, dict(engine=args.engine, prompts=prompts, new_tokens=COUNT, repeats=REPEATS,
                           warmups=1, **data))
    for row in data["rows"]:
        print(f"{row['prompt_tokens']} prompt tokens, {row['request_ms']:.2f} ms,"
              f" {row['end_to_end_tokens_s']:.2f} tokens/s")


if __name__ == "__main__":
    main()
