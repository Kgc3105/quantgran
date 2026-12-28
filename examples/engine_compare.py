"""Single-request CPU engine benchmark. Run each engine in a fresh process."""
import argparse
from contextlib import ExitStack
import hashlib
from importlib.metadata import version
from itertools import islice
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import time

ENGINES = ("quantgran", "vllm", "llama.cpp")
OPTIONAL = ("quantgran_cached",)


def fingerprint(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def engine(name, path, threads, capacity, count, stack):
    if name == "llama.cpp":
        from llama_cpp import Llama
        model = Llama(model_path=str(path), n_ctx=capacity, n_threads=threads, n_threads_batch=threads,
                      n_gpu_layers=0, verbose=False, seed=0)
        def generate(ids):
            model.reset()
            return list(map(int, islice(model.generate(ids, temp=0., repeat_penalty=1., reset=True), count)))
        return generate, version("llama-cpp-python")
    if name == "vllm":
        from vllm import LLM, SamplingParams
        llm = LLM(model=str(path), tokenizer=str(path), trust_remote_code=False, dtype="bfloat16",
                  enforce_eager=True, enable_prefix_caching=False, max_model_len=capacity,
                  max_num_seqs=1, max_num_batched_tokens=capacity, generation_config="vllm",
                  disable_log_stats=True, kv_cache_memory_bytes=64 << 20)
        params = SamplingParams(temperature=0., max_tokens=count, ignore_eos=True, detokenize=False)
        def generate(ids):
            result = llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)
            return list(result[0].outputs[0].token_ids)
        return generate, version("vllm")
    import torch
    from quantgran import __version__, load_mixed, inference_session
    torch.set_num_threads(threads)
    model = load_mixed(path, device="cpu")
    if name == "quantgran_cached":
        from quantgran.inference import _cpu_cache
        stack.enter_context(_cpu_cache(model))
    def generate(ids):
        prompt = torch.tensor([ids], dtype=torch.long)
        with inference_session(model, prompt, new_tokens=count, backend="eager") as session:
            return session.generate(prompt)[0].tolist()
    return generate, __version__


def trial(fn, ids, count, repeats):
    def once():
        start = time.perf_counter()
        output = fn(list(ids))
        duration = time.perf_counter()-start
        if len(output) != count or any(type(i) is not int or i < 0 for i in output):
            raise ValueError("Engine returned the wrong number or type of tokens")
        return output, duration*1000
    expected, _ = once()
    raw = []
    for _ in range(repeats):
        output, ms = once()
        if output != expected:
            raise ValueError("Greedy output changed between identical requests")
        raw.append(ms)
    return dict(prompt_tokens=len(ids), prompt_sha256=fingerprint(ids), output_ids=expected,
                raw_request_ms=raw, request_ms=median(raw), end_to_end_tokens_s=1000*count/median(raw))


def compare(reports):
    names = {r["engine"] for r in reports}
    if len(names) != len(reports) or not set(ENGINES) <= names <= set(ENGINES+OPTIONAL):
        raise ValueError("Expected one run from each engine")
    base = next(r for r in reports if r["engine"] == "quantgran")
    for r in reports:
        if (r["workload"] != base["workload"] or len(r["rows"]) != len(base["rows"])
                or not r["rows"] or r["workload"]["device"] != "cpu"):
            raise ValueError("Unmatched workloads")
        n = r["workload"]["new_tokens"]
        for row, reference in zip(r["rows"], base["rows"]):
            raw = row["raw_request_ms"]
            if (len(raw) != r["workload"]["repeats"] or not all(0 < t < math.inf for t in raw)
                    or row["request_ms"] != median(raw) or len(row["output_ids"]) != n
                    or not math.isclose(row["end_to_end_tokens_s"], n*1000/median(raw))
                    or any(row[k] != reference[k] for k in ("prompt_tokens", "prompt_sha256"))):
                raise ValueError("Invalid trial or mismatched prompt")
            row["matching_greedy_positions"] = sum(a == b for a,b in zip(row["output_ids"],reference["output_ids"]))
    return {"scope": "CPU, batch one, warm wall time including prefill. Restored BF16 for external engines.",
            "reports": reports}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--engine", choices=ENGINES+OPTIONAL)
    mode.add_argument("--compare", nargs="+", type=Path)
    p.add_argument("--packed", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--new-tokens", type=int, default=8)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--lengths", type=int, nargs="+", default=[64, 512])
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output path")
    if args.compare:
        data = compare([json.loads(path.read_bytes()) for path in args.compare])
    else:
        if (not args.packed or not args.packed.is_dir() or not args.lengths
                or min(args.threads, args.new_tokens, args.repeats, *args.lengths) <= 0):
            p.error("Provide a mixed export and positive workload dimensions")
        path = args.packed if args.engine.startswith("quantgran") else args.model
        if not path or not path.exists():
            p.error("Supply the restored directory or matching BF16 GGUF via --model")
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(args.packed/"tokenizer.json"))
        text = (Path(__file__).resolve().parents[1]/"benchmarks"/"moe-input.txt").read_text(encoding="utf8")
        tokens = tok.encode(text, add_special_tokens=False).ids
        if len(tokens) < max(args.lengths):
            p.error("Benchmark input is too short")
        manifest = (args.packed/"quantgran.json").read_bytes()
        cpu = platform.processor()
        if Path("/proc/cpuinfo").is_file():
            cpu = next((l.split(":",1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                        if l.startswith("model name")), cpu)
        workload = dict(device="cpu", cpu=cpu, threads=args.threads, new_tokens=args.new_tokens,
                        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                        repeats=args.repeats, warmup=1, packed_manifest_sha256=hashlib.sha256(manifest).hexdigest(),
                        payload_bytes=json.loads(manifest)["plan"]["payload_bytes"])
        with ExitStack() as stack:
            fn, ver = engine(args.engine, path.resolve(), args.threads, max(args.lengths)+args.new_tokens,
                             args.new_tokens, stack)
            data = dict(engine=args.engine, version=ver, workload=workload, rows=[])
            for size in args.lengths:
                row = trial(fn, tokens[:size], args.new_tokens, args.repeats)
                data["rows"].append(row)
                print(args.engine, size, round(row["request_ms"], 2), "ms", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(data,out,indent=2,allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
