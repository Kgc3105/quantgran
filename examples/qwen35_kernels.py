"""Check Qwen3.5 or Llama and Mistral NF4 projections without downloading a model."""
import argparse
import hashlib
from importlib.resources import files
from pathlib import Path
from statistics import median

import torch
from torch.nn.functional import silu

from examples.gpu import environment, save
from quantgran._cuda_driver import Launch
from quantgran.cuda_nf4 import _buffers, _check_close
from quantgran.packing import _NF4


def _sample(fn, x, calls):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(calls):
        fn(x)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / calls


def _pair(stock, candidate, width, repeats, calls):
    xs = [torch.randn(1, 1, width, device="cuda", dtype=torch.float16) for _ in range(4)]
    errors = []
    for x in xs:
        expected, actual = stock(x), candidate(x)
        if len(expected) != len(actual):
            raise ValueError("Wrong number of outputs")
        for a, b in zip(actual, expected):
            if a.shape != b.shape:
                raise ValueError("Mismatched projection outputs")
            errors.append(_check_close(a, b))
    trials = [[], []]
    for i in range(repeats):
        for j in (i % 2, 1 - i % 2):
            trials[j].append(_sample((stock, candidate)[j], xs[i % len(xs)], calls))
    stock_us, fused_us = map(median, trials)
    return dict(max_relative_l2=max(errors), raw_stock_us=trials[0], raw_fused_us=trials[1],
                stock_us=stock_us, fused_us=fused_us, speedup=stock_us/fused_us)


@torch.inference_mode()
def run(repeats=6, calls=100, *, gqa=False):
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability() < (7, 5):
        raise ValueError("Use an NVIDIA GPU with compute capability 7.5 or newer")
    from bitsandbytes.nn import Linear4bit

    torch.manual_seed(701)
    stream = torch.cuda.current_stream()
    handle, device = stream.cuda_stream, stream.device
    table = torch.tensor(_NF4, device=device, dtype=torch.float32)
    source = files("quantgran").joinpath("qwen_nf4.cu").read_bytes()
    if gqa:
        source += b"\n" + files("quantgran").joinpath("llama_mistral.cu").read_bytes()
    results = dict(environment=environment(torch), seed=701, repeats=repeats, calls=calls,
                   scope="random NF4 projections only", cuda_sha256=hashlib.sha256(source).hexdigest(),
                   measurements={})

    def linear(n, k):
        layer = Linear4bit(k, n, bias=False, compute_dtype=torch.float16, quant_type="nf4",
                           compress_statistics=False).eval().half().to(device)
        return layer, _buffers(layer, (n, k), device)

    def record(label, stock, candidate, width):
        row = _pair(stock, candidate, width, repeats, calls)
        results["measurements"][label] = row
        print(f"{label:12} stock {row['stock_us']:.2f} us   fused {row['fused_us']:.2f} us   "
              f"{row['speedup']:.3f}x   relative L2 {row['max_relative_l2']:.5f}", flush=True)

    if gqa:
        width, mid, suffix = 4096, 14336, "4096"
        projections = (("qkv4096", 4096, (4096, 1024, 1024)), ("out4096", 4096, (4096,)))
    else:
        width, mid, suffix = 2560, 9216, "35"
        projections = (("qkv35", 2560, (8192, 1024, 1024)),
                       ("delta35", 2560, (8192, 4096, 32, 32)), ("out35", 4096, (2560,)))
    results["layout"] = "llama-mistral-4096" if gqa else "qwen35-4b"
    g, gp = linear(mid, width)
    u, up = linear(mid, width)
    d, dp = linear(width, mid)
    gate = Launch("gate_up" + suffix, table, gp + up)
    down = Launch("down" + suffix, table, dp)
    record("gate_up", lambda x: (silu(g(x)) * u(x),), lambda x: (gate(x, handle),), width)
    record("down", lambda x: (d(x),), lambda x: (down(x, handle),), mid)
    record("mlp", lambda x: (d(silu(g(x)) * u(x)),),
           lambda x: (down(gate(x, handle), handle),), width)
    for name, k, sizes in projections:
        modules, params = zip(*(linear(n, k) for n in sizes))
        launch = Launch(name, table, sum(params, ()))
        record(name, lambda x: tuple(m(x) for m in modules),
               lambda x: launch(x, handle).split(sizes, dim=-1), k)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/qwen35-kernels.json"))
    parser.add_argument("--calls", type=int, default=100)
    parser.add_argument("--gqa", action="store_true", help="Test Llama 3 8B and Mistral 7B projection shapes")
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    if args.output.exists() or args.calls < 1 or args.repeats < 2:
        parser.error("Choose a fresh output file, positive calls and at least two repeats")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print("Synthetic projection timings only. No checkpoint required.")
    save(args.output, run(args.repeats, args.calls, gqa=args.gqa))


if __name__ == "__main__":
    main()
