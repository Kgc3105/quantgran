"""Synthetic single-token routed MLP timings. No checkpoint, router or shared MLP."""
import argparse
import hashlib
from importlib.resources import files
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from examples.gpu import environment, save
from quantgran import __version__, moe_decode
from quantgran._moe import EXPERT_KEYS, RoutedExperts
from quantgran.cuda_nf4 import _buffers, _check_close
from quantgran.mixed import _MixedLinear, _pack, _unpack


class Block(torch.nn.Module):
    def __init__(self, mid, device, count=16):
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen3_moe" if mid == 768 else "qwen3_5_moe_text",
                                      num_experts_per_tok=8, hidden_act="silu", hidden_size=2048)
        self._quantgran_mixed = True
        self.embedding = torch.nn.Embedding(1, 2048, dtype=torch.float16, device=device)
        with torch.device("meta"):
            self.experts = RoutedExperts(SimpleNamespace(gate_up_proj=torch.empty(count, 2*mid, 2048),
                                        down_proj=torch.empty(count, 2048, mid), act_fn=torch.nn.SiLU()))

    def get_input_embeddings(self):
        return self.embedding


def make_weights(mid, mixed, device):
    from bitsandbytes.nn import Linear4bit

    block = Block(mid, device)
    stock, dense = [], []
    for idx in range(block.experts.num_experts):
        expert = getattr(block.experts, str(idx))
        group, decoded = [], []
        for j, key in enumerate(EXPERT_KEYS):
            n, k = (2048, mid) if key == "down_proj" else (mid, 2048)
            method = ("nf4", "uniform", "int8", "original")[(idx+j) % 4] if mixed else "nf4"
            if method == "nf4":
                bnb = Linear4bit(k, n, bias=False, compute_dtype=torch.float16, quant_type="nf4",
                                 compress_statistics=False).eval().half().to(device)
                data, scales = _buffers(bnb, (n, k), device)
                data, scales = data.view(n, k//2), scales.view(n, k//64)
                group.append(bnb)
            else:
                weight = torch.randn(n, k, device=device, dtype=torch.float16) * (k ** -.5)
                if method != "original":
                    data, scales = _pack(weight, method)
            if method == "original":
                layer = torch.nn.Linear(k, n, bias=False, device=device, dtype=torch.float16)
                layer.weight.copy_(weight)
            else:
                layer = _MixedLinear(getattr(expert, key), method, data, scales, torch.float16)
                weight = _unpack(method, data, scales, torch.float16)
            setattr(expert, key, layer)
            decoded.append(weight)
        stock.append(group)
        dense.append(decoded)
    return block.eval(), stock, dense


def _timings(paths, cases, calls, repeats):
    samples = {key: [] for key in paths}
    names = list(paths)
    for fn in paths.values():
        for case in cases:
            fn(*case)
    torch.cuda.synchronize()
    for trial in range(repeats):
        offset = trial % len(names)
        for name in names[offset:] + names[:offset]:
            fn = paths[name]
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for i in range(calls):
                fn(*cases[i % len(cases)])
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / calls)
    return samples


def _batched_fp16(x, weights, gate_up, down):
    inputs = x.view(1, 2048, 1).expand(8, -1, -1)
    g, u = torch.bmm(gate_up, inputs).chunk(2, dim=1)
    outputs = torch.bmm(down, F.silu(g) * u).squeeze(-1)
    return (outputs.float() * weights.T.float()).sum(0, keepdim=True).half()


def _graph_trials(grouped, dense, cases, references, calls, repeats):
    # Give FP16 an optimistic baseline. All active weights are already contiguous
    # in route order, so the timer includes neither gathers nor concatenation.
    packed = [(torch.stack([torch.cat(dense[i][:2]) for i in route]),
               torch.stack([dense[i][2] for i in route])) for _, _, _, route in cases]

    def batched(index):
        x, _, weights, _ = cases[index]
        return _batched_fp16(x, weights, *packed[index])

    captures, errors = {}, {}
    stream = torch.cuda.current_stream()
    for name, fn in (("fp16_bmm", batched), ("grouped", lambda i: grouped(*cases[i]))):
        captures[name], errors[name] = [], 0.
        for index, ref in enumerate(references):
            for _ in range(3):
                fn(index)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = fn(index)
            graph.replay()
            errors[name] = max(errors[name], _check_close(output, ref))
            captures[name].append((graph, output))

    # Replay the same grouped graph with new device inputs, including different
    # expert IDs. A graph that froze the original route must fail this check.
    first = cases[0][:3]
    saved = [t.clone() for t in first]
    graph, output = captures["grouped"][0]
    for dst, src in zip(first, cases[1][:3]):
        dst.copy_(src)
    graph.replay()
    swap_error = _check_close(output, references[1])
    for dst, src in zip(first, saved):
        dst.copy_(src)
    graph.replay()
    _check_close(output, references[0])
    paths = {name: lambda i, values=values: values[i][0].replay() for name, values in captures.items()}
    samples = _timings(paths, [(i,) for i in range(len(cases))], calls, repeats)
    return samples, errors, swap_error


def measure(mid, mixed, calls, repeats, graphs=False):
    device = torch.device("cuda", 0)
    block, stock, dense = make_weights(mid, mixed, device)
    cases = []
    for offset in (0, 8, 3, 12):
        route = [(offset + j * 5) % 16 for j in range(8)]
        ids = torch.tensor([route], device=device)
        x = torch.randn(1, 2048, device=device, dtype=torch.float16)
        weights = torch.randn(1, 8, device=device).softmax(-1).half()
        cases.append((x, ids, weights, route))

    def fp16(x, ids, weights, route):
        outputs = []
        for i in route:
            g, u, d = dense[i]
            outputs.append(F.linear(F.silu(F.linear(x, g)) * F.linear(x, u), d))
        return (torch.cat(outputs) * weights.T).sum(0, keepdim=True)

    def bnb(x, ids, weights, route):
        outputs = []
        for i in route:
            g, u, d = stock[i]
            outputs.append(d(F.silu(g(x)) * u(x)))
        return (torch.cat(outputs) * weights.T).sum(0, keepdim=True)

    def grouped(x, ids, weights, route):
        return block.experts(x, ids, weights)

    references = [grouped(*case) for case in cases]
    paths = {"fp16": fp16, "grouped": grouped}
    if not mixed:
        paths["bnb_nf4"] = bnb
    with moe_decode(block) as stats:
        if graphs:
            samples, errors, swap_error = _graph_trials(grouped, dense, cases, references, calls, repeats)
            expected = 4 * len(cases)  # Python sees warmups and capture only
        else:
            errors = {key: max(_check_close(fn(*case), ref) for case, ref in zip(cases, references))
                      for key, fn in paths.items()}
            samples = _timings(paths, cases, calls, repeats)
            expected = 2 * len(cases) + calls * repeats
        if stats.grouped_calls != expected or stats.fallback_calls:
            raise RuntimeError(f"Unexpected dispatch counts: {stats}")
    if not torch.equal(grouped(*cases[0]), references[0]):
        raise RuntimeError("Reference expert restoration failed")
    medians = {name: median(trials) for name, trials in samples.items()}
    row = dict(mid=mid, top_k=8, experts=16, raw_us=samples, median_us=medians,
               relative_l2=errors, startup_l2=stats.max_relative_l2, grouped_calls=stats.grouped_calls,
               speedup={k: v/medians["grouped"] for k, v in medians.items() if k != "grouped"})
    if graphs:
        row.update(route_swap_l2=swap_error, timed_replays=calls * repeats)
    print(mid, "mixed" if mixed else "nf4", "median us", medians, "max relative L2", errors, flush=True)
    return row


def digest():
    source = b"\n".join(files("quantgran").joinpath(f).read_bytes() for f in ("qwen_nf4.cu", "moe.cu"))
    return hashlib.sha256(source).hexdigest()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calls", type=int, default=40)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--graphs", action="store_true", help="Time graph replay against preselected FP16 bmm")
    args = parser.parse_args()
    if args.output.exists() or args.calls < 4 or args.repeats < 3:
        parser.error("Choose a fresh path, at least 4 calls and at least 3 trials")
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability(0) < (7, 5):
        parser.error("Requires NVIDIA CUDA 7.5+ compute capability")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(0)
    torch.manual_seed(703)
    data = dict(version=__version__, environment=environment(torch), seed=703, cuda_sha256=digest(),
                scope="one synthetic routed MLP, 16 experts, top-8, preselected routes, batch 1",
                calls=args.calls, repeats=args.repeats, measurements={})
    print(data["scope"], data["environment"]["gpu"], flush=True)
    stream = torch.cuda.current_stream()
    if args.graphs:
        data["graphs"] = True
        data["scope"] += ", CUDA Graph replay, FP16 weights pre-stacked per route"
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for mid in (512, 768):
            for mixed in (False, True):
                key = f"{mid}-" + ("mixed" if mixed else "nf4")
                data["measurements"][key] = measure(mid, mixed, args.calls, args.repeats, args.graphs)
    save(args.output, data)


if __name__ == "__main__":
    main()
