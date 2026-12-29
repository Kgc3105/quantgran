"""Verify fixed and variable-size forward passes without model downloads."""
import argparse
import json
from pathlib import Path
import tempfile
from statistics import median
from time import perf_counter

import torch
import quantgran as qg


def timing(fn, x):
    samples = []
    fn(x)
    for _ in range(5):
        torch.cuda.synchronize(x.device)
        start = perf_counter()
        for _ in range(20):
            fn(x)
        torch.cuda.synchronize(x.device)
        samples.append((perf_counter() - start) * 1e6 / 20)
    return median(samples)


@torch.inference_mode()
def check(cuda):
    if cuda and (not torch.cuda.is_available() or torch.version.hip):
        raise RuntimeError("The requested check requires NVIDIA CUDA")
    torch.manual_seed(71)
    device = "cuda" if cuda else "cpu"
    dtype = torch.float16 if cuda else torch.float32
    model = torch.nn.Sequential(*[layer for _ in range(8)
        for layer in (torch.nn.Linear(256, 256), torch.nn.SiLU())]).eval().to(device, dtype)
    x, y, z = [torch.randn(n, 256, device=device, dtype=dtype) for n in (1, 8, 32)]
    result = dict(version=qg.__version__, torch=str(torch.__version__),
                  device=torch.cuda.get_device_name() if cuda else "cpu", cuda=torch.version.cuda)
    if cuda:
        with qg.enhance(model, x, backend="cuda_graph") as forced:
            a = forced(x)
            b = forced(x+1)
            torch.testing.assert_close(a, model(x))
            torch.testing.assert_close(b, model(x+1))
            result["forced"] = forced.report()
    with qg.enhance(model, x) as fixed:
        torch.testing.assert_close(fixed(x), model(x))
        if cuda:
            result["warm_us"] = dict(eager=timing(model, x), automatic=timing(fixed, x))
        result["fixed"] = fixed.report()
    if qg.__version__ == "1.1.0":
        return result
    with tempfile.TemporaryDirectory() as cache:
        options = dict(dynamic=True, max_shapes=2, cache=cache, cache_key="mlp-8x256-v1")
        for label in ("cold", "reopened"):
            with qg.enhance(model, x, **options) as run:
                for inp in (x, y, x+2, z, y+3):
                    torch.testing.assert_close(run(inp), model(inp))
                report = run.report()
                if report["evictions"] != 2 or len(report["signatures"]) != 2:
                    raise RuntimeError("Shape eviction check failed")
                if cuda:
                    for entry in report["signatures"]:
                        if not entry["cache_written"] and not entry["cache_hit"]:
                            raise RuntimeError(f"Missing tuning decision: {entry}")
                        if label == "reopened" and not entry["cache_hit"]:
                            raise RuntimeError("Missing cache hit after reopening")
                result[label] = report
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = check(args.cuda)
    text = json.dumps(data, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
    print(text)
