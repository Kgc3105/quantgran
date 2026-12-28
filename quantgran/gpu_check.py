"""Compile CUDA kernels or compare real NF4 projection outputs with PyTorch."""
import argparse
import json
from pathlib import Path

import torch

from ._cuda_driver import GQA_SPECS, QWEN14_SPECS, SPECS, Launch, compile_kernel
from ._version import __version__
from .cuda_nf4 import _check_close
from .packing import _decode4, _NF4


@torch.inference_mode()
def _verify_device(index):
    """Run representative single-token projections without model downloads."""
    device = torch.device("cuda", index)
    cases = (("attn_out", 1536, SPECS), ("out35", 4096, SPECS),
             ("out14", 5120, QWEN14_SPECS), ("out4096", 4096, GQA_SPECS))
    results = {}
    with torch.cuda.device(device):
        rng = torch.Generator(device=device).manual_seed(701)
        table = torch.tensor(_NF4, device=device, dtype=torch.float32)
        stream = torch.cuda.current_stream(device).cuda_stream
        for name, width, specs in cases:
            rows = specs[name][1]
            codes = torch.randint(256, (rows, width // 2), generator=rng, device=device, dtype=torch.uint8)
            scales = torch.rand(rows, width // 64, generator=rng, device=device, dtype=torch.float32)
            kernel = Launch(name, table, (codes, scales))
            x = torch.randn(1, width, generator=rng, device=device, dtype=torch.float16)
            actual = kernel(x, stream)
            # Limit reference scratch space even on a small GPU.
            expected = torch.cat([
                torch.nn.functional.linear(x, _decode4(c, s, table).half())
                for c, s in zip(codes.split(128), scales.split(128))
            ], dim=-1)
            if actual.shape != expected.shape:
                raise ValueError(f"Wrong output shape for {name}")
            results[name] = _check_close(actual, expected)
    return results


def gpu_check(*, targets=None, library=None, run=False):
    """Compile for selected targets or opt into real execution on visible GPUs."""
    if run and (targets is not None or library is not None):
        raise ValueError("--run needs a visible device and the installed NVRTC")
    rows = []
    if targets is None:
        if torch.cuda.is_available() and not torch.version.hip:
            for index in range(torch.cuda.device_count()):
                major, minor = torch.cuda.get_device_capability(index)
                rows.append(dict(index=index, device=torch.cuda.get_device_name(index),
                                 sm=major * 10 + minor))
    else:
        for sm in targets:
            if type(sm) is not int or not 10 <= sm <= 999:
                raise ValueError("Expected integer SM numbers, e.g. 75 86 90")
            rows.append(dict(sm=sm))
    for row in rows:
        try:
            image = compile_kernel(library, capability=divmod(row["sm"], 10),
                                   delta=True, qwen14=True, gqa=True, moe=True, prefill=True)
            row.update(compiled=True, cubin_bytes=len(image))
            if run:
                row["relative_l2"] = _verify_device(row["index"])
                row["passed"] = True
        except (OSError, AttributeError, ValueError, RuntimeError) as exc:
            row.setdefault("compiled", False)
            row["error"] = str(exc)
            if run:
                row["passed"] = False
    note = "Compilation only. Use --run on a visible GPU for projection accuracy."
    if run:
        note = "Synthetic NF4 output projections only, seed 701. Relative L2 limit 0.005 per kernel."
    return dict(quantgran=__version__, torch=str(torch.__version__), cuda_build=torch.version.cuda,
                mode="runtime" if run else "offline" if targets is not None else "visible",
                targets=rows, note=note if rows else "No visible NVIDIA CUDA GPU. Use eager inference.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sm", nargs="+", type=int, help="Offline SM targets, e.g. 75 86 90")
    parser.add_argument("--nvrtc", type=Path, help="Path to the NVRTC library")
    parser.add_argument("--run", action="store_true", help="Execute synthetic NF4 checks on each visible GPU")
    parser.add_argument("--output", type=Path, help="Save the report in a new JSON file")
    args = parser.parse_args()
    try:
        result = gpu_check(targets=args.sm, library=args.nvrtc, run=args.run)
        data = json.dumps(result, indent=2, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf8") as out:
                print(data, file=out)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(data)
    if (args.run and not result["targets"]) or any("error" in row for row in result["targets"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
