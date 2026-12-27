"""Inspect visible GPUs or test native kernel compilation without a checkpoint."""
import argparse
import json
from pathlib import Path

import torch

from ._cuda_driver import compile_kernel


def gpu_check(*, targets=None, library=None):
    """Check compilation only. Without explicit SM numbers use the visible NVIDIA GPUs."""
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
        except (OSError, AttributeError, ValueError, RuntimeError) as exc:
            row.update(compiled=False, error=str(exc))
    return dict(torch=str(torch.__version__), cuda_build=torch.version.cuda,
                mode="offline" if targets is not None else "visible", targets=rows,
                note=("Compilation only. Run automatic selection to test actual model execution."
                      if rows else "No visible NVIDIA CUDA GPU. Use eager inference."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sm", nargs="+", type=int, help="Offline SM targets, e.g. 75 86 90")
    parser.add_argument("--nvrtc", type=Path, help="Path to the NVRTC library")
    args = parser.parse_args()
    result = gpu_check(targets=args.sm, library=args.nvrtc)
    print(json.dumps(result, indent=2))
    if any(not row["compiled"] for row in result["targets"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
