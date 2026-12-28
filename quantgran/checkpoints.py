"""CPU readers for explicit external four-bit linear projection layouts."""

from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

from .errors import InvalidInputError
from .types import Checkpoint


LAYOUTS = ("gptq-v1", "gptq-v2", "awq-gemm")


def _columns(words, awq=False):
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28]) if awq else torch.arange(0, 32, 4)
    return ((words.unsqueeze(-1) >> shifts.int()) & 15).reshape(words.shape[0], -1)


def _decode(layout, qweight, qzeros, scales, g_idx=None):
    if (qweight.dtype != torch.int32 or qzeros.dtype != torch.int32
            or qweight.ndim != 2 or qzeros.ndim != 2):
        raise InvalidInputError("Expected two packed int32 matrices")
    if (scales.ndim != 2 or not scales.is_floating_point() or not scales.numel()
            or not scales.isfinite().all() or (scales < 0).any()):
        raise InvalidInputError("Invalid group scales")
    groups, outputs = scales.shape
    awq = layout == "awq-gemm"
    inputs = qweight.shape[0] * (1 if awq else 8)
    if (not inputs or inputs % groups or outputs % 8 or qzeros.shape != (groups, outputs // 8)
            or qweight.shape[1] != (outputs // 8 if awq else outputs)):
        raise InvalidInputError("Weight, scale and zero-point shapes disagree with the requested layout")
    zeros = _columns(qzeros, awq)
    if layout == "gptq-v1":
        if (zeros == 15).any():
            raise InvalidInputError("Ambiguous legacy GPTQ zero-point overflow. Verify the exporter.")
        zeros += 1
    if g_idx is None:
        group_ids = torch.arange(inputs) // (inputs // groups)
    elif (awq or g_idx.shape != (inputs,) or g_idx.dtype not in (torch.int32, torch.int64)
          or g_idx.min() < 0 or g_idx.max() >= groups):
        raise InvalidInputError("Invalid or unsupported group index")
    else:
        group_ids = g_idx.long()
    # GPTQ packs along the input axis. AWQ GEMM interleaves output columns.
    values = _columns(qweight, True) if awq else _columns(qweight.T).T
    return ((values - zeros[group_ids]) * scales.float()[group_ids]).T.contiguous()


def read_packed_linear(path: Checkpoint, module: str, *, layout: str) -> torch.Tensor:
    """Read an exported 4-bit projection as [output, input] FP32 on CPU.

    Supply the module path without a suffix, e.g. model.layers.2.mlp.up_proj.
    The caller must identify the layout. AWQ returns the stored, scaled basis.
    """
    if layout not in LAYOUTS:
        raise InvalidInputError(f"Choose a four-bit layout from {LAYOUTS}")
    if not module or module.endswith((".weight", ".qweight")):
        raise InvalidInputError("Supply the module name without the weight suffix")
    path = Path(path)
    files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
    tensors = {}
    with ExitStack() as stack:
        for file in files:
            shard = stack.enter_context(safe_open(file, framework="pt", device="cpu"))
            keys = set(shard.keys())
            for field in ("qweight", "qzeros", "scales", "g_idx"):
                key = f"{module}.{field}"
                if key in keys:
                    if field in tensors:
                        raise InvalidInputError(f"Duplicate tensor {key}")
                    tensors[field] = shard.get_tensor(key)
        missing = {"qweight", "qzeros", "scales"} - tensors.keys()
        if missing:
            raise InvalidInputError(f"{module} is missing {sorted(missing)}")
        return _decode(layout, **tensors)
