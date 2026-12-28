"""Translate invalid arguments and corrupt packed data at the point of use."""
from contextlib import contextmanager

from safetensors import SafetensorError, safe_open
import torch

from .errors import CheckpointError, InvalidInputError
from .types import Device


def _device(value: Device) -> torch.device:
    try:
        device = torch.device(value)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise InvalidInputError("Expected a CPU or CUDA device") from exc
    if device.type not in ("cpu", "cuda"):
        raise InvalidInputError("Runtime planning supports CPU and CUDA")
    return device


@contextmanager
def _packed_file(path):
    try:
        with safe_open(path, framework="pt", device="cpu") as shard:
            yield shard
    except SafetensorError as exc:
        raise CheckpointError(f"Cannot read packed tensors from {path} ({exc})") from exc
