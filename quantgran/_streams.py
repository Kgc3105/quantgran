"""Reuse a side stream across serial graph sessions on the same device and thread."""
from threading import local

import torch

_state = local()


def decode_stream(device: torch.device) -> torch.cuda.Stream:
    # cuBLAS may retain a workspace per stream. Creating a side stream on
    # every capture keeps increasing allocations across model reloads.
    index = device.index if device.index is not None else torch.cuda.current_device()
    if not hasattr(_state, "streams"):
        _state.streams = {}
    streams: dict[int, torch.cuda.Stream] = _state.streams
    if index not in streams:
        streams[index] = torch.cuda.Stream(device=index)
    return streams[index]
