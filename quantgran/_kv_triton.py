"""Expand packed history into the attention buffer without an unpacked prefix copy."""
import torch
import triton
import triton.language as tl


@triton.jit
def _expand(Codes, Scales, Out, prefix, capacity, length,
            D: tl.constexpr, INT4: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    bh = row // prefix
    time = row % prefix
    source = bh * capacity + time
    col = tl.arange(0, BLOCK)
    if INT4:
        packed = tl.load(Codes + source * (D // 2) + col // 2, col < D, 0).to(tl.int32)
        code = tl.where(col % 2 == 0, packed >> 4, packed & 15) - 8
    else:
        code = tl.load(Codes + source * D + col, col < D, 0).to(tl.int32)
    scale = tl.load(Scales + source)
    tl.store(Out + (bh * length + time) * D + col, code.to(tl.float32) * scale, col < D)


def expand(codes, scales, raw, prefix, bits):
    b, h, tokens, d = raw.shape
    length = prefix + tokens
    if (not raw.is_cuda or d > 16384 or b * h * max(length, codes.shape[2]) * d >= 2**31 - 16384
            or not codes.is_contiguous() or not scales.is_contiguous()):
        raise ValueError("Unsupported Triton cache layout or size")
    out = raw.new_empty((b, h, length, d))
    with torch.cuda.device(raw.device):
        _expand[(b * h * prefix,)](codes, scales, out, prefix, codes.shape[2], length, d,
                                   bits == 4, triton.next_power_of_2(d))
        out[:, :, prefix:].copy_(raw)
    return out
