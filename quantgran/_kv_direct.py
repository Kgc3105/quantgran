"""Triton K8/V4 decode. Positions live on the GPU so CUDA graphs can replay."""
import torch
import triton
import triton.language as tl


@triton.jit
def _round_even(x):
    a = tl.abs(x)
    base = tl.floor(a).to(tl.int32)
    frac = a - base.to(tl.float32)
    up = (frac > 0.5) | ((frac == 0.5) & ((base & 1) != 0))
    result = base + up.to(tl.int32)
    return tl.where(x < 0, -result, result)


@triton.jit
def _advance(K, V, Position, KC, VC, KS, VS, KR, VR,
             CAP: tl.constexpr, RING: tl.constexpr, D: tl.constexpr):
    # RING = recent tokens + one slot for the current token. Retire the
    # oldest slot into packed storage but still attend to its exact value now.
    h = tl.program_id(0)
    pos = tl.load(Position).to(tl.int32)
    write = (h * RING + pos % RING) * D
    old = (h * RING + (pos + 1) % RING) * D
    dest = h * CAP + pos - (RING - 1)
    j = tl.arange(0, D)
    pair = tl.arange(0, D // 2)
    key = tl.load(KR + old + j).to(tl.float32)
    even = tl.load(VR + old + 2 * pair).to(tl.float32)
    odd = tl.load(VR + old + 2 * pair + 1).to(tl.float32)
    km = tl.max(tl.abs(key), 0)
    vm = tl.max(tl.maximum(tl.abs(even), tl.abs(odd)), 0)
    # Match the FP32 scalar reciprocals used by _pack on CUDA. Rounding
    # max/127 directly can change a half-way input by one integer code.
    ks = tl.where(km == 0, 1., km * (1.0 / 127.0))
    vs = tl.where(vm == 0, 1., vm * (1.0 / 7.0))
    kk = tl.minimum(127, tl.maximum(-127, _round_even(tl.div_rn(key, ks))))
    a = tl.minimum(7, tl.maximum(-7, _round_even(tl.div_rn(even, vs)))) + 8
    b = tl.minimum(7, tl.maximum(-7, _round_even(tl.div_rn(odd, vs)))) + 8
    tl.store(KC + dest * D + j, kk)
    tl.store(VC + dest * (D // 2) + pair, (a << 4) | b)
    tl.store(KS + dest, ks)
    tl.store(VS + dest, vs)
    tl.store(KR + write + j, tl.load(K + h * D + j))
    tl.store(VR + write + j, tl.load(V + h * D + j))


@triton.jit
def _partial(Q, Position, KC, VC, KS, VS, KR, VR, Acc, Max, Den,
             SCALE: tl.constexpr, GROUP: tl.constexpr, CAP: tl.constexpr,
             RING: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
             PREFIX_BLOCKS: tl.constexpr, PARTS: tl.constexpr):
    part = tl.program_id(0)
    h = tl.program_id(1)
    kv = h // GROUP
    prefix = tl.load(Position).to(tl.int32) - (RING - 1)
    col = tl.arange(0, D)
    tile = tl.arange(0, BLOCK)
    q = tl.load(Q + h * D + col).to(tl.float32)
    # Distinct tiles for packed history and the exact ring. All ring slots
    # are visible to this single, unpadded causal query, in any order.
    if part < PREFIX_BLOCKS:
        t = part * BLOCK + tile
        valid = t < prefix
        row = kv * CAP + t
        ks = tl.load(KS + row, valid, 0.)
        vs = tl.load(VS + row, valid, 0.)
        ki = tl.load(KC + row[:, None] * D + col[None, :], valid[:, None], 0)
        packed = tl.load(VC + row[:, None] * (D // 2) + col[None, :] // 2,
                         valid[:, None], 0).to(tl.int32)
        vi = tl.where(col[None, :] % 2 == 0, packed >> 4, packed & 15) - 8
        key = (ki.to(tl.float32) * ks[:, None]).to(tl.float16)
        value = (vi.to(tl.float32) * vs[:, None]).to(tl.float16)
    else:
        t = (part - PREFIX_BLOCKS) * BLOCK + tile
        valid = t < RING
        off = (kv * RING + t[:, None]) * D + col[None, :]
        key = tl.load(KR + off, valid[:, None], 0.)
        value = tl.load(VR + off, valid[:, None], 0.)
    score = tl.sum(key.to(tl.float32) * q[None, :], axis=1) * SCALE
    score = tl.where(valid, score, -float("inf"))
    peak = tl.max(score, axis=0)
    # The last capacity tiles can be entirely unused on early decode steps.
    prob = tl.exp(score - tl.where(peak == -float("inf"), 0., peak))
    index = h * PARTS + part
    tl.store(Max + index, peak)
    tl.store(Den + index, tl.sum(prob, axis=0))
    tl.store(Acc + index * D + col, tl.sum(prob[:, None] * value.to(tl.float32), axis=0))


@triton.jit
def _combine(Acc, Max, Den, Out, PARTS: tl.constexpr, D: tl.constexpr,
             BLOCK: tl.constexpr, WIDTH: tl.constexpr):
    h = tl.program_id(0)
    col = tl.program_id(1) * WIDTH + tl.arange(0, WIDTH)
    p = tl.arange(0, BLOCK)
    i = h * PARTS + p
    peaks = tl.load(Max + i, p < PARTS, -float("inf"))
    weight = tl.exp(peaks - tl.max(peaks, axis=0))
    sums = tl.load(Den + i, p < PARTS, 0.)
    acc = tl.load(Acc + i[:, None] * D + col[None, :], p[:, None] < PARTS, 0.)
    result = tl.sum(acc * weight[:, None], 0) / tl.sum(weight * sums, 0)
    tl.store(Out + h * D + col, result)


def attend(layer, q, k, v, position, scratch, block, scale):
    h, d = layer.keys.shape[0], layer.keys.shape[-1]
    heads = q.shape[1]
    cap = layer.keys.shape[1]
    ring = layer.recent_keys.shape[1]
    if (q.shape != (1, heads, 1, d) or k.shape != (1, h, 1, d) or v.shape != k.shape
            or any(t.dtype != torch.float16 or t.device != layer.keys.device
                   or not t.is_contiguous() for t in (q, k, v))):
        raise ValueError("Unexpected single-token attention layout")
    arrays = (layer.keys, layer.values, layer.ks, layer.vs, layer.recent_keys, layer.recent_values)
    _advance[(h,)](k, v, position, *arrays, cap, ring, d, num_warps=1)
    acc, peaks, sums = scratch
    parts = peaks.shape[1]
    _partial[(parts, heads)](q, position, *arrays, acc, peaks, sums, scale, heads // h,
                              cap, ring, d, block, triton.cdiv(cap, block), parts,
                              num_warps=4 if block * d <= 8192 else 8)
    out = torch.empty_like(q)
    # Keep the reduction tile bounded at 32K contexts on small-register GPUs.
    width = 32 if parts <= 256 else 8
    _combine[(heads, d // width)](acc, peaks, sums, out, parts, d,
                                  triton.next_power_of_2(parts), width, num_warps=4)
    return out
