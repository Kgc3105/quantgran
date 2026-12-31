"""JIT implementations loaded only by an explicitly requested NVIDIA pipeline."""
import triton
import triton.language as tl


@triton.jit
def expand_int4(Codes, Scales, Weight, size, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < size
    byte = tl.load(Codes + i // 2, valid, 0).to(tl.int32)
    code = tl.where(i % 2 == 0, byte >> 4, byte & 15) - 8
    scale = tl.load(Scales + i // 64, valid, 0.)
    tl.store(Weight + i, code.to(tl.float32) * scale, valid)


@triton.jit
def swiglu(Gate, Up, Out, size, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < size
    x = tl.load(Gate + i, valid, 0.).to(tl.float32)
    up = tl.load(Up + i, valid, 0.)
    act = (x * tl.sigmoid(x)).to(Gate.dtype.element_ty)
    tl.store(Out + i, act * up, valid)


@triton.jit
def residual_norm(X, Residual, Weight, Out, eps, D: tl.constexpr, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    i = tl.program_id(0) * D + col
    mask = col < D
    x = tl.load(X + i, mask, 0.)
    r = tl.load(Residual + i, mask, 0.)
    w = tl.load(Weight + col, mask, 0.).to(tl.float32)
    z = (x + r).to(X.dtype.element_ty).to(tl.float32)
    inv = tl.rsqrt(tl.sum(z * z, axis=0) / D + eps)
    tl.store(Out + i, z * inv * w, mask)


@triton.jit
def masked_softmax(X, Mask, Out, D: tl.constexpr, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    i = tl.program_id(0) * D + col
    valid = col < D
    x = tl.load(X + i, valid, -float("inf")).to(tl.float32)
    drop = tl.load(Mask + i, valid, 0)
    x = tl.where(drop, -float("inf"), x)
    probs = tl.exp(x - tl.max(x, 0))
    tl.store(Out + i, probs / tl.sum(probs, 0), valid)


@triton.jit
def rotary_pair(Q, K, Cos, Sin, OQ, OK, QH: tl.constexpr, KH: tl.constexpr,
                S: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    token = row % S
    head = (row // S) % (QH + KH)
    batch = row // (S * (QH + KH))
    j = tl.arange(0, BLOCK)
    table = (batch * S + token) * D + j
    valid = j < D
    c = tl.load(Cos + table, valid, 0.).to(tl.float32)
    s = tl.load(Sin + table, valid, 0.).to(tl.float32)
    partner = (j + D // 2) % D
    if head < QH:
        offset_q = ((batch * QH + head) * S + token) * D
        xq = tl.load(Q + offset_q + j, valid, 0.).to(tl.float32)
        yq = tl.load(Q + offset_q + partner, valid, 0.).to(tl.float32)
        tl.store(OQ + offset_q + j, xq * c + tl.where(j < D // 2, -yq, yq) * s, valid)
    else:
        offset_k = ((batch * KH + head - QH) * S + token) * D
        xk = tl.load(K + offset_k + j, valid, 0.).to(tl.float32)
        yk = tl.load(K + offset_k + partner, valid, 0.).to(tl.float32)
        tl.store(OK + offset_k + j, xk * c + tl.where(j < D // 2, -yk, yk) * s, valid)


@triton.jit
def router(X, Weights, Ids, D: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * D + col, col < D, -float("inf")).to(tl.float32)
    slots = tl.arange(0, 8)
    logits = tl.full((8,), -float("inf"), tl.float32)
    for j in tl.static_range(K):
        best = tl.max(x, 0)
        expert = tl.min(tl.where(x == best, col, BLOCK), 0)
        tl.store(Ids + row * K + j, expert)
        logits = tl.where(slots == j, best, logits)
        x = tl.where(col == expert, -float("inf"), x)
    exp = tl.exp(logits - tl.max(logits, 0))
    tl.store(Weights + row * K + slots, exp / tl.sum(exp, 0), slots < K)


@triton.autotune(
    configs=[triton.Config({"ROWS": r, "WIDTH": w}, num_warps=n)
             for r, w, n in ((1, 256, 2), (4, 256, 4), (8, 512, 4))],
    key=["M", "N", "K", "INT8", "NF4", "AWQ"],
)
@triton.jit
def packed_linear(X, Codes, Scales, Table, Rescale, Bias, Out,
                  M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  INT8: tl.constexpr, NF4: tl.constexpr, AWQ: tl.constexpr,
                  HAS_BIAS: tl.constexpr, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    # Decode one tile in registers. Even columns use the high nibble.
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    token = tl.program_id(1)
    acc = tl.zeros((ROWS, WIDTH), tl.float32)
    for tile in range(tl.cdiv(K, WIDTH)):
        col = tile * WIDTH + tl.arange(0, WIDTH)
        valid = (row[:, None] < N) & (col[None, :] < K)
        x = tl.load(X + token * K + col, col < K, 0.).to(tl.float32)
        if AWQ:
            scale = tl.load(Rescale + col, col < K, 1.)
            x = (x / scale).to(X.dtype.element_ty).to(tl.float32)
        index = row[:, None] * K + col[None, :]
        step = tl.load(Scales + index // 64, valid, 0.)
        if INT8:
            decoded = tl.load(Codes + index, valid, 0).to(tl.float32)
        else:
            byte = tl.load(Codes + index // 2, valid, 0).to(tl.int32)
            code = tl.where(index % 2 == 0, byte >> 4, byte & 15)
            if NF4:
                decoded = tl.load(Table + code).to(tl.float32)
            else:
                decoded = (code - 8).to(tl.float32)
        w = (decoded * step).to(X.dtype.element_ty).to(tl.float32)
        acc += w * x[None, :]
    result = tl.sum(acc, 1)
    if HAS_BIAS:
        result += tl.load(Bias + row, row < N, 0.).to(tl.float32)
    tl.store(Out + token * N + row, result, row < N)
