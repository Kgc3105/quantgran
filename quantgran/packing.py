"""Four-bit linear weights for analysis, with a small, explicit storage format."""

from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import save_file

from .types import Checkpoint
from .errors import CheckpointError, InvalidInputError
from ._validation import _packed_file


_NF4 = (-1., -.6961928009986877, -.5250730514526367, -.39491748809814453,
        -.28444138169288635, -.18477343022823334, -.09105003625154495, 0.,
        .07958029955625534, .16093020141124725, .24611230194568634, .33791524171829224,
        .44070982933044434, .5626170039176941, .7229568362236023, 1.)
METHODS = ("uniform", "nf4", "gptq", "awq")


@dataclass(frozen=True)
class PackedWeight:
    """One [output, input] projection. Even columns occupy the high nibble."""

    method: str
    codes: torch.Tensor
    scales: torch.Tensor
    input_scale: torch.Tensor | None = None

    def __post_init__(self):
        c, s = self.codes, self.scales
        if self.method not in METHODS:
            raise InvalidInputError("Unknown packing method")
        if c.ndim != 2 or not c.numel() or c.dtype != torch.uint8:
            raise InvalidInputError("Expected a nonempty uint8 code matrix")
        if (s.ndim != 2 or not s.numel() or s.shape[0] != c.shape[0]
                or c.shape[1] % s.shape[1] or s.device != c.device or s.dtype != torch.float32
                or not torch.isfinite(s).all() or (s < 0).any()):
            raise InvalidInputError("Invalid group scales")
        a = self.input_scale
        if (a is not None) != (self.method == "awq"):
            raise InvalidInputError("Only AWQ requires an input scale")
        if a is not None and (a.shape != (self.shape[1],) or a.dtype != torch.float32
                              or a.device != c.device or not torch.isfinite(a).all() or (a <= 0).any()):
            raise InvalidInputError("Invalid input scale")
        if self.method != "nf4" and ((c >> 4 == 0).any() or (c & 15 == 0).any()):
            raise InvalidInputError("Reserved symmetric code")

    @property
    def shape(self) -> tuple[int, int]:
        return self.codes.shape[0], self.codes.shape[1] * 2

    @property
    def group(self) -> int:
        return self.shape[1] // self.scales.shape[1]

    @property
    def payload_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self._tensors().values())

    @property
    def bpw(self) -> float:
        return 8 * self.payload_bytes / (2 * self.codes.numel())

    def _tensors(self):
        data = {"codes": self.codes, "scales": self.scales}
        if self.input_scale is not None:
            data["input_scale"] = self.input_scale
        return data

    def save(self, path: Checkpoint) -> None:
        """Write a single projection to a new QuantGran safetensors file."""
        path = Path(path)
        if path.suffix != ".safetensors":
            raise InvalidInputError("Expected a .safetensors output")
        if path.exists():
            raise FileExistsError(path)
        save_file(self._tensors(), path, metadata={"format": "quantgran-v1", "method": self.method})

    @classmethod
    def load(cls, path: Checkpoint) -> "PackedWeight":
        with _packed_file(path) as f:
            meta = f.metadata() or {}
            if meta.get("format") != "quantgran-v1" or meta.get("method") not in METHODS:
                raise CheckpointError("Expected a QuantGran v1 projection")
            keys = {"codes", "scales"}
            if meta["method"] == "awq":
                keys.add("input_scale")
            if set(f.keys()) != keys:
                raise CheckpointError("Unexpected tensor names")
            try:
                return cls(meta["method"], **{k: f.get_tensor(k) for k in keys})
            except InvalidInputError as exc:
                raise CheckpointError(str(exc)) from exc

    def dequantize(self) -> torch.Tensor:
        """Return the effective FP32 weight, including inverse AWQ rescaling."""
        table = self.scales.new_tensor(_NF4) if self.method == "nf4" else None
        values = _decode4(self.codes, self.scales, table)
        if self.input_scale is not None:
            values.div_(self.input_scale)
        return values


def _decode4(codes, scales, table):
    """Expand already validated high-nibble-first codes without host synchronization."""
    idx = torch.stack((codes >> 4, codes & 15), dim=-1).flatten(1)
    values = table[idx.long()] if table is not None else idx.float() - 8
    values.reshape(scales.numel(), -1).mul_(scales.reshape(-1, 1))
    return values


def _pack(method, codes, scales, input_scale=None):
    codes = codes.to(torch.uint8)
    packed = (codes[:, ::2] << 4) | codes[:, 1::2]
    return PackedWeight(method, packed.contiguous(), scales.contiguous(), input_scale)


def _steps(w, group):
    peak = w.reshape(w.shape[0], -1, group).abs().amax(-1)
    return torch.where(peak == 0, 1., peak / 7)


def _uniform(w, group):
    steps = _steps(w, group)
    grouped = w.reshape(-1, group)
    codes = (grouped / steps.reshape(-1, 1)).round().clamp_(-7, 7)
    return codes.reshape_as(w), steps


def _refined_uniform(w, group):
    """Try smaller symmetric ranges, then refit scales to the rounded codes."""
    # Bound scratch space independently of the number of output channels.
    scales = _steps(w, group)
    scales.masked_fill_(scales == 0, torch.finfo(scales.dtype).tiny)
    codes = torch.empty_like(w, dtype=torch.uint8)
    width = max(1, (1 << 20) // group)
    for x, step, dest in zip(w.view(-1, group).split(width),
                             scales.view(-1, 1).split(width),
                             codes.view(-1, group).split(width)):
        base = step.clone()
        best = (x / base).round().clamp_(-7, 7)
        error = (x - best * base).square().sum(1, keepdim=True)
        for factor in (.97, .94, .91, .88, .85, .80, None, None):
            if factor is None:
                denom = best.square().sum(1, keepdim=True)
                proposal = (x * best).sum(1, keepdim=True) / denom.clamp_min(1)
            else:
                proposal = base * factor
            proposal = torch.where(proposal > 0, proposal, step)
            trial = (x / proposal).round().clamp_(-7, 7)
            mse = (x - trial * proposal).square().sum(1, keepdim=True)
            improve = mse < error
            best = torch.where(improve, trial, best)
            step.copy_(torch.where(improve, proposal, step))
            error = torch.where(improve, mse, error)
        dest.copy_(best + 8)
    return _pack("uniform", codes, scales)


def _nf4(w, group, backend):
    if backend == "bitsandbytes":
        if group not in (64, 128, 256, 512, 1024, 2048, 4096):
            raise InvalidInputError("Unsupported bitsandbytes block size")
        try:
            from bitsandbytes.functional import quantize_4bit
        except ImportError as error:
            raise ImportError("Install quantgran[nf4] to use bitsandbytes") from error
        data, state = quantize_4bit(w.contiguous(), blocksize=group, quant_type="nf4",
                                    compress_statistics=False)
        return PackedWeight("nf4", data.reshape(w.shape[0], -1),
                            state.absmax.reshape(w.shape[0], -1))
    grid = w.new_tensor(_NF4)
    x = w.reshape(-1, group)
    peak = x.abs().amax(dim=1, keepdim=True)
    norm = x / torch.where(peak == 0, 1., peak)
    codes = torch.bucketize(norm, (grid[1:] + grid[:-1]) / 2)
    return _pack("nf4", codes.reshape_as(w), peak.reshape(w.shape[0], -1))


def _gptq(w, x, group):
    """Static input groups, descending activation order, lazy 128-column updates."""
    gram = x.T @ x / len(x)
    diagonal = gram.diagonal()
    perm = diagonal.argsort(descending=True, stable=True)
    if diagonal.max() == 0:
        codes, steps = _uniform(w, group)
        return _pack("gptq", codes + 8, steps)
    diagonal.add_(diagonal.mean() * .01)
    gram = gram[perm][:, perm]
    upper = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(gram)), upper=True)
    work = w[:, perm].contiguous()
    steps = _steps(w, group)
    order = (perm // group).tolist()
    codes = torch.empty_like(work, dtype=torch.uint8)
    for start in range(0, w.shape[1], 128):
        end = min(start + 128, w.shape[1])
        errors = torch.empty_like(work[:, start:end])
        for col in range(start, end):
            step = steps[:, order[col]]
            q = (work[:, col] / step).round().clamp_(-7, 7)
            codes[:, col] = q + 8
            residual = (work[:, col] - q * step) / upper[col, col]
            errors[:, col-start] = residual
            work[:, col+1:end].addr_(residual, upper[col, col+1:end], alpha=-1)
        if end < w.shape[1]:
            work[:, end:].addmm_(errors, upper[start:end, end:], alpha=-1)
    return _pack("gptq", codes[:, perm.argsort()], steps)


def _awq(w, x, group):
    """Per-linear activation-scale search with an optional local clipping pass."""
    mean = x.abs().mean(0)
    best = float("inf")
    for i in range(20):
        s = mean.pow(i / 20).clamp_min_(1e-4)
        s = s / (s.min() * s.max()).sqrt()
        codes, steps = _uniform(w * s, group)
        approx = (codes.reshape(-1, group) * steps.reshape(-1, 1)).reshape_as(w) / s
        loss = (x @ (w - approx).T).square().mean().item()
        if loss < best:
            best, scale = loss, s
    if not torch.isfinite(mean).all() or best == float("inf"):
        raise InvalidInputError("Activation scale search overflowed")
    # Search group-local clipping ranges in bounded batches. Keep the original
    # candidate if clipping makes the full linear output worse.
    scaled = w * scale
    clipped = scaled.clone()
    tokens = (x[:256] / scale).reshape(-1, w.shape[1] // group, group).transpose(0, 1)
    for start in range(0, len(w), 64):
        chunk = scaled[start:start+64].reshape(-1, w.shape[1] // group, group)
        target = clipped[start:start+64].view_as(chunk)
        peak = chunk.abs().amax(-1, keepdim=True)
        lowest = torch.full_like(peak, float("inf"))
        for i in range(10):
            limit = peak * (1 - .05 * i)
            step = torch.where(limit == 0, 1., limit / 7)
            delta = chunk - (chunk / step).round().clamp_(-7, 7) * step
            error = torch.einsum("rgi,gti->rgt", delta, tokens).square().mean(-1, keepdim=True)
            target.copy_(torch.where(error < lowest, chunk.clamp(-limit, limit), target))
            lowest = torch.minimum(error, lowest)
    codes, steps = _uniform(clipped, group)
    trial = _pack("awq", codes + 8, steps, scale)
    if (x @ (w - trial.dequantize()).T).square().mean().item() <= best:
        return trial
    codes, steps = _uniform(scaled, group)
    return _pack("awq", codes + 8, steps, scale)


@torch.no_grad()
def pack_weight(weight: torch.Tensor, method: str, *, group: int = 64,
                calibration: torch.Tensor | None = None, backend: str = "torch",
                refine_scales: bool = False) -> PackedWeight:
    """Pack one dense linear matrix. GPTQ and AWQ need observed input activations."""
    if type(refine_scales) is not bool or (refine_scales and method != "uniform"):
        raise InvalidInputError("refine_scales requires uniform packing and a boolean")
    if method not in METHODS:
        raise InvalidInputError(f"Choose a method from {METHODS}")
    if weight.ndim != 2 or not weight.numel() or not weight.is_floating_point():
        raise InvalidInputError("Expected a nonempty floating-point weight matrix")
    if type(group) is not int or group < 2 or group % 2 or weight.shape[1] % group:
        raise InvalidInputError("Group must be even and divide the input width")
    if backend != "torch" and (method != "nf4" or backend != "bitsandbytes"):
        raise InvalidInputError("Only NF4 supports the optional bitsandbytes backend")
    w = weight.float().contiguous()
    if not torch.isfinite(w).all():
        raise InvalidInputError("Nonfinite weights")
    if method == "nf4":
        return _nf4(w, group, backend)
    if method == "uniform":
        if refine_scales:
            return _refined_uniform(w, group)
        codes, steps = _uniform(w, group)
        return _pack(method, codes + 8, steps)
    if (calibration is None or not calibration.is_floating_point() or calibration.ndim < 2
            or calibration.shape[-1] != w.shape[1] or not calibration.numel()):
        raise InvalidInputError("Supply calibration activations shaped [..., input width]")
    x = calibration.to(w).reshape(-1, w.shape[1])
    if not torch.isfinite(x).all():
        raise InvalidInputError("Nonfinite calibration inputs")
    return (_gptq if method == "gptq" else _awq)(w, x, group)
