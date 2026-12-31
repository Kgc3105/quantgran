# Optional Triton kernels in 1.7

Use a CUDA-enabled PyTorch environment with its matching Triton package on
Linux. No Triton import is required for the ordinary CPU paths. The optional
pipelines target NVIDIA GPUs. Use trusted models and allow time for the first
JIT compilation. Keep inputs contiguous, on one device, in FP32, FP16 or
hardware-supported BF16. For the full example use PyTorch with nn.RMSNorm.

```python
import torch
import quantgran as qg

class Gate(torch.nn.Module):
    def forward(self, gate, up):
        return torch.nn.functional.silu(gate) * up

inputs = tuple(torch.randn(128, 4096, device="cuda") for _ in range(2))
with qg.plan(Gate().eval(), inputs,
             candidates=("cuda_graph", "triton", "triton+cuda_graph"),
             repeats=15) as run:
    run.show()
    output = run(*inputs)
```

The planner compares verified candidates with eager. Failed JIT builds,
unsupported shapes, verification errors and missing patterns are recorded
in `run.report()["trials"]`. A row's `kernels` describes the matched patterns.
Inspect the status and selected pipeline before attributing a speedup.
No candidate is enabled automatically by installing Triton.

## Patterns

- `swiglu` combines a non-inplace functional or module SiLU with elementwise
  multiplication by a second tensor of the same shape and dtype.
- `residual_norm` recognizes `nn.RMSNorm(x + residual)` with last-axis
  normalization, a matching scale vector and equal input shapes.
- `masked_softmax` recognizes `scores.masked_fill(mask, -torch.inf).softmax(-1)`
  and equivalent torch or functional softmax calls. Use a full-size boolean mask
  with at least one unmasked score per row. True excludes a score.
- `quantgran.kernels.RotaryQK()` rotates half-split Q and K together. Supply
  [batch, heads, sequence, width] tensors with even width and cosine and sine
  tables shaped [batch, sequence, width]. Head counts may differ.
- `quantgran.kernels.TopKRouter(k)` returns FP32 softmax weights over the chosen
  experts and int64 indices. Use finite scores, at most 1024 experts and
  1–8 active experts. Lower indices win ties. This covers routing only.
- `packed_linear` decodes group-64 INT8, uniform INT4, NF4, GPTQ or AWQ weights
  inside the reduction for up to 16 input rows. It tests three Triton tile
  configurations during warmup. Set `precision="auto"`, a whole-model
  `max_relative_l2` and e.g. `methods=("int8",)` to let the planner create
  eligible packed layers. FP32 accumulation may differ from PyTorch rounding.

The two reference modules are ordinary PyTorch modules outside the planner.
Use FX-traceable stateless modules without hooks or in-place mutation. The
normalization, masking and rotary kernels support widths up to 16,384.
Only patterns with the supported semantics are intended. Validation samples
cannot prove equivalence for all future data. Test on representative inputs.

Run `python examples/triton_smoke.py --cuda --output triton.json` after installing
the checkout. This compares each kernel with its reference, including all five
packed formats. Omit `--cuda` for a CPU fallback check.

## Measured results

The [synthetic report](../benchmarks/triton-rtx8000.json) covers one Quadro RTX
8000, PyTorch 2.8.0+cu126 and Triton 3.4.0. Each number is the median warm
latency in microseconds over 11 individually synchronized FP32 calls. CUDA Graph
timings include copying inputs and cloning outputs. Planning includes JIT
compilation and verification and took up to 2.47 seconds per case in this run.

| Operation | Eager | CUDA Graph | Triton | Triton + graph |
| --- | ---: | ---: | ---: | ---: |
| SiLU × up | 39.41 | 78.62 | 299.38 | 60.00 |
| Residual RMSNorm | 87.14 | 54.43 | 348.15 | 52.87 |
| Masked softmax | 43.76 | 52.75 | 295.13 | 52.51 |
| Rotary Q/K | 156.29 | 81.54 | 346.36 | 77.77 |
| Top-4 routing | 242.00 | 73.72 | 301.95 | 59.24 |
| INT8 | 95.45 | 47.16 | 130.08 | 47.32 |
| Uniform INT4 | 169.53 | 47.75 | 132.99 | 46.44 |
| NF4 | 175.12 | 48.76 | 136.11 | 46.74 |
| GPTQ | 176.83 | 48.20 | 127.27 | 46.02 |
| AWQ | 205.72 | 47.92 | 134.87 | 46.07 |

Triton with graph replay won seven cases. Several margins were small.
Eager won SiLU and masking. Graph replay alone won INT8. The routing
reference uses repeated maxima for deterministic tie handling. The packed
cases compare against QuantGran's reference unpacking with identical weights.
Maximum relative L2 versus those references was below 1.5e-7. This measures
kernel agreement. Quantization introduces a separate error.

In a separate memory search the planner chose INT8 with Triton. Relative L2
versus the source FP32 linear layer was 0.00402. The small FP32 layer ran
faster than its packed alternatives. These tests do not measure model quality
or generation throughput. Recheck the tradeoffs on your own workload.
