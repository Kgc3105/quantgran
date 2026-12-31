# Planning inference for a PyTorch module

Install this checkout with `python -m pip install .`. For repeated inference on a
fixed tensor signature, plan once and use the returned callable many times.

```python
import torch
import quantgran as qg

device = "cuda" if torch.cuda.is_available() else "cpu"
model = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3),
                            torch.nn.BatchNorm2d(8)).eval().to(device)
x = torch.randn(2, 3, 32, 32, device=device)
with qg.plan(model, x, objective="throughput", max_memory_gib=12,
             validation_inputs=(x + 0.1,), repeats=9) as run:
    run.show()
    y = run(x)
    report = run.report()
```

## Search in 1.5

From 1.7, [Triton kernels](triton.md) can also be requested as
`"triton"` and `"triton+cuda_graph"` in the candidate tuple.

Eager always participates. The default `candidates` tuple adds `cuda_graph`,
`fusion` and `fusion+cuda_graph`. Pass an explicit tuple to include `compile`
or `fusion+compile`. Compilation can require a native toolchain and significant
setup time. Fusion uses the [1.4 patterns](api.md#operator-fusion-in-14).
Each trial runs independently. A failed candidate is recorded and skipped.
The winner is rebuilt and checked again before use to avoid keeping all the
candidates in memory. The total `planning_ms` includes this recheck.

- Latency ranks by median wall time for one forward with CUDA synchronization.
- Throughput ranks by median time per call over blocks of ten forwards with
  one synchronization per block. Batch size stays fixed.
- Memory minimizes `budget_bytes`, breaking ties with latency.
- CPU counts unique storage of registered parameters, buffers and example inputs.
  CUDA adds live allocations since wrapping the transformed module and the warm
  forward peak using PyTorch allocator counters. This resets device peak stats.
  Run with no concurrent CUDA tasks in the process. The budget is an acceptance
  test for the standalone pipeline. It excludes temporary search and calibration
  costs, external allocations, reserved memory and other copies of the source.
  Leave free memory for planning. An infeasible budget raises `BudgetError`.

Use a deterministic, stateless evaluation model and contiguous tensor inputs on
one device. Supply a tensor, positional tuple or keyword dictionary. Return a
tensor or nested plain tuples, lists or dictionaries of tensors. The example and
all validation inputs must have the same signature. Without validation inputs the
planner synthesizes a second probe. Default verification uses PyTorch's close
check. An explicit `max_relative_l2` instead bounds the worst relative L2 over
all floating output tensors and probes. Zero references and integer outputs
require exact agreement. Validate task accuracy separately. Keep the model,
weights, inputs during each forward, precision settings and CUDA stream stable.
Use `plan_runtime` or `optimize` for checkpoint-based language model generation.

## Automatic precision in 1.6

```python
from torch import nn

net = nn.Sequential(nn.Linear(256, 512), nn.SiLU(), nn.Linear(512, 128)).eval()
x, validation, test = [torch.randn(32, 256) for _ in range(3)]
with qg.plan(net, x, objective="memory", precision="auto",
             max_layer_relative_l2=.01, max_relative_l2=.03,
             validation_inputs=(validation,), candidates=()) as run:
    print(run.report()["selected_layers"])
    prediction = run(test)
```

This mode requires an explicit whole-model error limit. A copy of the module
structure observes up to 128 rows from the first call to each eligible Linear
on the example. Layers with shared parameters, custom subclasses and unused
layers stay unchanged. Avoid hooks and use models that support deepcopy.
The source weights remain intact. Unchanged parameters are shared.

The mixed policy chooses the smallest passing layer by stored bytes, then by
relative L2. It compares uniform INT4, NF4, INT8 and, for FP32 sources, FP16
and BF16. The planner also times separate floating-point policies when distinct.
The original model competes with all policies. Pass e.g.
`methods=("uniform", "gptq", "awq", "nf4", "int8")` for activation-calibrated
four-bit alternatives. GPTQ requires a quadratic workspace in the input width.
Packed formats require input widths divisible by 64 and use reference unpacking
during inference. They can increase latency or peak memory. This greedy search
does not enumerate every layer combination.

Inspect `layer_calibration`, `calibration_error`, `precision_policies` and
`selected_layers` in the report. The selected plan is in memory only. Use
[`export_mixed`](mixed.md) for persistent checkpoint export with its own formats.
The weight conversions leave the generation KV cache in its existing precision.
For a reproducible comparison run `python examples/planner_smoke.py` with
optional `--cuda` and `--output report.json`.

### GPU check

One Quadro RTX 8000 with PyTorch 2.8.0+cu126 ran the example on a four-block
FP32 residual MLP, input shape (16, 512). Median microseconds per forward over
seven blocks of ten calls were as follows.

| Version | Eager | CUDA Graph | Fusion | Fusion + CUDA Graph |
| --- | ---: | ---: | ---: | ---: |
| 1.5.0 | 366.27 | 177.11 | 461.78 | 167.65 |
| 1.6.0 | 373.34 | 176.92 | 468.69 | 167.21 |

In a separate memory search, 1.6 selected INT8 on all twelve Linear layers
with eager execution. Budgeted bytes fell from 13,852,672 to 5,660,672,
while median latency rose from 0.425 to 1.021 ms. Held-out relative L2 was
0.00144. Allocator state, including reusable workspaces, can change these
measurements. These are synthetic forward passes. Measure generation and
task quality on your own model before deploying.
