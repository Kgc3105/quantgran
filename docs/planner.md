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
