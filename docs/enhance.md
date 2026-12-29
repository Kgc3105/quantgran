# Enhance a PyTorch module

From the source checkout, install with `python -m pip install .`. Use a CUDA
build of PyTorch for NVIDIA acceleration. CPU and ROCm use eager inference.

```python
import torch
import quantgran as qg

device = "cuda" if torch.cuda.is_available() else "cpu"
model = torch.nn.Sequential(torch.nn.Linear(256, 512), torch.nn.SiLU()).eval().to(device)
x = torch.randn(8, 256, device=device)
with qg.enhance(model, example_inputs=x) as run:
    y = run(x)
    print(run.report())
```

Pass one tensor, a tuple of positional tensors or a dict of keyword tensors as the example.
Call the handle with the same convention, for example `run(*pair)` or `run(**inputs)`.
The handle runs under inference mode. It accepts dense tensors and captures
contiguous nonempty inputs on one GPU. Graph outputs must be tensors or plain
lists, tuples and string-keyed dictionaries of tensors. Each replay clones its
outputs so later calls cannot overwrite them. Use the original CUDA stream.

## Scope

Use a deterministic, stateless eval module with fixed control flow for each
signature. Keep weights, buffers, device, dtype, precision settings, hooks and
configuration unchanged. Rebuild the handle after changes. Avoid training,
input mutation, RNG, side effects, data-dependent Python branches and external
mutable buffers. Capture may run the module several times and can execute Python
code only during setup. Never capture concurrently with other CUDA work.
Use [optimize](optimizer.md) for stateful decoder generation and KV caches.

## Choosing a backend

- `backend="auto"` checks a replay against eager results for the example and a
  perturbed input using PyTorch's dtype-specific tolerances. Two probes do not
  guarantee correctness for every input. Validate your own data.
- The faster median wins with ties going to eager. Timings include input copies
  and output clones. Latency measures one synchronized call. Throughput measures
  ten queued calls per sample and reports milliseconds per call. Both use five
  samples by default. Setup and dispatch overhead are separate. Actual application
  speed can differ. No speedup is guaranteed.
- `backend="eager"` skips capture. `backend="cuda_graph"` requires successful
  capture and skips timing selection. Only explicit modes accept `verify=False`.
  Unsupported setups and failed verification fall back in auto mode. Runtime
  errors after selection propagate to the caller.
- New input signatures use eager in automatic mode. Forced graphs reject them.
  Read `report()` before closing the handle. The context manager releases graph
  references. The original module remains yours.
