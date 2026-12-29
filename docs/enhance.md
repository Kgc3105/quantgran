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

## Multiple shapes and persistent tuning in 1.2.0

With the same model and input as above, run the following in two separate
processes to exercise persistent tuning on NVIDIA hardware.

```python
with qg.enhance(model, x, dynamic=True, max_shapes=4, cache=True,
                cache_key="encoder-v1") as run:
    for batch in (8, 2, 16, 8):
        print(run(x[:1].repeat(batch, 1)).shape)
    print(run.report())
```

The default `dynamic=False` keeps the fixed example behavior. With dynamic
mode the first use of each exact shape, stride, dtype, device and keyword
order prepares a separate entry. There is no padding. Unseen shapes can
incur setup latency. The least recently used entry is removed when the
limit is reached. The limit counts entries, not bytes. `report()` gives
the resident signatures, their call counts and the total eviction count.

Caching is off by default. Pass a dedicated directory or use `cache=True`
for `~/.cache/quantgran/enhance`. Only auto decisions from measured
comparisons are saved. CPU fallback and forced modes never write a decision.
Each JSON file contains a schema version, digest and winning backend. The
digest includes architecture, parameter metadata, runtime, GPU, objective,
repeats and input signature. Weight contents, custom forward logic and
driver changes are not tracked. Set a fresh `cache_key` after those change.

A cached eager choice skips capture. A cached graph choice still requires
new buffers, capture, output verification and up to three timing samples
per backend. Regressions revert to eager. No graph or tensor is deserialized.
Missing or corrupt entries are treated as misses. Inspect `cache_hit`,
`cache_written` and `timing_repeats` on each report entry. The disk cache
has no automatic size limit. Disable caching or change the key to retune.

Run `python -m examples.enhance_smoke --cuda --output enhance.json` for a
synthetic MLP check. It forces graph replay, checks that older outputs survive,
compares warm execution against eager, exercises shape eviction and reopens
the decision directory. The default command without `--cuda` checks the CPU
fallback only. No model download is needed.

## Measured GPU example

[Recorded reports for both wheels](../benchmarks/enhance-gpu.json) were
collected on one Quadro RTX 8000 with PyTorch 2.8.0+cu126. Each process
ran an FP16 MLP with eight 256-wide linear layers and SiLU activations.
Both versions verified replay and selected CUDA Graphs for a batch of one.

| Version | Eager | Automatic | Eager / automatic | Auto setup after forced replay |
| --- | ---: | ---: | ---: | ---: |
| 1.1.0 | 384.73 µs | 72.16 µs | 5.33× | 60.86 ms |
| 1.2.0 | 276.23 µs | 70.16 µs | 3.94× | 55.68 ms |

Each time is the median of five groups of 20 queued forward calls, divided
by 20. Setup is excluded. The earlier forced graph setup took 1.44 s and
0.33 s respectively. The eager baselines differ between processes, so the
ratios only compare paths within a row. These numbers describe a synthetic
forward pass. They cannot predict LLM generation throughput.

In 1.2.0 the sequence of batch sizes 1, 8, 1, 32, 8 matched eager outputs
with two resident slots and two evictions. Both entries retained after
reopening the directory were cache hits and passed fresh output checks.
This exercised two handles within one process.
