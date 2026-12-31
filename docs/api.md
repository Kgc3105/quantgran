# Python API for QuantGran

## Stable text inference in 2.x

Use [load and TextModel](inference.md) for single-request text generation.
The stable surface includes `load`, `generate`, `stream`, `tokenizer`, `summary`,
`close` and the context manager. Minor releases may extend report dictionaries
and add optional arguments. Backend names, timing results and internal profile
formats may change. The previous checkpoint and loaded-model calls remain
available. No migration is required for existing users.

## Existing 1.x APIs

See [KV cache compression](kv.md) for `KVConfig`, `KVPlan`, `plan_kv_cache`
and `kv_session` in 1.8.

See [inference planning](planner.md) for the callable `plan` API introduced in 1.5.

The 1.x compatibility policy applies from **1.0.0** onward. For direct model
loading from this checkout, run `python -m pip install ".[mixed]"`. The base
installation supports planning, analysis, packing and restoration.

## Diagnosis and selection

From 1.3, profile a stateless evaluation model on one CPU or CUDA device.

```python
import torch
import quantgran as qg

model = torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.SiLU()).eval()
x = torch.randn(16, 64)
report = qg.diagnose(model, example_inputs=x, repeats=7, top_k=5)
report.show()
with qg.enhance(model, x, candidates=("cuda_graph", "compile")) as run:
    y = run(x)
    print(run.report())
```

`Diagnosis` is a JSON-compatible dictionary. The median in milliseconds excludes
warmup and tracing. CPU and CUDA tables show self microseconds over one separate
forward, with percentages relative to each table's full total before truncation.
Times may overlap. Notes are heuristics. Missing profiler data leaves latency usable.

The default comparison stays eager versus CUDA Graphs. Custom candidate tuples
require automatic selection and cache disabled. Each viable candidate must pass
the example and a second probe before timing. See `failures` per signature for
skips. Forced `backend="compile"` uses `torch.compile(fullgraph=True, dynamic=False)`
and raises on setup failure or a changed static signature. Compilation requires
a compatible PyTorch toolchain and can have high first-call cost. Use trusted
models and keep weights, execution settings and control flow fixed.

### Operator fusion in 1.4

Pass `candidates=("cuda_graph", "fusion", "compile")` to compare all three
independently, or just `candidates=("fusion",)` to compare FX with eager.
Inspect `run.report()["signatures"][0]["fusions"]` for matched module paths
when tracing succeeds. The separate `backend` field identifies the winner.
Forced `backend="fusion"` raises if no pattern matches.

- Consecutive ordinary Linear modules with the same input, dtype and bias
  policy share one matrix multiplication. The result is split and copied
  into independent tensors. Packed weights consume extra memory per signature.
- An evaluation Conv1d/2d/3d followed by a matching BatchNorm with running
  statistics folds into one convolution when it has no other consumer.

Use FX-traceable stateless modules without hooks, input mutation or data-dependent
Python branches. These transformations use PyTorch operations. Copy costs can
outweigh savings. The two verification inputs cannot guarantee equivalence
for every input. Rebuild the handle after changing parameters or buffers.
See [the synthetic test](../examples/diagnose_smoke.py) for both patterns.

### GPU verification

Run `python examples/diagnose_smoke.py --cuda --compile` with 1.4 installed.
The same script also runs against 1.3 with fusion disabled. These measurements
used a Quadro RTX 8000 and PyTorch 2.8.0+cu126. Each entry is the median warm
forward time in microseconds over 25 synchronized trials for a synthetic
FP32 gated MLP with input shape (16, 512).

| Version | Eager | CUDA Graph | Parallel linear fusion | Compile | Total setup |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.3.0 | 221.69 | 129.77 | unavailable | 329.65 | 10.49 s |
| 1.4.0 | 168.02 | 115.23 | 216.41 | 266.18 | 2.84 s |

Both runs selected CUDA Graphs. The 1.4 run also verified convolution folding
for correctness. Setup includes preparing, verifying and timing the candidates.
Compare backends within each row. The runs used separate processes with a shared
cache directory. These results do not measure end-to-end language model throughput.

## Start with a memory budget

```python
import quantgran as qg

path = "./checkpoint"
plan = qg.plan_runtime(path, memory_budget="24GiB", prompt_tokens=512, device="cuda")
print(plan["estimated_bytes"], plan["fits"])

if plan["fits"]:
    try:
        with qg.optimize(path, memory_budget="24GiB", prompt_tokens=512,
                         device="cuda", destination="./packed") as handle:
            print(handle.generate("Explain quantization."))
            print(handle.report["selections"])
    except (qg.BudgetError, qg.DeviceMemoryError) as exc:
        print(f"Recheck memory or shorten the prompt. {exc}")
```

Use a fresh destination. To reuse the result, pass `"./packed"` as the first
argument and omit `destination`. Planning reads headers. Generation requires
a compatible device and the text example requires a tokenizer. The memory
estimate includes headroom and can still be low. See the [measured results](validation.md)
and [optimizer options](optimizer.md).

## Stable imports and results

Since 1.1.0, [`enhance`](enhance.md) returns an inference-only `EnhancedModel`
with a callable forward pass, `report()` and `close()`. The 1.2.0 options add
dynamic input signatures and an opt-in disk cache. Backend choices and timing
details depend on hardware and workload.

Import functions from `quantgran`. Named report types and the `Session`
protocol live in [quantgran.types](../quantgran/types.py). Reports are
ordinary dictionaries. A required key keeps its meaning, units and type.
Code should tolerate additional fields. Treat returned reports as read-only.

| Entry points | Result and behavior |
| --- | --- |
| `plan_model`, `analyze_model` | A `ModelReport` dictionary with `.show()`. Planning covers the whole checkpoint. Analysis adds measurements for the selected matrices. |
| `plan_runtime` | A `RuntimePlan` including `fits`, `estimated_bytes`, `payload_budget_bytes`, `kv_cache_bytes`, `workspace_bytes` and `headroom_bytes`. A budget below the estimate returns a plan with `fits=False`. |
| `plan_mixed`, `export_mixed` | A `MixedPlan` with `payload_bytes`, `checkpoint_bytes`, `counts` and per-projection `rows`. The optional progress callback receives a stage string, completed count and total. |
| `load_mixed`, `restore_mixed` | An eval-mode PyTorch module, or the integer number of reconstructed payload bytes written to a new directory, respectively. |
| `optimize` | An `OptimizedModel` handle with `path`, `report`, `generate`, `generate_batch`, `session` and `close`. Obtain it through the factory. Its constructor is internal. |
| `inference_options`, `inference_session`, `qwen_inference` | `InferenceOptions` lists candidates. The two session functions are aliases and return a context manager that yields a `Session`. |
| `empirical_fisher`, `layer_sensitivity` | A parameter-name mapping of FP32 diagonals matching weight shapes, or a list of `SensitivityRow` with KL, MSE and position count. Supplying a Fisher diagonal adds `fisher_score`. |
| `measure_throughput`, `window_perplexity` | `ThroughputReport` separates median prefill milliseconds and cached decode tokens per second. `PerplexityReport` records position count, mean negative log likelihood and perplexity. |
| `pack_weight`, `PackedWeight` | A single packed projection with `save`, `load` and `dequantize`. The effective reconstructed tensor uses FP32. |

The existing analysis helpers also keep their top-level names and calling
conventions. These include `matrices`, `DEFAULT_PATTERN`, `analyze`, `inspect_matrix`,
`simulate`, `minimum_bits`, `inspect_codebook`, `optimal_codebook`, `simulate_codebook`,
`summarize_codebooks`, `compare_models`, `compare_projections`, `read_packed_linear`,
`profile_routing`, `recommend`, `load_benchmark` and `recommend_hardware`.
See the [guide](guide.md) for examples. The [signature baseline](../tests/api_v1.py)
records parameter names, position and defaults.

### Report details

- `ModelReport` contains `model`, `model_type`, `revision`, `checkpoint_bytes`,
  `retained_bytes`, `projection_count`, `projection_weights`, `components`,
  `budget_bytes`, `highest_fitting_bits` and `storage`. Each storage entry
  includes `bits`, `bytes` and `fits`, which is `None` without a budget.
  Analysis adds `device`, `analyzed_bytes`, `matrices`, `weights` and `rows`.
  Each row has `name`, `shape`, `tensor` and `g64` diagnostics. A requested
  error threshold adds `minimum_bits_g64`, which can be `None`.
- `OptimizationReport` contains `runtime`, `objective`, `reused`, `counts`
  and `selections`. After the first request for a prompt length, look up its
  string key in `selections` for `backend` and `measurements`. A validation
  run also returns `quality`. Its `accuracy_loss` is source minus packed
  next-token accuracy in absolute fractions. A value of 0.01 means one
  percentage point. Per-backend measurement details may evolve.
- Model storage scans accept GB or GiB strings. Runtime and mixed budgets
  also accept positive integer bytes. Mixed precision uses a tensor payload
  budget. Runtime planning includes generation overhead.

### Generation and lifetime

`handle.generate(str)` returns new text. `handle.generate(torch.Tensor)`
returns just the new `torch.long` IDs shaped `[1, new_tokens]`. Inputs are
one unpadded sequence of IDs shaped `[1, length]`. Generation is greedy
and continues for the requested token count through EOS.

`handle.generate_batch` accepts a sequence of strings, a sequence of
unpadded `[1, length]` long tensors, or a single unpadded `[batch, length]`
long tensor. It returns an ordered list of strings or independent
`[1, generated_length]` long tensors. Set `batch_size` on `optimize` to
reserve capacity. Per-row limits and explicit EOS handling are described
in the [batch guide](optimizer.md#generate-a-batch).

For repeated requests, enter `with handle.session(prompt) as (session, ids)`.
The session exposes `backend`, `measurements`, `generate(ids)` and
`stream(ids)`. Reuse the original shape, dtype and device. Each streamed
tensor has shape `[1, 1]` and owns its storage. Finish or close the iterator
before reusing the session. Only one session may be active per handle.
Exiting the handle closes it and cleans up temporary exports. Calling
`close()` again is safe. Permanent exports remain on disk.

## Exceptions

Catch classes rather than comparing message text. Import these from
`quantgran` or `quantgran.errors`. All inherit `QuantGranError`.
The more specific validation errors also inherit `InvalidInputError`.

| Error | Standard base | Typical action |
| --- | --- | --- |
| `InvalidInputError` | `ValueError` | Correct an invalid option, device or token shape. |
| `CheckpointError` | `ValueError` | Check config, manifest version, tensor metadata and shards. |
| `BudgetError` | `ValueError` | Revisit the requested tensor or runtime budget. |
| `QualityError` | `ValueError` | Review the held-out accuracy loss before exporting. |
| `DeviceMemoryError` | `MemoryError` | The free GPU memory check failed. Reduce the workload or free device memory. |
| `SessionError` | `RuntimeError` | End a conflicting stream or open a new session. |

Python argument errors, filesystem errors including `FileExistsError`,
missing dependencies, user callbacks and underlying runtime errors can
propagate directly. A PyTorch allocation failure can still raise its native
out-of-memory error. Handle these separately when appropriate.

## Experimental features

Use `from quantgran import experimental` to access `qwen_nf4_decode`,
`qwen_decode_graph`, `moe_decode` and `benchmark_moe`. Existing top-level
aliases still work. Direct kernel controls, backend-specific options and
timing details can change in minor versions. Use `backend="auto"` or
`"eager"` to avoid relying on individual kernel names. Selection can vary
with device, shape and software versions. The contract covers the session
interface. It does not promise a particular backend, speed or identical
floating-point results across machines.

## Versioning, deprecation and saved files

- **Patch releases** fix defects while preserving documented usage.
  **Minor releases** may add functions, optional keyword parameters,
  report fields and backends. Existing supported calls keep working.
- For a breaking change to a stable API, document the replacement in the
  changelog and issue a `DeprecationWarning` at the caller for at least
  one minor release. Removal waits for the next major release, at earliest
  2.0.0. Use `python -Wd` to see warnings during migration. Underscore-prefixed
  helpers, module internals, terminal formatting and development builds are
  outside this policy.
- The 1.x readers keep supporting valid `quantgran-v1` projections and
  `quantgran-mixed-v1` model exports. Format identifiers determine decoding.
  The producer's package version is informational. Unknown formats fail
  explicitly. Keep the original configuration, manifest and shards together.
  Direct inference still requires a supported decoder and compatible optional
  dependencies. Restoration recovers the quantized reconstruction.
- The [offline tests](../tests/test_api.py) check signatures, return fields,
  errors, session lifetime and saved data from 0.2.0, 0.7.0 and 0.9.0.dev0.
  Fixtures contain small synthetic tensors generated by the historical wheels.
  Each fixture includes a digest of the tensors reconstructed by its original
  reader. Preserve these fixtures when adding new ones.
