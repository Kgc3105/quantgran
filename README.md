# QuantGran

QuantGran runs single-request text inference and analyzes LLM quantization.
Choose a memory target, measure compatible precision and cache settings,
and inspect the selected plan in Python.

## Get started

Install QuantGran 2.0.1 for text inference with Python 3.11 or newer.
For CUDA, first install a compatible PyTorch 2.13.0 or newer build.
Use a fresh environment when upgrading from Python 3.10.

```sh
python -m pip install "quantgran[mixed]==2.0.1"
```

The [inference guide](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/inference.md) covers local safetensors, Hugging Face
IDs, mixed exports, streaming, calibration and per-device profiles.

```python
import quantgran as qg

with qg.load("Qwen/Qwen2.5-1.5B", device="auto", max_context=4096,
             memory_budget="8GiB", objective="balanced") as model:
    print(model.generate("The capital of France is", max_new_tokens=16))
    print(model.summary()["plan"])
```

Model IDs may download weights. For an offline analysis demo, run
`python -m quantgran --demo --html report.html`. From the source checkout,
run `python -m examples.verify_inference` for an offline CPU inference check
with a random model. Automatic precision can be
lossy. Use held-out validation to check accuracy. The memory budget covers
estimated serving costs and excludes loading and conversion.

To limit the relative increase in validation perplexity, pass
`validation=[ids]` and `max_perplexity_increase=0.05` to `qg.load`.
The [quality example](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/inference.md#quality-limits) shows how to
prepare the IDs, check rejected candidates and combine this with
a next-token accuracy limit. Guarded inference uses the reference backend.

Run `python -m examples.explain_quantgran` from this checkout for a short
offline CPU demonstration of grouping, scale refinement, layer sensitivity,
plan selection and streaming. See the [RC6 quality and GPU results](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/quality-rc6.md)
for the corresponding checks on pretrained models.

See [stability checks and troubleshooting](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/stability.md) for the
RC5 reload and memory checks. The [five-model GPU results](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/stability.md#gpu-timings-on-rc2)
show which earlier runs fit their memory targets and how prompt length
affected first-token latency and decode speed.

## Existing APIs

For an already loaded text decoder, use the [unified inference API](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/unified.md).
Pass one unpadded sequence of token IDs on the model device.

```python
import quantgran as qg

with qg.optimize(model.eval(), objective="balanced") as engine:
    new_ids = engine.generate(input_ids, max_new_tokens=32)
    print(engine.summary())
```

The engine inspects the current device and measures eligible CUDA backends
on first use. It leaves the weights and cache precision unchanged. Checkpoint
paths passed to `optimize` still require an explicit memory budget.

For a local PyTorch model, [plan a verified inference pipeline](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/planner.md)
from an example input with `qg.plan(model.eval(), x)` (1.5+). Install the
checkout with `python -m pip install .` for these features.
Version 1.6 adds [automatic layer precision](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/planner.md#automatic-precision-in-16)
with an explicit output error limit and a checkpoint-free planner example.
Version 1.7 adds [optional Triton pipelines](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/triton.md)
for NVIDIA GPUs. The default installation still works without Triton.
Version 1.8 adds [INT4 and INT8 KV caches](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/kv.md) for eager generation
with independent key and value settings and a high-precision recent window.
The 1.9.2 build adds [direct K8/V4 attention](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/kv.md#direct-attention)
for fixed-shape FP16 Qwen2 and Llama generation on NVIDIA GPUs.
The 1.10.0 build extends this path to dense Qwen3 and Qwen3.5 text
decoders. See the [cross-model benchmark](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/kv-families.md).
Version 1.11.0 adds [INT4 model weights with K8/V4 cache](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/joint-kv.md)
for dense Qwen and Llama text decoders.
Version 1.12.0 adds [prefill profiling and optional prompt chunks](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/prefill.md).

For the development checkout, install with `python -m pip install .` and see
[inference diagnosis and backend selection](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/api.md#diagnosis-and-selection).
Run `python examples/diagnose_smoke.py` after installation to try 1.4 projection
fusion and convolution folding. Add `--cuda --compile` on a GPU with a compiler.

Use [`qg.enhance()`](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/enhance.md)
to compare eager inference with CUDA Graph replay on a stateless PyTorch module.
Dynamic mode keeps a bounded number of exact input shapes. The optional disk
cache saves backend decisions between runs. The [GPU example](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/enhance.md#measured-gpu-example)
includes setup costs and warm measurements on a synthetic MLP.

Use Python 3.11 or newer. QuantGran also includes
[variable-length batches](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/optimizer.md#generate-a-batch),
[typed Python API and compatibility policy](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/api.md),
[automatic optimization](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/optimizer.md),
[MoE inference and streaming](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/moe-speed.md),
[full-model MoE benchmarking](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/moe-benchmark.md),
[GPU compatibility checks](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/compatibility.md) and [automatic mixed-precision export](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/mixed.md).

Install or upgrade to the latest stable release and run the offline demo.

```sh
python -m pip install --upgrade quantgran
python -m quantgran --demo --max-relative-mse 0.01 --json scan.json --html scan.html
```

For a local source checkout, run `python -m pip install .` from the repository root.

The demo runs on CPU without downloading a model. Open `scan.html` in a browser or read `scan.json` in a notebook.

If PowerShell cannot find a command, use `python -m quantgran`, `python -m quantgran.compare_cli` or `python -m quantgran.hardware_cli` with the same arguments.

The demo tests two matrices. The regular one first meets the error limit at 4 bits. The matrix with an outlier passes at 2 bits because the single large weight dominates the denominator. Check the fraction of weights rounded to zero alongside the error score.

See the [Qwen3.5-4B GPU benchmark](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/validation.md#warm-gpu-requests) for warm request latency, one-time setup cost and a comparison with llama.cpp using F16 GGUF.

### Run a model under a memory budget

Run `python -m pip install "quantgran[mixed]"` and supply a local floating-point
checkpoint or an existing QuantGran export. The first command estimates the
weights, KV cache, workspace and allocator headroom. The second selects
precision per projection, runs inference and saves a reusable mixed export.

```sh
python -m quantgran.optimize_cli ./checkpoint --device cuda --memory-budget 24GiB --plan
python -m quantgran.optimize_cli ./checkpoint --device cuda --memory-budget 24GiB --prompt "Explain sparsity." --destination ./packed --json metrics.json
```

The estimate is a planning target. Use [the optimizer guide](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/optimizer.md)
for validation data, accuracy limits and backend selection.

To generate several responses at once, reserve batch capacity when planning.
The batch path uses eager decoding with a KV cache and accepts different
prompt lengths and output limits.

```python
import quantgran as qg

with qg.optimize("./packed", memory_budget="24GiB", batch_size=2,
                 prompt_tokens=128, new_tokens=32) as model:
    answers = model.generate_batch(["What is NF4?", "Explain how a KV cache works."],
                                   new_tokens=[16, 32])
    print(answers)
```

### Inspect one expert in a large MoE model

Plan storage from headers first. Then scan one routed expert using byte ranges.
The second command reads 6 MiB of weights on the [tested revision](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/moe.md).

```sh
python -m quantgran --model Qwen/Qwen3.5-35B-A3B --plan --html plan.html
python -m quantgran --model Qwen/Qwen3.5-35B-A3B --layers 0 --experts 7 --html expert.html
```

QuantGran supports Qwen2-MoE, Qwen3-MoE, Qwen3.5-MoE and Mixtral. Use
`profile_routing` to count expert selections and compare routing before and after quantization.
Pass the profile to [mixed-precision allocation](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/moe.md#allocate-precision-using-observed-traffic)
to prioritize frequently used projections within a fixed byte budget.

On one Quadro RTX 8000, [Qwen3-30B-A3B graph replay](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/moe-speed.md#measured-results)
reached **63.91 tokens/s** after a 64-token prompt and **54.14 tokens/s**
after a 512-token prompt. The [0.8 grouped path](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/moe-benchmark.md)
reached 5.84 and 5.82 tokens/s in the same run. Both used the same 18 GiB
mixed export. The faster path used up to 19.86 GiB of allocated tensors
and 22.37 GiB of reserved memory. These are warm batch-one measurements.
See the [offline report](https://github.com/Kgc3105/quantgran/blob/v2.0.1/benchmarks/qwen30-speed.html) for prefill, setup
and the BF16 quality comparison. Try `python -m examples.moe_quality --smoke`
on CPU after installing the `mixed` extra.

### Choose a precision for each projection

Use a supported local checkpoint with a tensor budget or a relative weight error limit.
QuantGran measures NF4, uniform INT4, INT8 and the original precision, then
writes a packed model to a new directory.

```sh
python -m quantgran.mixed_cli plan ./checkpoint --memory-budget 6GiB --json plan.json
python -m quantgran.mixed_cli export ./checkpoint ./packed --memory-budget 6GiB
python -m quantgran.mixed_cli restore ./packed ./reconstructed
```

For direct packed inference, install `python -m pip install "quantgran[mixed]"` and use
`quantgran.load_mixed("./packed")`. The [export guide](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/mixed.md) describes
storage accounting, format compatibility and validation.

### Plan Qwen3.5 weight storage

QuantGran supports dense Qwen3.5 checkpoints. Start with headers only.

```sh
python -m quantgran --model Qwen/Qwen3.5-4B --plan --memory-budget 4GB --html plan.html
```

For the 4B checkpoint, grouping 64 inputs with a 16-bit scale and storing each text projection weight in 4 bits would require **4.078 GB (3.798 GiB)** across all stored tensors. That includes untouched vision, prediction, embedding and other weights. Allow additional runtime memory.

To measure weight error, read only layer 0's linear attention and layer 3's full attention. This example transfers about 158 MB. Omitting both filters reads every selected text projection, about 7.14 GB on the 4B model.

```python
from quantgran import analyze_model

report = analyze_model("Qwen/Qwen3.5-4B", layers=[0, 3],
                       components=["linear_attn", "self_attn"],
                       memory_budget="4GB", max_relative_mse=0.01)
report.show()
```

For offline use, substitute a complete checkpoint directory for the model ID. See `docs/qwen35.md` for measured results and scope.

### Scan local weights

```sh
quantgran ./checkpoint --max-relative-mse 0.01 --html layers.html --json layers.json
```

Pass one safetensors file or a directory of shards from one checkpoint. The scanner selects dense floating-point matrices under numbered transformer blocks and groups 64 consecutive inputs per row. Input widths must be divisible by 64. Use `--pattern` to select other names and `--codebook` to fit a learned grid.

### Use Python

```python
import torch
from quantgran import inspect_matrix, minimum_bits

weight = torch.linspace(-1, 1, 256).reshape(2, 128)
stats = inspect_matrix(weight)
print(stats["g64"]["zero_fraction"])
print(minimum_bits(weight, max_relative_mse=0.01))  # 4
```

`minimum_bits` tests integer widths from 2 through 8 by default. It returns the smallest width meeting your relative squared weight error limit, or `None` if none passes. Check held-out predictions before choosing a deployment format.

## Choose a workflow

| Goal | Tool | Dependencies |
| --- | --- | --- |
| Compare tensor and group scales, outliers and learned grids | `quantgran`, `analyze` | Base |
| Measure changes in predictions and estimate diagonal Fisher information | `layer_sensitivity`, `empirical_fisher` | Base and a loaded model |
| Compare uniform INT4, NF4, GPTQ and AWQ on selected projections | `quantgran-compare` | `compare` extra for local Transformers models |
| Compare loaded models, measure throughput and score text | `compare_models`, `measure_throughput`, `window_perplexity` | Base and loaded models |
| Select a measured format under memory, throughput and KL limits | `quantgran-hardware` | Base and benchmark JSON |
| Plan, export and restore a packed model | `quantgran-mixed` | Base, `mixed` extra for direct inference |
| Inspect candidate backends on the current device | `inference_options`, `inference_session` | Supported eval-mode text decoder |
| Experiment with Qwen2.5-1.5B, Qwen3-14B and Qwen3.5-4B text NF4 decode | `qwen_nf4_decode`, `qwen_decode_graph` | `gpu` extra and supported NVIDIA hardware |
| Select a backend for repeated Qwen requests | [`qwen_inference`](https://github.com/Kgc3105/quantgran/blob/v0.3.0/docs/qwen35.md#automatic-selection) | PyTorch and Transformers, `gpu` extra for fused NF4 |

Install extras with `python -m pip install "quantgran[compare,nf4]"` or `python -m pip install "quantgran[gpu]"`. The projection comparison measures interventions on selected matrices.

## Experimental NF4 inference

QuantGran can time eligible backends on a loaded Qwen text model and reuse the fastest one that passes its numerical checks. Supply one unpadded prompt on the model's device. The session returns only new token IDs and generates a fixed number of tokens.

```python
from quantgran import qwen_inference

with qwen_inference(model, prompt_ids, new_tokens=33) as session:
    print(session.backend)
    new_ids = session.generate(prompt_ids)
```

On one Quadro RTX 8000, the fused kernels reached **117.99 tokens/s** on [Qwen3.5-4B](https://github.com/Kgc3105/quantgran/blob/v0.3.0/docs/qwen35.md#paired-benchmark) and **41.39 tokens/s** on [Qwen3-14B](https://github.com/Kgc3105/quantgran/blob/v0.3.0/docs/qwen14.md#measured-decode-throughput). Stock NF4 reached 62.68 and 29.98 tokens/s respectively. These batch-one medians use CUDA Graphs, 64-token prompts and 32 cached steps. They exclude setup and prefill. Automatic tuning took 35–39 seconds on the 4B model, so reuse the session for prompts of the same length.

## Reproduce a recommendation

The source archive includes measured FP16 and NF4 runs for Qwen2.5-1.5B, Pythia-1.4B and Phi-2 on one Quadro RTX 8000. Run this from the source directory without a GPU.

```sh
quantgran-hardware benchmarks/gpu --max-gib 2 --min-tokens-s 30 --max-kl 0.10 --html hardware.html
```

These limits select NF4 for Pythia and Phi. Neither measured Qwen configuration meets all three requirements. Use your own measurements for deployment decisions.

See the [user guide](https://github.com/Kgc3105/quantgran/blob/v2.0.1/docs/guide.md) for formulas, API examples, hardware requirements and benchmark commands. The wheel contains the library, CUDA source, report template and five command-line tools. Tests, examples and [benchmark data](https://github.com/Kgc3105/quantgran/tree/v2.0.1/benchmarks) ship in the source distribution.

## License

QuantGran is licensed under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0). Model checkpoints and datasets used in the examples have their own terms and are distributed separately.
