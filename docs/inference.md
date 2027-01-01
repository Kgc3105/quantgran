# Text inference with QuantGran 2.0

Use Python 3.11 or newer and a compatible PyTorch 2.13.0 or newer build.
Install with `python -m pip install "quantgran[mixed]==2.0.1"`. To run the
examples from source, install the checkout with
`python -m pip install ".[mixed]"` and run
`python -m examples.verify_inference --device cpu` for a reproducible test
with a tiny, randomly initialized Llama and a local tokenizer. The command
writes `inference.json` and requires no pretrained weights.

## Generate a continuation

```python
import quantgran as qg

with qg.load("Qwen/Qwen2.5-1.5B", device="auto", max_context=4096,
             memory_budget="8GiB", profile_dir="./qg-profiles") as model:
    print(model.generate("The capital of France is", max_new_tokens=16))
    print(model.summary())
```

A Hub ID may download a snapshot. Set `revision` to a commit for reproducibility,
or set `local_files_only=True` to require a cached snapshot. Local directories
work offline. For ordinary checkpoints QuantGran requests safetensors and
disables remote model code. It loads text weights on the host, using FP32
for CPU and FP16 for CUDA. The budget applies to serving. The original
weights, temporary packing buffers and a converted copy can coexist during
setup. Leave sufficient host RAM. Supply a prebuilt [mixed export](mixed.md)
to avoid converting the source on each run.

You can also pass an unhooked, eval-mode Transformers decoder to `qg.load`.
The model stays on its current device. Pass `tokenizer=...` to enable text.
An unmodified model can be borrowed directly. A converted copy does not
free the original. Disk profiles require a checkpoint path or Hub ID.

### Output contract

- Pass a raw completion prompt or one unpadded `torch.long` tensor of shape
  `[1, T]`. To use chat formatting, call the tokenizer's chat template first.
- `generate` returns just the continuation as a string or a tensor, matching the
  input type. Text decoding skips special tokens. Token output includes EOS.
- `stream` yields owned `[1, 1]` token tensors for either input type. Close a
  partially consumed stream before starting another request. Keep the model
  idle and unchanged while it is in use. Run one request at a time.
- Generation is greedy, stops at model EOS and defaults to 32 new tokens.
  Use `stop_on_eos=False` for fixed lengths. Prompt plus requested output
  must fit `max_context`, which defaults to the smaller of 4096 and the
  model's configured capacity.
- `summary()` returns a detached JSON-compatible snapshot. `close()` releases
  the handle's references and is safe to repeat. Context exit calls it.

```python
from contextlib import closing
import quantgran as qg

with qg.load("./checkpoint", local_files_only=True) as model:
    with closing(model.stream("Write a haiku", max_new_tokens=32)) as tokens:
        for token in tokens:
            print(token.item())
```

## Plan precision and workspace

| Setting | Choices | Scope |
| --- | --- | --- |
| weights | auto, original, int8, int4, int4_mse | Uniform symmetric groupwise projection packing, FP32 scales per 64 weights |
| kv_cache | auto, original, k8v8, k8v4 | Older full-attention keys and values, FP32 scales per head and token |
| recent_tokens | positive integer, default 64 | Newest keys and values stay in compute precision |
| prefill | auto, full or a positive chunk size | Causal prompt chunks on eligible full-attention SDPA models |
| objective | balanced, throughput, memory | Preference among feasible plans |

Dense Llama, Qwen2, Qwen3 and Qwen3.5 text support weight conversion when
the ordinary decoder projection input widths are divisible by 64. Embeddings,
biases and the language head stay in compute precision. Chunking supports
Llama, Qwen2 and Qwen3 full attention. Qwen3.5 recurrent layers retain their
state. For Mistral and supported MoE families use original weights or a
QuantGran mixed export. Only Transformers full-attention DynamicLayer caches
are eligible for packing. Explicit unsupported options fail.

The planner estimates weights, retained cache, transient workspace and margin
for the requested capacity. Its attention workspace includes a conservative
score matrix. Estimated totals are planning targets, not hard allocator limits.
GPU free memory is checked again before execution. Choose both `weights="original"`
and `kv_cache="original"` on a floating-point source to disable compression.

### Memory recovery

If CUDA runs out of memory during placement, loading tries the remaining eligible
weight formats. Before the first token, a request can retry on the reference
backend and then try a smaller eligible plan. Explicit precision and chunk
settings remain fixed. The handle retains a CPU copy of validation IDs until
close and repeats validation before changing a guarded plan. Weights are
rebuilt from the original local checkpoint or a live borrowed decoder.
Keep that source available and unchanged. Check `summary()["recoveries"]`
and `summary()["plan"]` after a retry. A recovered plan stays active.

When tokens have already been delivered the stream raises `DeviceMemoryError`
without repeating the prefix. A failed weight replacement can leave the handle
closed. Reload with a smaller context or release other GPU allocations.
Host loading, input placement and conversion also need free memory. A memory
target cannot prevent every system or allocator failure.

For budgeted CUDA requests, QuantGran resets peak allocation counters for
execution and checks them before delivering each token. The optional
`execution_peak_allocated_bytes` report field is a process-level device
counter. Avoid other allocations on the device during measurement. A
measured budget overrun before the first token requires a smaller eligible
plan or raises `BudgetError`. After partial output the stream stops.

Without calibration the balanced policy prefers higher weight precision,
then higher cache precision, then larger prompt chunks. Throughput prioritizes
full prefill where possible. Memory chooses the lowest estimated total and
skips graph tuning. Auto can select lossy formats. No accuracy guarantee is
implied by fitting a memory budget.

## Measure a joint choice

```python
from transformers import AutoTokenizer
import quantgran as qg

folder = "./checkpoint"
tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
probe = tokenizer("Explain attention in detail. " * 32, return_tensors="pt").input_ids
with qg.load(folder, max_context=2048, objective="throughput",
             tune_prompt=probe, profile_dir="./qg-profiles", repeats=3) as model:
    print(model.summary()["trials"])
    print(model.generate("Why does attention use a mask?", max_new_tokens=64))
```

Use representative token IDs with room for eight output tokens. Include
enough prompt tokens to exceed the recent window when comparing KV formats.
Tuning tries up to nine weight/cache pairs, each with its preferred feasible
chunk size. It measures warm prompt processing plus eight greedy output tokens.
Throughput chooses the fastest passing median. Balanced keeps the first
precision-preferred plan within 5% of the best time. Memory benchmarks only
the first passing plan. Tuning can be expensive and excludes packing, setup,
tokenization, EOS checking and graph capture. Generation independently checks
backends for the request shape, using up to eight tokens. A backend choice
can change with input shape. CPU uses the reference implementation.

### Quality limits

Pass `validation=[ids1, ids2, ...]` with independent held-out sequences and
`max_accuracy_loss=0.01` for an absolute next-token accuracy loss limit of
one percentage point. Each sample must contain 2 through `max_context` IDs.
For compressed KV each sample needs at least `recent_tokens + 3` IDs. The
check uses the last up to 32 teacher-forced predictions per sample and compares
total correct predictions to the source model. File inputs use a host reference
and the candidate runs on the target device. The measurement includes numerical
differences between devices. Supplying validation pins generation to the
checked reference backend and reruns quality checks on every load. Already
packed exports lack an original reference and cannot use this option.
Inspect `summary()["validation"]`. This measures the supplied data only.

Use `max_perplexity_increase=0.05` for a relative 5% limit. You may pass
either limit or both. With both, a plan must pass both. For each target,
the decoder consumes the true prefix. Perplexity is the exponential of
the mean negative log probability of the true next token, pooling all
scored tokens. For example, if the source scores 20, the limit allows 21.
The score can worsen while the most likely token stays the same.

```python
from pathlib import Path
from transformers import AutoTokenizer
import quantgran as qg

tokenizer = AutoTokenizer.from_pretrained("./checkpoint", local_files_only=True)
# Use representative held-out text. Do not reuse it to report test scores.
text = Path("validation.txt").read_text(encoding="utf-8")
ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).input_ids
if ids.shape[1] < 67:
    raise ValueError("Supply more validation text for the 64-token recent window")
with qg.load("./checkpoint", max_context=1024, objective="memory",
             weights="auto", kv_cache="k8v4", prefill="full",
             validation=[ids], max_perplexity_increase=.05) as model:
    report = model.summary()
    print(report["plan"]["weights"])
    print(report["validation"]["baseline_perplexity"])
    print(report["validation"]["candidate_perplexity"])
    print(report["validation"]["attempts"])
```

The memory policy tries the cheapest feasible plan first. In this example,
the cache stays K8/V4, so even the original weights may fail. A quality
failure raises `QualityError` if no allowed candidate passes. The guard
runs on load and on any retry that changes the plan. It costs additional
forward passes and uses the reference backend for generation. Check new
samples separately before deploying. No limit applies unless requested.

### Comparing weight and cache quality

Explicit `weights="int4_mse"` tests smaller symmetric ranges and two
least-squares scale updates per group. A trial replaces the previous
codes and scale only if it reduces squared weight error. It uses the
existing uniform INT4 representation, with the same payload as `int4`.
This adds work during conversion. It can improve reconstruction while
worsening a model metric. The default automatic search still compares
the original, INT8 and standard INT4 weight formats. For one projection
use `qg.pack_weight(weight, "uniform", refine_scales=True)`.

Prepare `data.gz` following the [stability instructions](stability.md#gpu-and-quality-evaluation).
Run the following in a checkout with the mixed extra and a dense checkpoint.

```sh
python -m examples.quality_review --checkpoint ./checkpoint --data data.gz --device cpu --output quality.json
```

For pinned Qwen2.5-1.5B use `--hub ./hf_home/hub` instead of the checkpoint
and `--device cuda` for NVIDIA. Add `--choices` for the two letter probes.
The script keeps the original model resident to compare plans on one device.
The first six rows isolate weight and cache effects. The seventh tries
automatic weights with K8/V4 and a 5% validation limit. It uses the final 32
targets of each of two 289-token windows at offsets 4096 and 4608. All
reported test scores use separate windows at 0, 512, 1024 and 1536. A
passing validation result does not guarantee the same limit on the test set.

### Profiles and hardware

Set `profile_dir` to a dedicated writable cache folder. JSON records store a
selection and a fingerprint, never prompts, tokens, models or executable
code. Fingerprints include model path and file metadata, hardware, software,
policy and shape. Calibration reuse is by prompt **length**. Use separate
directories for different workload distributions. Delete the records to
retune. Loading still converts the selected weights. `plan_reused` covers
joint tuning and `profile_reused` covers backend selection. Reused accelerated
backends still undergo a comparison against the reference. Treat the profile
directory as local trusted state.

Run the same verification on each GPU, saving a separate report per device.

```sh
python -m examples.verify_inference --device cuda:0 --output gpu0.json
python -m examples.verify_inference --device cuda:1 --output gpu1.json
python -m examples.verify_inference --device cuda:0 --checkpoint ./checkpoint --output pretrained.json
```

The verification example expects a dense checkpoint with the input widths,
SDPA layout and capacity needed for the Llama/Qwen2/Qwen3 tests. It checks
agreement among token, text and streaming output for each configuration.
Use held-out data separately to assess compression quality. GPU results on one
device do not establish support or performance on a different GPU.

## Verification on the Quadro RTX 8000

The [Qwen2.5-1.5B report](../benchmarks/inference-qwen-rtx8000.json)
and [random Llama report](../benchmarks/inference-tiny-rtx8000.json)
record a 2.0 development wheel before the disk cache for joint decisions
was added. The reports include the wheel digest. The Qwen checkpoint was
`Qwen/Qwen2.5-1.5B` at `8faed761d45a263340a0528343f099c05c9a4323`.
Both models passed agreement checks across text, tensor and streamed output
for each of the four tested policies.

The table shows three of the nine Qwen joint trials. Each trial used the
same synthetic IDs 0 to 95 and eight new tokens, with a 16-token recent
window. Values are the median of two warm requests and the peak PyTorch
allocation for the selected backend. The separately tokenized text check
used 278 input tokens.

| Weight and cache | Backend | Warm request | Peak allocated |
| --- | --- | ---: | ---: |
| FP16 and FP16 | stock graph | 91.28 ms | 3.00 GiB |
| FP16 and K8/V4 | KV graph | 102.12 ms | 3.00 GiB |
| INT4 and K8/V4 | KV graph | 118.00 ms | 1.31 GiB |

The throughput policy chose the first row. These are short warm requests
on one GPU. They exclude setup and tokenization and do not measure task accuracy.
