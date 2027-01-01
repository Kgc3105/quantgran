# Changelog

## 2.0.1

- Require Python 3.11 or newer. Python 3.10 users must upgrade their
  environment to receive this maintenance release. Version 2.0.0 remains
  available for reproducing earlier experiments.
- Raise minimum versions to PyTorch 2.13.0, filelock 4.3.0 and setuptools
  84.1.0. Require Transformers 5.25.0, Accelerate 1.15.0 and PyArrow
  26.0.1 where the corresponding extras use them. These changes address
  advisory matches in earlier dependency versions.
- Pin CI and publishing actions to reviewed commits and check the installed
  dependencies before publishing. The Python API and inference code are
  unchanged. Earlier CUDA measurements apply to their recorded environments.

## 2.0.0

- Load a checkpoint or an existing decoder with [`quantgran.load`](docs/inference.md),
  generate or stream text, and inspect the selected plan with `summary()`.
  The text API supports one unpadded greedy request at a time on CPU or CUDA.
- Choose weight and KV cache precision together under a serving memory budget.
  Reuse measured plans with device profiles and optionally reject candidates
  that exceed validation limits for next-token accuracy or perplexity.
- Keep the 1.x analysis and optimization APIs. Use
  `python -m examples.explain_quantgran` from the source tree for a CPU walkthrough.
- The runtime matches RC6 apart from the version. See the
  [quality and GPU results](docs/quality-rc6.md) for the tested configurations,
  including long prompts that exceeded the budget or missed the retrieval target.

## 2.0.0rc6

- Add optional `max_perplexity_increase` to `load`. Report the baseline,
  candidate and rejected attempts on the same teacher-forced targets.
  Preserve both quality limits during memory recovery.
- Add opt-in `weights="int4_mse"` and `pack_weight(..., "uniform",
  refine_scales=True)`. Refine each group scale during packing while
  keeping the existing uniform codes, scale layout and decode kernels.
- Add a [paired quality experiment](docs/inference.md#comparing-weight-and-cache-quality)
  that separates cache and weight effects and uses disjoint validation windows.
- Record [CPU and CUDA results](docs/quality-rc6.md) and add
  `python -m examples.explain_quantgran` for an offline walkthrough.

## 2.0.0rc5

- Increase the unchunked grouped-attention workspace estimate on pre-Ampere
  CUDA devices. Check measured allocation during budgeted generation even
  when using a saved or reference-only path. A plan rejected for exceeding
  its budget cannot be retried unchanged through the reference backend.
- Verify zero growth in sampled live CUDA memory over five reloads on the
  Quadro RTX 8000. Record the [RC5 recheck and earlier model results](docs/stability.md)
  with their memory, retrieval and quality limitations.

## 2.0.0rc4

- Reuse the decode side stream per device and thread so serial graph sessions
  avoid acquiring a new workspace on each reload. Save memory samples even
  if a growth threshold fails.
- Align grouped-query head expansion in the CPU cache-layout regression test
  with its attention stand-in while retaining the FP16 error tolerances.

## 2.0.0rc3

- Add a pinned PyTorch and Transformers combination to CI alongside the
  base installation and current inference extras. Document the test scope
  and troubleshooting steps.

## 2.0.0rc2

- Add repeated load, cancellation and memory checks, offline quality probes
  and a long-context GPU benchmark using the public generation API.

## 2.0.0rc1

- Retry eligible lower-memory plans during placement and before streaming.
  Keep explicit formats and quality constraints. Never replay partial output.

The 1.15 through 1.19 milestones are combined in this release.

- Select original, INT8 or INT4 decoder projections and original, K8/V8 or
  K8/V4 caches under a serving budget. Plan causal prompt chunks when supported.
- Optionally benchmark joint configurations and check held-out next-token
  accuracy. Reports distinguish memory estimates and measured trials.
- Add `load` and `TextModel` for local and Hub safetensors, QuantGran mixed
  exports and loaded models. Generate text or token IDs and stream tokens.
- Persist device-specific choices in optional JSON profiles and provide an
  offline verification command. Preserve the existing 1.x entry points.

## 1.14.0

- Combine the 1.13 and 1.14 milestones. Pass a loaded eval decoder to
  `optimize` for greedy generation, streaming and fixed-shape sessions.
- Add `detect_hardware`, a memory check before tuning, and a balanced
  policy with a 5% median latency threshold. Checkpoint paths continue
  to require a memory budget. No precision changes are automatic.

## 1.12.0

- Add an offline prefill and decode profiler with separate timing and memory
  measurements, component timings and optional CUDA event details.
- Add opt-in chunked prefill to K8/V4 sessions for dense full-attention
  Qwen2, Qwen3 and Llama decoders. Default inference is unchanged.

## 1.11.0

- Add `pack_int4_model` for independent four-bit decoder projections,
  single-token Triton dispatch and compressed KV sessions.
- Add a four-way benchmark for sustained generation, long prompts,
  conditional perplexity and multiple-choice accuracy.

## 1.10.0

- Extend direct K8/V4 decoding to dense Qwen3 and Qwen3.5 text models.
  Preserve Qwen3.5 linear attention state and account for its storage separately.
- Compare the packed decoder with eager and CUDA Graph FP16 controls across
  multiple model families using cached checkpoints and a tiny Llama control.

## 1.9.2

- Add opt-in direct K8/V4 attention with a fused ring update, split softmax,
  CUDA Graph replay and measured block selection for FP16 Qwen2 and Llama.
- Include a reproducible benchmark with profiler counts and matched FP16 controls.

## 1.8.0

- Pack full-attention keys and values independently at four or eight bits and retain recent tokens.
- Calibrate layer widths from prompt states. Add optional Triton expansion, streaming
  and an offline generation benchmark with teacher-forced quality comparisons.

## 1.7.0

- Add opt-in Triton and Triton plus CUDA Graph pipelines with verified eager fallback.
- Fuse gated activations, residual RMSNorm, masked softmax, rotary Q/K, top-k routing
  and packed linear inference with tile autotuning.

## 1.6.0

- Add in-memory precision planning for standard Linear layers using example activations.
- Compare packed weights and reduced floating-point computation against the original model.

## 1.5.0

- Add a callable inference planner with composed FX, compilation and CUDA Graph candidates.
- Filter by memory and output quality, then rank by latency, throughput or memory.

## 1.4.0

- Add opt-in FX fusion for parallel linear projections and Conv–BatchNorm pairs.
- Include a checkpoint-free diagnosis and backend comparison example.

## 1.3.0

- Profile operator self times and synchronized inference latency with `diagnose`.
- Compare opt-in full-graph PyTorch compilation against eager and CUDA Graph replay.

## 1.2.0

- Opt into exact-shape specialization with bounded least-recently-used eviction.
- Save automatic tuning choices in a JSON directory. Recapture, verify and remeasure graph hits.
- Add a synthetic inference check with forced GPU replay, changing batches and cache reuse.

## 1.1.0

- Add [enhance](docs/enhance.md) for stateless PyTorch inference with fixed shapes, CUDA Graph replay, output verification and measured eager fallback.

## 1.0.0

- Establish the [stable Python API for 1.x](docs/api.md), including typed reports, documented exceptions and compatibility with earlier saved formats.
- Plan memory, select mixed precision and benchmark compatible inference backends with [`plan_runtime` and `optimize`](docs/optimizer.md).
- Generate variable-length batches and stream tokens from reusable inference sessions.
- The runtime implementation matches 1.0.0rc2. The [GPU benchmarks](docs/validation.md#warm-gpu-requests) were collected with that candidate on one Quadro RTX 8000. Results on other GPUs remain unverified.

## 1.0.0rc2

- Add `optimize(..., batch_size=...)` and `generate_batch` with variable prompt lengths, per-row limits and optional EOS IDs.
- Accept repeated prompts in the optimizer CLI and test six tiny packed decoder families offline.
- Add `python -m quantgran.gpu_check --run` for synthetic NF4 checks on visible GPUs.
  [Seven CUDA targets compiled offline](benchmarks/cuda-compile-rc2.json) and [all four runtime checks passed on a Quadro RTX 8000](benchmarks/cuda-runtime-rc2.json). Runtime verification on a second GPU remains open.
- Add a [Qwen3.5-4B benchmark](docs/validation.md#warm-gpu-requests) with reproducible prompt IDs, setup time and warm latency for eager FP16, eager NF4, QuantGran NF4 and llama.cpp F16 GGUF.

## 1.0.0rc1

- Define the [Python API for 1.x](docs/api.md), including report fields, deprecation rules and saved-file compatibility.
- Ship inline types, typed reports and a session protocol. Check a typed client against the installed wheel.
- Introduce domain exceptions with compatible Python base classes. Show concise errors in the optimizer CLI.
- Expose direct CUDA controls through `quantgran.experimental` while retaining existing imports.
- Test reconstructed tensors against historical 0.2.0 projections, 0.7.0 dense exports and 0.9.0.dev0 routed exports.

- Add `plan_runtime` for weights, KV cache, hybrid state, workspace and allocator headroom.
- Add `optimize` and `quantgran-optimize` for automatic precision assignment, validation and inference.
- Compare eligible kernels under a GPU memory target. Allow a reusable CPU cache of expanded projection weights.
- Add reproducible held-out scoring and CPU engine comparisons.
- Record [the 24 GiB target check](docs/validation.md) on Qwen3-30B-A3B. The planner estimated 22.27 GiB and observed peak reservation reached 22.50 GiB. Allow additional headroom.

## 0.9 development milestone

- Group routed prompt tokens on the GPU and optionally cache unpacked attention weights for packed Qwen3 and Qwen3.5 MoE decoders.
- Add full-model CUDA Graph replay for supported Qwen3-MoE decoders. Automatic selection checks predictions and compares warm request times on the user's GPU.
- Stream owned token tensors from an inference session. Cancel a stream by closing its iterator.
- Add [reproducible speed and BF16 checks](docs/moe-speed.md) for Qwen3-30B-A3B and an offline report. Preserve the original benchmark input separately from the documentation.

## 0.8.0

- Add [full-model MoE benchmarking](docs/moe-benchmark.md) with cached generation, peak CUDA allocations, and teacher-forced next-token comparisons.
- Add an offline CPU smoke test and a reproducible Qwen3-30B-A3B run. The [full-model report](benchmarks/qwen30-moe.html) shows 3.54–3.56× faster cached decoding than eager execution of the same packed weights on a Quadro RTX 8000.
- Report progress while measuring and encoding large checkpoints. Render trial timings, warm request latency and prediction comparisons in an offline HTML report.

## 0.7.0

This GitHub release includes the 0.4 through 0.6 development milestones below.

### Routing-aware allocation and grouped MoE decoding

- Use observed expert counts to prioritize mixed-precision upgrades under a fixed budget.
- Add opt-in `moe_decode` for single-token top-eight Qwen3 and Qwen3.5 expert layers with FP16 compute and mixed formats.
- Add `load_mixed(..., compute_dtype=torch.float16)`, preserving FP32 scales and codebooks.
- Record [synthetic expert timings](docs/moe-decode.md) with eager and CUDA Graph baselines and [offline allocation checks](docs/moe.md#allocate-precision-using-observed-traffic).

### 0.6 milestone — expert analysis

- Add MoE header plans and selective expert scans for Qwen2-MoE, Qwen3-MoE, Qwen3.5-MoE and Mixtral.
- Pack routed and shared expert projections individually while retaining router precision and preserving the original layout on restoration.
- Add eager text inference and `profile_routing` for per-layer expert counts and top-k overlap against a reference.

### 0.5 milestone — mixed-precision export

- Measure and automatically allocate NF4, uniform INT4, INT8 and original precision per projection under a byte budget, a relative MSE limit or both.
- Add `quantgran-mixed` for packed safetensors export and reconstruction of standard dense checkpoints.
- Add `load_mixed` for eager text inference with packed weights and reproducible CPU checks for five decoder families.

### 0.4 milestone — decoder and GPU compatibility

- Extend header planning and matrix analysis to dense Llama, Mistral, Qwen2 and Qwen3 checkpoints.
- Add `inference_options` and `inference_session`, with eager fallback and experimental CUDA Graph replay for Llama and Mistral.
- Add shared Llama 3 8B and Mistral 7B NF4 projection kernels, a compiler diagnostic and offline examples.

## 0.3.0

- Add experimental Qwen3-14B NF4 projection and RMSNorm kernels, full-attention graph replay and a paired benchmark.
- Add `qwen_inference` for fixed-length greedy requests. Automatic selection measures warm prefill and generation on the current device and rejects inaccurate candidates.
- Fuse the single-token convolution, DeltaNet recurrence, gated activation and normalization on Qwen3.5-4B NF4. The optional block RMSNorm kernel also applies during prefill.
- Include paired measurements against the 0.2.0 projection kernels and an example for checking automatic selection.

## 0.2.0

- Plan storage for five dense Qwen3.5 sizes using safetensors headers.
- Scan selected decoder layers, MLP, linear attention or full attention from local checkpoints or pinned Hugging Face revisions.
- Compare storage limits with measured reconstruction error. Report coverage and retained weights separately.
- Include Qwen3.5-4B CPU samples and a small, offline Transformers integration check.
- Add experimental single-token NF4 MLP and attention projection kernels for Qwen3.5-4B. Compile for the current supported GPU and benchmark against stock bitsandbytes.
- Extend experimental CUDA graph replay to unpadded Qwen3.5 text prompts and check cache reuse between requests.

## 0.1.0

First release prepared for public distribution.

- Scan local safetensors on CPU and compare per-tensor and grouped INT4 error, outliers, zero fractions and learned quantization grids.
- Screen candidate bit widths against a relative squared error limit. Try the scanner with `quantgran --demo`.
- Measure projection sensitivity, estimate diagonal empirical Fisher information and compare selected uniform, NF4, GPTQ and AWQ interventions.
- Evaluate loaded models and recommend measured formats under memory, throughput and quality constraints.
- Generate offline HTML and JSON reports. Reproduce the bundled CPU and GPU examples from the source distribution.
- Provide opt-in experimental NF4 kernels and CUDA graph replay for the supported Qwen configuration.
