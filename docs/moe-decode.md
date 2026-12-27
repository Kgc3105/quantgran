# Grouped expert decoding on NVIDIA GPUs

QuantGran can run eight selected experts together during single-token decode.
In a synthetic CUDA Graph test on a Quadro RTX 8000, the NF4 path took
58.27 µs for width 512 and 78.87 µs for width 768. Batched FP16 took
120.18 µs and 162.40 µs. The test covers one routed MLP. Full-model
generation also pays for routing, attention, shared experts, the vocabulary
projection and other operations.

## Use with a packed checkpoint

Start from a [QuantGran mixed export](mixed.md). Install CUDA-enabled PyTorch
and the `mixed` extra. Use a single NVIDIA GPU with compute capability 7.5 or
higher and an NVRTC installation that supports its architecture. Run
`python -m quantgran.gpu_check` to check compilation.

```python
import torch
from transformers import AutoTokenizer
from quantgran import inference_session, load_mixed, moe_decode

model = load_mixed("./packed", device="cuda", compute_dtype=torch.float16)
tokenizer = AutoTokenizer.from_pretrained("./checkpoint", local_files_only=True)
prompt = tokenizer("Explain sparse routing in one sentence.", return_tensors="pt").input_ids
prompt = prompt.to(model.get_input_embeddings().weight.device)

with moe_decode(model) as stats:
    with inference_session(model, prompt, new_tokens=32) as session:
        new_ids = session.generate(prompt)
    print(stats)
print(tokenizer.decode(new_ids[0], skip_special_tokens=True))
```

- Supported text decoders have model type `qwen3_moe` or `qwen3_5_moe_text`,
  hidden size 2048, top-k 8 and bias-free SiLU experts of width 512 or 768.
  These include the expert dimensions of Qwen3.5-35B-A3B and Qwen3-30B-A3B.
  See [full-model Qwen3-30B-A3B measurements](moe-benchmark.md#recorded-run).
  The Qwen3.5-35B-A3B results here cover synthetic expert layers only.
- Each projection can independently use QuantGran NF4, uniform INT4, INT8 or
  FP16. The packed formats use group size 64 and FP32 scales. Loading with
  FP16 compute can change the output of BF16 or FP32 checkpoints. Check
  logits and task metrics on held-out prompts before deployment.
- Setup compares two sampled routes per layer against the packed PyTorch
  implementation. Relative L2 error above 0.005 or nonfinite error aborts
  setup. This checks the kernel against the same weights. It cannot assess
  accuracy against the original model.
- The session remains eager. The context replaces just the routed experts.
  Multi-token prefill and calls on a different stream take the reference
  path. Inspect `grouped_calls`, `fallback_calls`, `layers` and
  `max_relative_l2`. The counters exclude setup and count Python dispatches,
  so replaying a captured graph does not increment them.
- Use an idle model in evaluation mode. Keep all tensors on the same device,
  with their storage and weights unchanged throughout the context. It keeps
  device pointers for each projection and restores the original forwards
  on exit. Keep any captured expert graph and its replays inside the context.
  For grouped prefill, attention caching and Qwen3-MoE full-model decode
  replay use [the new session backends](moe-speed.md) on one GPU.

## Reproduce the layer measurements

Run from the source checkout after installing the `gpu` extra. Each command
writes a new JSON file. No model download is involved.

```sh
python -m examples.moe_kernels --graphs --output graphs.json
python -m examples.moe_kernels --output eager.json
```

Both runs used a Quadro RTX 8000, PyTorch 2.8.0+cu126, bitsandbytes 0.50.2
and seed 703. Each case uses one token, 16 synthetic experts and four fixed
routes selecting eight experts each. The mixed case cycles NF4, uniform
INT4, INT8 and FP16 across expert and projection indices. Each timing is
the median of six CUDA event trials, with 40 calls per trial and rotating
method order. Setup, compilation, weight preparation and capture are excluded.

### CUDA Graph replay

The FP16 baseline pre-stacks the decoded weights in route order before timing
and uses two batched matrix multiplications. It pays no weight gathering cost.
The grouped path reads device expert IDs, runs fused gate and up projections
with SiLU, applies down projections, then combines the outputs in FP32.
Both methods use CUDA Graph replay. A separate check changes the input,
IDs and routing weights in place and replays the same grouped graph.

| Expert width | Weights | FP16 batched, µs | Grouped, µs | FP16 time / grouped time |
| ---: | --- | ---: | ---: | ---: |
| 512 | NF4 | 120.18 | 58.27 | 2.06× |
| 512 | Mixed | 120.23 | 69.51 | 1.73× |
| 768 | NF4 | 162.40 | 78.87 | 2.06× |
| 768 | Mixed | 162.40 | 97.05 | 1.67× |

[Graph trials and environment](../benchmarks/moe-graphs.json). Maximum grouped
relative L2 over the measured routes and route swaps was 0.000893 against
the packed reference.

### Eager calls

The eager FP16 and bitsandbytes baselines loop over preselected experts in
Python. The timings include dispatch overhead. The larger ratios here describe
the cost of those loops and should stay separate from the graph comparison.

| Expert width | Weights | FP16 loop, µs | bitsandbytes NF4 loop, µs | Grouped, µs |
| ---: | --- | ---: | ---: | ---: |
| 512 | NF4 | 543.70 | 1796.43 | 79.77 |
| 512 | Mixed | 534.41 | — | 78.74 |
| 768 | NF4 | 535.56 | 1783.78 | 82.21 |
| 768 | Mixed | 532.49 | — | 99.40 |

[Eager trials and environment](../benchmarks/moe-kernels.json). Each case
recorded 248 grouped calls including warmup and validation. The benchmark
fails on any fallback. Run both tests on your own GPU before extrapolating
to another hardware generation.
