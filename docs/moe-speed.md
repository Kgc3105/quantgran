# MoE inference and streaming

Use the 0.9 development checkout and a local [mixed export](mixed.md). The fastest
path tested here targets repeated, fixed-size text requests. Setup includes
kernel checks and graph capture. Keep the session open to reuse that work.

## Measured results

The [offline report](../benchmarks/qwen30-speed.html) and [raw timings](../benchmarks/qwen30-speed.json)
cover the full Qwen3-30B-A3B decoder with 48 routed layers on a Quadro RTX 8000.
QuantGran 0.9.0.dev0 ran with PyTorch 2.8.0+cu126 and Transformers 5.18.0.
Every row used the same 18 GiB export with 17,188 NF4 and 1,436 INT8 projections.

| Prompt | Path | Prefill | Decode tok/s | Warm request | Peak allocated |
| ---: | --- | ---: | ---: | ---: | ---: |
| 64 | 0.8 grouped decode | 4,229.54 ms | 5.84 | 6,969.48 ms | 18.10 GiB |
| 64 | Grouped prefill | 184.33 ms | 5.86 | 2,913.38 ms | 18.10 GiB |
| 64 | Add attention cache | 105.70 ms | 15.16 | 1,161.19 ms | 19.78 GiB |
| 64 | Add graph replay | 104.90 ms | **63.91** | **355.35 ms** | 19.78 GiB |
| 512 | 0.8 grouped decode | 6,134.38 ms | 5.82 | 8,881.20 ms | 18.25 GiB |
| 512 | Grouped prefill | 404.06 ms | 5.86 | 3,136.14 ms | 18.25 GiB |
| 512 | Add attention cache | 345.81 ms | 15.06 | 1,406.66 ms | 19.93 GiB |
| 512 | Add graph replay | 302.25 ms | **54.14** | **597.78 ms** | 19.86 GiB |

Graph setup took 2.90 and 3.90 seconds respectively. During the graph trials
PyTorch reserved up to 22.37 GiB. Allow extra headroom for setup, drivers
and other processes. For memory-constrained workloads the grouped prefill
path alone cut prompt time sharply with little change in peak allocation.

All paths matched packed eager top predictions at 32 of 32 scored cached
positions. Graph mean forward KL was 0.00146 and 0.00134 for the two prompts.
The separate automatic session selected `moe_graph` and its streamed tokens
matched generation. A synthetic check mixing all four projection formats
measured relative L2 errors below 0.0008 at both expert widths.

The [BF16 comparison](../benchmarks/qwen30-quality.json) used a separate
teacher-forced forward on one 512-position window of the same document.

| Path | Perplexity | Mean KL from BF16 | Next-token hits |
| --- | ---: | ---: | ---: |
| Source BF16 on CPU | 10.581 | 0 | 251/512 |
| Packed eager on GPU | 10.989 | 0.02777 | 250/512 |
| Packed grouped prefill on GPU | 10.947 | 0.02741 | 249/512 |

These numbers measure one model, one GPU and short prompts. The speed ratios
compare QuantGran paths with identical packed weights. There is no external
serving-engine baseline here. The BF16 check is too small to establish
task accuracy or distinguish the two packed paths reliably.

## Run a packed model

Install CUDA-enabled PyTorch and run `python -m pip install ".[mixed]"`. Check
NVRTC with `python -m quantgran.gpu_check`. This example assumes a packed
Qwen3-MoE directory with tokenizer files.

```python
from contextlib import closing
import torch
from transformers import AutoTokenizer
from quantgran import inference_options, inference_session, load_mixed

folder = "./packed-30b"
model = load_mixed(folder, device="cuda:0", compute_dtype=torch.float16)
tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
prompt = tok("What does a router do in a sparse model?", return_tensors="pt").input_ids.cuda(0)
print(inference_options(model, prompt, new_tokens=17))

with inference_session(model, prompt, new_tokens=17) as session:
    print(session.backend, session.measurements)
    with closing(session.stream(prompt)) as tokens:
        for token in tokens:
            print(token.item(), flush=True)
    generated = session.generate(prompt)
print(tok.decode(generated[0], skip_special_tokens=True))
```

The example makes two requests to demonstrate both interfaces. Each streamed
token is an owned `[1, 1]` tensor. Reading it on the CPU synchronizes the GPU.
Use `generate` for timing. It returns all new IDs together in shape
`[1, new_tokens]`. Generation is greedy and continues through EOS. To end early,
break out of the loop inside `closing`. Finish or close the iterator before
starting another request. Reuse the original shape, device and long dtype,
with one unpadded sequence. Keep the model idle and unchanged during the session.

## Choose a backend

| Backend | Prompt processing | Cached steps | Additional weight memory |
| --- | --- | --- | --- |
| `eager` | Packed PyTorch | Packed PyTorch | None |
| `moe` | Grouped experts | Grouped experts | Small pointer tables |
| `moe_cached` | Grouped experts | Grouped experts | Attention projections expanded once to FP16 |
| `moe_graph` | Same as `moe_cached` | Full decoder step replayed on a CUDA Graph | Same attention cache, plus graph and static KV storage |

Automatic selection times whole requests after warming each eligible path.
The eager model supplies the first token and up to 32 continuation predictions.
Candidates must match the first token, keep mean forward KL at or below 0.005,
match at least 95% of the next predictions and pass a cache reset check.
Inspect `session.measurements` for errors and raw trial times. Startup can be
expensive on a large model. Once validated for your workload, pass an explicit
`backend="moe_graph"` to skip selection. Explicit modes still check sampled
expert outputs at startup but skip the full-model comparison.

- Grouping requires NVIDIA compute capability 7.5 or higher, one CUDA device,
  FP16 compute, eight selected SiLU experts, hidden size 2048, intermediate
  width 512 or 768 and at most 256 experts per layer. The eligible model
  types are `qwen3_moe` and `qwen3_5_moe_text`. CPU and other unsupported
  configurations use eager execution under automatic selection.
- Prompt kernels handle 2–2048 tokens. Longer prompts fall back to the packed
  PyTorch experts for prefill. The one-token kernel handles cached steps.
  For manual control use `moe_decode(model, prefill=True, cache_attention=True)`.
  Calling `moe_decode(model)` alone retains [the 0.8 behavior](moe-decode.md).
- Graph replay requires Qwen3-MoE, full attention, SDPA or eager attention,
  disabled router logits, 2–2048 prompt tokens and at least two generated tokens.
  The graph covers one cached decoder step. Expert choices stay on the device
  and can change every step. Prefill runs outside the graph. The session
  restores the packed forwards and discards its cache on exit.
- Repeated requests can give different speed and quality results for other
  prompts, architectures, drivers and hardware. Test representative inputs
  before choosing a backend.

## Reproduce the experiment

The CPU smoke test exercises BF16 loading, packed inference and static cache
reuse on a tiny random Qwen3-MoE model. It needs no network or GPU.

```sh
python -m examples.moe_quality --smoke
```

For the full comparison, follow the [0.8 setup](moe-benchmark.md) to create the
packed export from the pinned Qwen3-30B-A3B source. Keep both directories.
Allow at least 22 GiB free on CUDA device 0 and enough host memory for loading
and scoring. Use fresh output filenames.

```sh
python -m examples.moe_speed --packed ./packed-30b --output speed.json
python -m examples.moe_quality --source ./Qwen3-30B-A3B --packed ./packed-30b --output quality.json
python -m examples.moe_speed_report speed.json --quality quality.json --output report.html
```

The report can also render speed alone. Each path uses the same packed tensors
and [fixed text](../benchmarks/moe-input.txt) as the 0.8 comparison. The two
disjoint spans supply prompts of 64 and 512 tokens. Prefill predicts the first
token, then 16 greedy cached steps follow. One warmup precedes three timed
trials per path. Request latency is the median of the three complete requests,
including prefill. CUDA synchronization separates the phases. Setup and
loading are excluded. Peak allocation measures PyTorch tensors during the
timing pass. Driver allocations and reserved memory can raise total GPU use.

The prediction check uses fixed text continuations for 16 steps at each
prompt length. It compares each path to eager inference with identical packed
weights. A separate five-token request checks automatic selection and verifies
that streaming reproduces generation after a different prompt.

The quality command memory-maps the source BF16 tensors on CPU and checks
the first 512 next-token predictions of the text against two FP16-compute
packed forwards on GPU. It uses the original routing weights and separate
expert projections. The comparison includes changes of device and arithmetic.
It covers one short text window and omits cached graph replay. Use
`--text corpus.txt --positions 1024` for a different sample and review task
metrics on a wider evaluation set before deployment.
