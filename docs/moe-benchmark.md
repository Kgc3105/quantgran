# Full-model MoE benchmark

For the 0.9 prompt kernels and full-model CUDA Graph replay, see
[MoE inference and streaming](moe-speed.md). This page describes the 0.8 baseline.

Measure how much [grouped experts](moe-decode.md) change cached generation,
GPU memory and next-token predictions in a complete packed decoder. The
baseline runs eager PyTorch on the **same packed weights**. This comparison
isolates the kernel change. To measure the impact of quantization itself,
use a separate floating-point reference and [compare models](mixed.md).

## Start offline

Install PyTorch and run the following from the checkout.

```sh
python -m pip install ".[mixed]"
python -m examples.moe_model --smoke
```

The smoke test creates a tiny random Qwen3-MoE, exports it, loads the packed
model and checks two prompt lengths on CPU. Its timings have no bearing on
full-size GPU throughput.

## Benchmark a local Qwen3-30B-A3B checkpoint

Use the [pinned floating-point model](https://huggingface.co/Qwen/Qwen3-30B-A3B/tree/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39)
and a CUDA GPU that meets the grouped expert requirements. Allow room for the
source, an 18 GiB tensor payload plus metadata and host memory for loading the
packed state. The example checks for 22 GiB free on CUDA device 0 before
starting. Actual memory usage depends on software, sequence lengths and other
processes. Keep the GPU idle while benchmarking.

```sh
python -m quantgran.gpu_check
python -m examples.moe_model --source ./Qwen3-30B-A3B --packed ./packed-30b --output results/moe.json
python -m examples.moe_report results/moe.json --output results/moe.html
```

Open the report offline to compare decode rates, trial ranges, prefill time,
peak allocation and next-token quality. The renderer recomputes the medians,
speedup and expected expert dispatch counts before producing the report.
It also accepts JSON from `python -m examples.moe_model --smoke --output smoke.json`.

The example exports a new mixed checkpoint on the first run. Use a unique
packed directory per source revision. Later runs can reuse it after checking
the version, configuration and budget. These checks cannot identify every
change to the original tensors. Choose a new result filename for each run.

The default input is [a frozen copy](../benchmarks/moe-input.txt) of the 0.8 MoE guide. Two
disjoint spans provide 64- and 512-token prompts plus continuations. The
report records the text digest. Use `--text corpus.txt` for a more relevant
UTF-8 sample of at least 610 tokens at the default 16 steps. These short
samples are integration checks. For a quality study use many representative
held-out sequences and report the total number of prediction positions.

## Python API

```python
import torch
from quantgran import benchmark_moe, load_mixed

model = load_mixed("./packed-30b", device="cuda", compute_dtype=torch.float16)
# Each unpadded torch.long tensor has shape [1, prompt_length + steps + 1].
report = benchmark_moe(model, samples, steps=16, repeats=3)
for row in report["rows"]:
    print(row["prompt_tokens"], row["decode_speedup"])
    print(row["grouped"]["teacher_forced"])
```

- Each run uses a fresh cache. A warmup precedes the timed trials. Greedy
  generation uses the prompt alone. The rate counts cached steps per second,
  with prefill and setup timed separately. CUDA synchronization includes
  Python dispatch overhead. The benchmark resets peak memory counters on the
  device and reports PyTorch allocated and reserved peaks during timing.
- The grouped run sits between two eager runs. Decode speedup divides the
  median grouped tokens per second by the pooled median of both eager runs.
  Inspect the raw measurements for drift. Every cached step must take the
  grouped path in every routed layer. Multi-token prefill uses the original
  path. Unexpected dispatch counts fail the run.
- A separate pass feeds identical continuation tokens to each path and scores
  the next token after each cached step. The first continuation token is input
  only. Accuracy counts exact top-one matches with the text. Mean negative log
  likelihood uses natural logarithms. Forward KL and top-one agreement compare
  against the first eager run. Inspect the repeated eager results for noise.
- Set `grouped=False` for an eager-only baseline. This also works on CPU
  and other supported packed MoE families. No grouped speedup is reported.

## Recorded run

The [raw trials](../benchmarks/qwen30-moe.json) and [offline report](../benchmarks/qwen30-moe.html)
cover the full 48-layer Qwen3-30B-A3B text model on a single Quadro RTX 8000.
The run used QuantGran 0.8.0.dev0, PyTorch 2.8.0+cu126 and Transformers 5.18.0.
Both paths used the same FP16 compute and packed weights. The exporter assigned
17,188 projections to NF4 and 1,436 to INT8. The 19,326,988,288-byte payload
is 68.35% smaller than the 61,064,245,248 bytes of original tensors.

| Prompt tokens | Eager tok/s | Grouped tok/s | Decode ratio | Eager request | Grouped request | Request ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 1.58 | 5.63 | 3.56× | 14.58 s | 7.34 s | 1.99× |
| 512 | 1.57 | 5.57 | 3.54× | 16.58 s | 9.42 s | 1.76× |

Each warm request duration is the median of trial durations computed by
adding that trial's prefill time to the time for 16 cached steps. The first
and last eager runs provide six trials together. The grouped run has three.
Preparation took 31.3 minutes, and setting up the grouped kernels took 2.66 s.
Both are excluded from request times. Multi-token prefill stayed on the
reference path and took 4.47 s and 6.55 s in the two grouped runs.

| Prompt tokens | Peak grouped allocation | Peak reserved | Forward KL | Top-1 agreement | Correct on text, both paths |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 18.10 GiB | 20.69 GiB | 0.000162 | 16/16 | 6/16 |
| 512 | 18.24 GiB | 20.69 GiB | 0.000633 | 16/16 | 2/16 |

All 7,680 single-token expert calls used grouped kernels. The 480 prefill
calls used the original forwards as expected. The two eager passes agreed
exactly on the scored predictions. The grouped path chose the same most
likely token as eager at all 32 positions. This small check measures agreement
between two implementations of a packed model. It cannot establish quality
relative to the original BF16 checkpoint or speed relative to a different
inference engine. The [synthetic layer measurements](moe-decode.md#cuda-graph-replay)
use a separate batched FP16 baseline.
