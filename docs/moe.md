# Mixture-of-experts checkpoints

QuantGran development builds support Qwen2-MoE, Qwen3-MoE, Qwen3.5-MoE
and Mixtral. Use the base install for storage plans, selective scans, packing and
restoration. For direct loading and routing profiles, run
`python -m pip install ".[mixed]"` from the checkout.

## Start with a storage plan

```sh
python -m quantgran --model Qwen/Qwen3.5-35B-A3B --plan --memory-budget 24GB --html plan.html
```

The planner reads the config, shard index and headers. All experts contribute to
checkpoint storage. The top-k setting controls how many experts a token visits
per routed layer. Neither number gives the runtime VRAM requirement.

| Pinned checkpoint | Experts per layer | Selected per token | Original GB | INT4 estimate GB | Minimum mixed payload GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/tree/2508b2437e382c605eb0fc52b83f5545960f6b4a) | 256 | 8 | 71.90 | 22.52 | 23.57 |
| [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/tree/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39) | 128 | 8 | 61.06 | 17.15 | 18.09 |
| [Mixtral-8x7B-v0.1](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/tree/fc7ac94680e38d7348cfa806e51218e6273104b0) | 8 | 2 | 93.41 | 25.20 | 26.65 |

[Header results and revisions](../benchmarks/moe-plans.json) use decimal GB.
The INT4 estimate includes one 16-bit scale per 64 weights. The mixed exporter
uses FP32 scales, so its lower bound is retained bytes plus 4.5 bits per selected
weight. A per-projection error limit can raise that minimum. These are estimates
from tensor shapes and dtypes. After separating the experts, all text decoder
tensor names and shapes matched the Transformers 5.18 model layouts on the meta
device. No full-size model was exported for this table.

`report["moe"]["active_routed_weights_per_token"]` sums the weights in top-k
routed MLPs across layers for a single token. Shared experts, attention,
routing and dense layers are outside this count. Different tokens in a batch
can visit different experts.

## Read one expert

```sh
python -m quantgran --model Qwen/Qwen3.5-35B-A3B --revision 2508b2437e382c605eb0fc52b83f5545960f6b4a --layers 0 --experts 7 --html expert.html --json expert.json
```

On this revision the command read 6 MiB of weight data plus metadata.
The [recorded scan](../benchmarks/moe-expert7.json) measured grouped uniform
INT4 relative MSE of 1.183% for gate, 1.180% for up and 1.033% for down.
These values describe the three matrices of one expert. They do not measure
downstream model accuracy.

```python
from quantgran import analyze_model

scan = analyze_model("./checkpoint", layers=[0], experts=[0, 7])
scan.show()
```

Expert and layer IDs start at zero. `experts` selects only routed MLPs.
Without a layer filter it selects those IDs in every routed layer.
Use `components=["shared_expert"]` separately for shared MLPs, or
`components=["experts"]` for all routed MLPs. An unfiltered scan reads every
supported projection. Prefer local files for broad scans. Filtering the scan
never reduces the reported whole-checkpoint storage.

## Export and check routing

Follow the [mixed-precision guide](mixed.md) with a complete local checkpoint.
Every gate, up and down projection has its own candidate scores. Routers and
shared-expert gating weights retain their original precision in the export.
Restoration preserves the source tensor names and layout,
including stacked projections. Allow RAM for at least the largest restored stack
and space for the complete destination.

```python
from quantgran import load_mixed, profile_routing

packed = load_mixed("./packed")
usage = profile_routing(packed, samples)
print(usage["layers"][0])

# Optional comparison when both models fit. Use matching token and expert IDs.
comparison = profile_routing(packed, samples, reference=original)
print([row["top_k_overlap"] for row in comparison["layers"]])
```

Supply a reusable list of unpadded token ID tensors of shape `[1, length]`.
Each row counts assignments to every routed expert. Its counts sum to the
number of tokens times top-k. Overlap is the mean fraction of selected IDs
shared with the reference at each token position, ignoring their order.
The original router can pick different experts after its inputs change.
Check task quality separately. The profiler temporarily installs hooks and
records aggregate counts. Keep both models idle during the measurement.

## Allocate precision using observed traffic

Collect a profile on the original eval-mode text decoder using representative
calibration prompts. Reserve a separate set of prompts for evaluation. Use the
same checkpoint revision, tokenizer and expert order for profiling and export.

```python
import json
from pathlib import Path
from quantgran import profile_routing, plan_mixed, export_mixed

traffic = profile_routing(original, calibration_samples)
Path("traffic.json").write_text(json.dumps(traffic), encoding="utf8")
options = dict(memory_budget="24GiB", routing_profile=traffic)
plan = plan_mixed("./checkpoint", **options)
print(plan["payload_bytes"], plan["routing"])
export_mixed("./checkpoint", "./packed", **options)
```

The CLI accepts the same JSON for both `plan` and `export`.

```sh
python -m quantgran.mixed_cli plan ./checkpoint --memory-budget 24GiB --routing-profile traffic.json --json plan.json
```

The planner starts with the cheapest choice satisfying each matrix's error limit.
For each possible upgrade it multiplies the reduction in squared weight error
per extra byte by the projection's estimated use per token. A routed expert
selected `count` times has weight `(count + top_k / experts) / (tokens + 1)`.
One uniformly distributed extra token gives even unseen experts a positive
weight. Shared and dense projections have weight 1. The plan records each
`routing_weight` and the weighted total. Without a profile all weights are 1.

A profile requires a memory budget and counts for every routed layer. The
planner checks token totals, expert counts, top-k and the model type when
present. Histograms alone cannot identify a particular checkpoint or detect
a change in expert order. They measure selection frequency, ignoring the
router's mixing coefficients. Changes in workload or routing can affect quality.

Run `python -m examples.routing_allocation --json traffic-test.json` offline.
The [example results](../benchmarks/routing-allocation.json) use random tiny
models, 128 calibration tokens and 120 held-out prediction positions per model.
Both allocations used identical payload bytes within each row. KL compares the
original next-token distributions to those from each packed model.

| Random model | Payload bytes | Changed projections | Default KL | Profiled KL |
| --- | ---: | ---: | ---: | ---: |
| Qwen2-MoE | 367,104 | 11 | 0.000655 | 0.000316 |
| Qwen3-MoE | 307,200 | 3 | 0.000337 | 0.000330 |
| Qwen3.5-MoE | 373,424 | 6 | 0.000232 | 0.000155 |
| Mixtral | 446,976 | 7 | 0.000497 | 0.000223 |

These small runs exercise the allocation and evaluation APIs. Measure quality
on your own held-out data before choosing a deployment plan.

## Scope and verification

- Supported inputs are floating-point safetensors with separate Qwen projections,
  Mixtral w1/w3/w2 weights or contiguous expert stacks shaped
  `[experts, 2 * intermediate, hidden]` and `[experts, hidden, intermediate]`.
  The input dimension of each projection must be divisible by 64.
- Packed inference uses the original router and evaluates the selected expert
  projections in eager PyTorch by default. Supported Qwen layouts can use
  [grouped CUDA experts](moe-decode.md) during single-token decoding.
  All weights reside on the selected device. Full-model MoE CUDA Graph replay
  and expert offloading remain unsupported. Qwen3.5 multimodal exports load
  the text decoder only.
- Run `python -m examples.moe_smoke --json checks.json` for an offline CPU test.
  The [recorded checks](../benchmarks/moe-smoke.json) cover tiny random models,
  export and restoration, four greedy tokens per model and routing on two prompts.
  These checks establish format compatibility on those examples. Full-checkpoint
  quality, throughput and GPU memory use require separate measurements.
