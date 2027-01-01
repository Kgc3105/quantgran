# RC6 inference review

[Quality measurements](../benchmarks/quality-rc6.json) and [GPU regression](../benchmarks/regression-rc6.json)

## What a 5% limit selected

With a fixed K8/V4 cache and a 5% relative validation perplexity limit,
the memory policy rejected standard INT4 and selected INT8 on both models.
On separate test windows, the selected plan increased perplexity by
1.2% on Qwen2.5-1.5B and 2.8% on Qwen2.5-0.5B-Instruct. These results
apply to these small samples. They do not establish a bound on unseen text.

Use the [quality example](inference.md#quality-limits) to try the policy.
Guarded generation stays on the reference backend. The longer streaming
measurements below use a different, unguarded setup.

## Controlled comparisons

All seven rows used a single resident source model per device. The selector
used the last 32 targets of two 289-token WikiText-2 windows starting at
4,096 and 4,608. The test used 32 targets from each of four separate windows
starting at 0, 512, 1,024 and 1,536. Hits count correct tokens out of 128.
ARC-Easy and HellaSwag are two-shot answer-letter probes on 32 matched
items each. HellaSwag does not use full-ending likelihood here.
GiB gives the planner's weight-only estimate, excluding KV storage and workspace.
The selected row repeats the chosen format, so it is not independent evidence.
INT4 scale refinement is an explicit setting outside the automatic search.

### Qwen2.5-1.5B on Quadro RTX 8000 with FP16 source

| Configuration | PPL | Change | Hits | ARC | HellaSwag | Weights GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 13.873 | +0.00% | 64 | 27 | 13 | 2.875 |
| Original + K8/V4 | 13.963 | +0.65% | 64 | 27 | 13 | 2.875 |
| INT4 + original KV | 17.307 | +24.75% | 58 | 28 | 14 | 1.121 |
| INT4 + K8/V4 | 17.308 | +24.77% | 58 | 28 | 14 | 1.121 |
| Refined INT4 + K8/V4 | 16.300 | +17.49% | 58 | 28 | 14 | 1.121 |
| INT8 + K8/V4 | 14.040 | +1.20% | 65 | 27 | 14 | 1.731 |
| Selected INT8 + K8/V4 | 14.040 | +1.20% | 65 | 27 | 14 | 1.731 |

On the 64 validation targets, INT4 changed perplexity by +9.08% and
INT8 by -0.81%. The estimated selected weight payload fell by
39.8% versus the original source. No speed comparison was made in this test.

### Qwen2.5-0.5B-Instruct on CPU with FP32 source

| Configuration | PPL | Change | Hits | ARC | HellaSwag | Weights GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 21.848 | +0.00% | 57 | 22 | 14 | 1.840 |
| Original + K8/V4 | 22.305 | +2.09% | 58 | 22 | 14 | 1.840 |
| INT4 + original KV | 27.443 | +25.61% | 53 | 22 | 12 | 0.695 |
| INT4 + K8/V4 | 27.237 | +24.67% | 52 | 22 | 11 | 0.695 |
| Refined INT4 + K8/V4 | 28.565 | +30.74% | 57 | 20 | 7 | 0.695 |
| INT8 + K8/V4 | 22.453 | +2.77% | 57 | 22 | 14 | 0.861 |
| Selected INT8 + K8/V4 | 22.453 | +2.77% | 57 | 22 | 14 | 0.861 |

On the 64 validation targets, INT4 changed perplexity by +25.63% and
INT8 by -0.36%. The estimated selected weight payload fell by
53.2% versus the original source. No speed comparison was made in this test.

The weight-only change accounted for most of the perplexity increase in
these comparisons. Scale refinement improved INT4 on the 1.5B model and
worsened it on the 0.5B model. It accepts only improvements in local
weight reconstruction, which is a different objective.
Model size, instruction tuning, dtype and device vary together here. This
experiment cannot isolate which of them explains the difference.

## GPU regression

The streaming run used a file-loaded model per request size. The dense cases
used standard INT4 and K8/V4. The 30B MoE used a mixed export and original KV.
First-token latency includes backend selection and excludes model loading.
Subsequent decode rate excludes the first token. Peaks are PyTorch live
allocation counters which can reset during tuning. Each row is a single run.
The retrieval probe looks for one embedded number within 16 generated tokens.

| Model | Input | Output | First token (s) | Decode (tok/s) | Peak / target GiB | Retrieval | Backend |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Qwen2.5-1.5B | 512 | 1,024 | 5.33 | 113.62 | 1.21 / 12 | hit | `kv_graph` |
| Qwen2.5-1.5B | 8,192 | 256 | 17.44 | 76.72 | 1.41 / 12 | hit | `kv_graph` |
| Qwen2.5-1.5B | 16,384 | 256 | 41.35 | 55.02 | 1.60 / 12 | hit | `kv_graph` |
| Qwen2.5-1.5B | 32,768 | 256 | 122.70 | 35.20 | 2.03 / 12 | hit | `kv_graph` |
| TinyLlama-1.1B-Chat-v1.0 | 512 | 1,024 | 9.39 | 157.96 | 0.89 / 8 | hit | `kv_graph` |
| TinyLlama-1.1B-Chat-v1.0 | 1,792 | 256 | 8.84 | 150.37 | 1.76 / 8 | hit | `kv_graph` |
| Qwen3.5-4B | 512 | 1,024 | 17.83 | 45.44 | 3.33 / 40 | hit | `kv_graph` |
| Qwen3.5-4B | 8,192 | 256 | 73.83 | 35.98 | 13.38 / 40 | miss | `kv_graph` |
| Qwen3-14B | 512 | 1,024 | 17.55 | 18.26 | 10.17 / 24 | hit | `kv_graph` |
| Qwen3-14B | 8,192 | 256 | 98.10 | 13.09 | 10.83 / 24 | hit | `kv_graph` |
| Qwen3-14B | 16,384 | 256 | 241.59 | 9.94 | 11.55 / 24 | hit | `kv_graph` |
| Qwen3-14B | 32,768 | 256 | 667.86 | 6.72 | 13.23 / 24 | hit | `kv_graph` |
| Qwen3-30B-A3B | 512 | 256 | 51.76 | 1.48 | 18.25 / 40 | hit | `reference` |

13 of 13 timed requests stayed within target. 12 retrieved the number.
Treat retrieval as a smoke test. The timing run has no paired original-precision
retrieval control. The measured rate does not imply an application speedup.

- Qwen3.5-4B at 16,384 and 32,768 input tokens raised `BudgetError`.
- Qwen3-30B-A3B at 8,192 input tokens raised `BudgetError`.

All three requests targeted 40 GiB. Qwen3.5-4B also missed the 8K number
in both RC2 and RC6. Investigating that miss requires a matched source
model control. A shorter context is the tested option here.

The [RC2 MoE run](stability.md#gpu-timings-on-rc2) peaked at 39.47 GiB
at 8K, close to the 40 GiB target. RC6 uses the more conservative
pre-Ampere workspace allowance introduced in RC5. For an unchunked
8,192 + 256 request, the score workspace term alone increased by
`8 * 32 * 8448**2` bytes with 32 query heads. Adding that to the recorded
RC2 estimate of 30,311,088,384 bytes gives 48,581,476,608 bytes (45.25 GiB).
This reconstructs the planner's estimate from the pinned configuration.
It is not a measured peak. No RC6 throughput is available at this size.

The separate file-loaded 1.5B quality pair measured
13.873 PPL for the source and 17.562 for INT4 with K8/V4.
The controlled experiment above converted a resident GPU model instead.
Keep the loading and conversion paths fixed when comparing formats.

RC6 also ran 1,000 requests, 143 cancelled streams and five reloads on a
random Llama with zero first-to-last growth in live CUDA bytes for both
phases. The GPU was a Quadro RTX 8000 with PyTorch 2.8.0+cu126 and
Transformers 5.18.0. This checks serial operation on one device family.

## Reproduction

Use the [offline data preparation and model instructions](stability.md#gpu-and-quality-evaluation).
Run these from the source checkout. Preserve the full JSON locally.

~~~sh
python -m examples.quality_review --device cuda --choices --hub ./hf_home/hub --data data.gz --output quality.json
python -m examples.quality_review --device cpu --choices --checkpoint ./Qwen2.5-0.5B-Instruct --data data.gz --output cpu.json
python -m examples.stability_gpu --hub ./hf_home/hub --packed ./packed-model --data data.gz --output matrix.json
~~~

Both JSON summaries record the original tested wheel digest. Rebuilds can
change archive metadata. Verify the runtime code, data hashes and revisions
before comparing results. The CPU reference used PyTorch 2.14.1+cpu.
