# QuantGran 2.0 release checks

QuantGran 2.0.1 keeps the 2.0.0 runtime and raises dependency requirements.
The recorded RC6 GPU results used older dependencies. Verify the new stack
on your own GPU before relying on the earlier timings.
It targets one unpadded sequence on one CPU or CUDA device.
The [API guide](inference.md) describes supported
formats, devices, calibration and the lifetime of a stream.

For the latest evaluation see [RC6 quality and GPU results](quality-rc6.md).
The following tables preserve the earlier measurements.

**RC5 passed the targeted checks on one Quadro RTX 8000.** The longer
timings and quality probes come from earlier builds. The
[benchmark data](../benchmarks/stability-review.json) identifies each build,
the tested CUDA wheel hashes and the model revisions. All GPU results below
used PyTorch 2.8.0+cu126 and Transformers 5.18.0 on compute capability 7.5.

## Reproduce without model downloads

Use a fresh environment from the checkout with Python 3.11 through 3.13.
Install a compatible PyTorch build before the extras.

```sh
python -m pip install ".[mixed]"
python -m pip check
python -m unittest discover -s tests -v
python -m examples.verify_inference --device cpu --output cpu.json
python -m examples.stability --device cpu --requests 1000 --output stress.json
```

The CPU job uses a random two-layer Llama, checks the same five prompt
lengths repeatedly and compares generated IDs to an initial reference for
each length. Every seventh iteration also starts and closes a stream after
one token. After warm-up it samples live Python tensor counts ten times.
Each of five fresh loads must release the model on close. On CUDA the test
also samples live and reserved allocator bytes. It fails on an increase
above four live tensors or 1 MiB of live CUDA allocations between first
and last samples. Reserved memory can remain high due to allocator caching.
These checks detect retained objects and growth in this workload. They do
not measure every native allocation or prove leak freedom for other models.

The [RC1 CPU run](../benchmarks/stability-cpu-rc1.json) kept 41 live Python
tensors at all eleven request samples. The workload included 1,000 complete
generations, 143 cancellations and five fresh loads. The GPU-only tests
in the CPU suite are separate from the CPU stress result.

## RC5 stability checks

Each row used a fresh process running the same stress script. The first
phase ran 1,000 complete INT4 and K8/V4 requests plus 143 cancelled streams.
The second phase loaded and closed the original-precision decoder five times.
Growth is the change in live allocated bytes from first to last sample
within each phase.

| CUDA wheel | Request growth | Reload growth | 1 MiB limit |
| --- | ---: | ---: | --- |
| RC2 | 0 MiB | 65 MiB | Failed |
| RC4 | 0 MiB | 0 MiB | Passed |
| RC5 | 0 MiB | 0 MiB | Passed |

Starting in RC4, serial captures on the same thread and device reuse a CUDA
side stream. After each RC5 close the live allocation was **16.25 MiB**.
It stayed constant. RC5 also passed the CPU stress run. The separate CUDA
test on a random Llama matched streamed IDs, generated IDs and decoded text
for four settings. Reopening the saved throughput plan preserved the output
IDs. The four CUDA unit tests ran on RC2. These checks cover serial usage
on the tested device.

CI tests the installed wheel outside the checkout. The three jobs exercise
the base package on Python 3.13, PyTorch 2.13.0 and Transformers 5.25.0 on
3.11, and the GPU and benchmark extras on 3.12 using CPU tests. CI also checks
distribution metadata, dependencies, public type annotations and the
offline examples. This matrix samples the dependency range.

## GPU and quality evaluation

Use a CUDA environment with Triton and the mixed extra. Repeat the offline
commands with `--device cuda` in a separate process per device. Preserve
the reports with the wheel hash and device metadata. The RTX 8000 results
in the [API guide](inference.md) cover short requests on one GPU family.
They cannot predict the output or speed on another device.

For the longer benchmark, first prepare the pinned joint data using the
[dataset instructions](joint-kv.md#reproduce). Obtain
[HellaSwag validation](https://huggingface.co/datasets/Rowan/hellaswag/tree/218ec52e09a7e7462a5400043bb9a69a41d06b76/data)
as `hellaswag-validation.parquet`. The helper checks SHA-256 for both
inputs. It requires PyArrow only during preparation. Keep raw data local.

```sh
python -c "from pathlib import Path as P; from examples.stability_gpu import prepare; prepare(P('joint.json.gz'), P('hellaswag-validation.parquet'), P('data.gz'))"
python -m examples.stability_gpu --hub ./hf_home/hub --data data.gz --models qwen2 tiny qwen35 qwen3 --output results.json
```

Add `moe` to the model list and `--packed ./packed-model` for a previously
exported Qwen3-30B-A3B. Snapshots are resolved by the revision pins in
`examples/joint_kv.py`. Inspect the `errors` array and `within_budget` fields
even when the run finishes. Missing models and memory rejections are recorded
separately. The benchmark writes a checkpoint after each stage.

- Timing uses the public streaming API with a 512-token prompt and up to
  1,024 outputs, then up to 8K, 16K and 32K input tokens and 256 outputs.
  Prompts are clipped to model capacity. The MoE workload is capped at 8K
  input and 256 output. First-token time includes backend selection.
  Subsequent token rate excludes the first token. The reported peak is
  PyTorch live allocated bytes during the measured request. Tuning can
  reset allocation counters. The estimate excludes model loading.
- Retrieval checks whether the first 16 generated tokens contain one fixed
  four-digit value inserted mid-prompt. Treat it as a smoke test only.
- Qwen2.5-1.5B quality uses the reference implementation of the selected
  plan for teacher forcing. Four WikiText-2 windows yield 128 targets.
  ARC-Easy and HellaSwag use up to 32 items each with two fixed demonstrations
  and next-token answer-letter ranking. This HellaSwag probe is different
  from ranking complete endings by likelihood. Compare matched indices
  and report counts. A separate public greedy call records 32 output IDs.
  These small probes do not establish accuracy equivalence.

## GPU timings on RC2

Of 15 timed requests, 14 stayed within the measured target and 13 retrieved
the number. A separate 32K Qwen3.5-4B request raised `BudgetError` before
timing. Each row is one run. Use the first-token column as well as decode
speed when estimating end-to-end latency.

| Model | Input | Output | First token (s) | Decode (tokens/s) | Peak / target (GiB) | Retrieval | Backend |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Qwen2.5-1.5B | 512 | 1,024 | 5.37 | 114.30 | 1.33 / 12 | hit | `kv_graph` |
| Qwen2.5-1.5B | 8,192 | 256 | 17.40 | 77.20 | 1.54 / 12 | hit | `kv_graph` |
| Qwen2.5-1.5B | 16,384 | 256 | 41.34 | 55.07 | 1.75 / 12 | hit | `kv_graph` |
| Qwen2.5-1.5B | 32,768 | 256 | 122.78 | 35.16 | 2.20 / 12 | hit | `kv_graph` |
| TinyLlama-1.1B-Chat | 512 | 1,024 | 9.38 | 161.62 | 1.07 / 8 | hit | `kv_graph` |
| TinyLlama-1.1B-Chat | 1,792 | 256 | 8.73 | 152.83 | 1.95 / 8 | hit | `kv_graph` |
| Qwen3.5-4B | 512 | 1,024 | 17.99 | 46.13 | 3.55 / 40 | hit | `kv_graph` |
| Qwen3.5-4B | 8,192 | 256 | 73.66 | 36.11 | 13.61 / 40 | miss | `kv_graph` |
| Qwen3.5-4B | 16,384 | 256 | 52.37 | 11.82 | **42.29 / 40** | miss | `reference` |
| Qwen3-14B | 512 | 1,024 | 17.44 | 18.24 | 10.41 / 24 | hit | `kv_graph` |
| Qwen3-14B | 8,192 | 256 | 98.31 | 13.04 | 11.08 / 24 | hit | `kv_graph` |
| Qwen3-14B | 16,384 | 256 | 241.59 | 9.94 | 11.79 / 24 | hit | `kv_graph` |
| Qwen3-14B | 32,768 | 256 | 667.61 | 6.72 | 13.48 / 24 | hit | `kv_graph` |
| Qwen3-30B-A3B | 512 | 256 | 48.82 | 1.59 | 19.88 / 40 | hit | `reference` |
| Qwen3-30B-A3B | 8,192 | 256 | 293.64 | 8.50 | 39.47 / 40 | hit | `moe_cached` |

Dense models used INT4 weights and K8/V4 cache. Qwen2.5 and Qwen3 used
2,048-token prefill chunks above 4K. Both MoE rows used a single loaded
mixed-precision export with an 8,448-token capacity and original KV cache.
The MoE backend changed between requests, so these two rows cannot isolate
the effect of prompt length. The 8K request left just 0.53 GiB below target.

### Qwen3.5 memory and retrieval

RC2 missed the number at 8K and 16K. At 16K the reference fallback exceeded
the 40 GiB target. RC5 accounts for three FP32 attention matrices on unchunked
pre-Ampere grouped attention and blocks a retry of the same over-budget plan.
On the actual checkpoint, RC5 estimated 55.11 GiB and raised `BudgetError`
for 16,384 input plus 256 output tokens before generation. The fix prevents
this overrun. It does not establish 16K support within 40 GiB or resolve
retrieval misses. Choose a shorter context and validate on your own prompts.
Peak checks during generation cannot enforce a hard CUDA quota.

## Quality observations during review

Both tests used the same 128 continuation targets per model and the same
32 examples per task in each precision pair. The 1.5B GPU run used RC2 and
the 0.5B CPU run used RC3. This is a comparison within each model.

| Model | Weights and KV | WikiText perplexity | Next token correct | ARC-Easy | HellaSwag letter probe |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B | FP16 | 13.87 | 64/128 | 27/32 | 13/32 |
| Qwen2.5-1.5B | INT4 and K8/V4 | 17.57 | 57/128 | 28/32 | 14/32 |
| Qwen2.5-0.5B-Instruct | FP32 | 21.85 | 57/128 | 22/32 | 14/32 |
| Qwen2.5-0.5B-Instruct | INT4 and K8/V4 | 27.24 | 52/128 | 22/32 | 11/32 |

Perplexity rose by 26.6% and 24.7% respectively. The 32-token greedy outputs
matched at 11 positions on the 1.5B model and 12 on the 0.5B model. These
sequences can diverge after a single changed token. Small differences on the
multiple-choice probes do not establish preserved accuracy. To reproduce the
CPU pair, use revision `7ae557604adf67be50417f59c2c2f167def9a775` and
`examples.stability_gpu.quality` on the same windows as the GPU comparison.
For accuracy-sensitive applications start with original precision or pass
independent held-out IDs to `load` with `max_accuracy_loss`. That constraint
measures next-token accuracy and does not bound perplexity. Starting in
RC6, [max_perplexity_increase](inference.md#quality-limits) can also
limit the relative increase measured on the supplied validation IDs.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Missing Transformers or tokenizer | Install the mixed extra into the same interpreter. For a borrowed model pass its tokenizer explicitly. |
| Missing offline snapshot | Check the pinned revision, tokenizer files, config, safetensors index and shards. |
| BudgetError | Reduce max_context, allow smaller formats or increase the budget. Inspect the estimated minimum in the exception. |
| DeviceMemoryError before output | Free GPU allocations or reload with a smaller context. Inspect recoveries and the last selected plan. |
| DeviceMemoryError during streaming | Discard or retain the partial continuation deliberately. Start a fresh request when ready. |
| QualityError | Use more precision or a larger budget. Check the validation samples before changing the loss tolerance. |
| SessionError | Close an unfinished stream or reopen the model after close or a failed weight replacement. |
| Unexpected profile choice | Use a new profile directory for a different workload. Review measured trials and compare with original precision. |
| Slower compressed inference | Measure the actual prompt and output lengths. The fastest option can be original precision. |

GPU measurements cover one Quadro RTX 8000. Check the intended context
length, memory budget and quality on your device before deploying.
