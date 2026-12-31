# QuantGran 2.0 release checks

The review branch is a release candidate. It targets one unpadded sequence
on one CPU or CUDA device. The [API guide](inference.md) describes supported
formats, devices, calibration and the lifetime of a stream.

## Reproduce without model downloads

Use a fresh environment from the checkout with Python 3.10 through 3.12.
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

The RC2 GPU stress run on a Quadro RTX 8000 crossed the 1 MiB growth limit.
RC4 reuses a side stream per thread and device and records the allocation
series for both phases. Run old and new wheels in **separate Python
processes** using the same RC4 stress script for comparison. A short run
does not establish stability for other CUDA builds or concurrent use.

CI tests the installed wheel outside the checkout. The three jobs exercise
the base package on Python 3.10, PyTorch 2.8.0 and Transformers 5.18.0 on
3.11, and the current supported inference extras on 3.12. CI also checks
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

During RC2 testing, Qwen3.5-4B at 16,384 input tokens peaked at 42.3 GiB
against a 40 GiB target on the Quadro RTX 8000. The 32,768-token case
was rejected. RC5 budgets for three FP32 attention matrices on unchunked
pre-Ampere grouped attention and prevents a rejected plan from bypassing
the budget. Expect earlier rejection on this configuration. For a shorter
request reduce the planned context, or use a device with more free memory.
The limit is checked after allocations and cannot enforce a hard CUDA quota.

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

Perplexity rose by 26.6% and 24.7% respectively. Small differences on the
multiple-choice probes do not establish preserved accuracy. To reproduce the
CPU pair, use revision `7ae557604adf67be50417f59c2c2f167def9a775` and
`examples.stability_gpu.quality` on the same windows as the GPU comparison.
For accuracy-sensitive applications start with original precision or pass
independent held-out IDs to `load` with `max_accuracy_loss`. That constraint
measures next-token accuracy and does not bound perplexity.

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

Before a stable release review failed checks, unsupported configurations,
accuracy changes and the latest branch CI. Publishing is a separate step.
