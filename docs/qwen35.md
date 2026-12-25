# Qwen3.5 storage and error analysis

Install with `python -m pip install quantgran==0.2.0`. The CPU scanner needs only the base dependencies. Run modules under `examples` from the root of the matching source checkout.

## Check a budget without fetching weights

```sh
python -m quantgran --model Qwen/Qwen3.5-4B --plan --memory-budget 4GB --html plan.html --json plan.json
```

A model ID resolves to a commit SHA before reading configuration, shard index and safetensors headers. A directory uses local files without a network call. The scanner requires dense BF16, FP16 or FP32 tensors in a standard Hugging Face checkpoint. Packed, mixture-of-experts and Qwen4 checkpoints are outside this adapter's scope.

| Model | Text projections | Original GiB | Estimated grouped INT4 GiB |
| --- | ---: | ---: | ---: |
| Qwen3.5-0.8B | 186 | 1.627 | 0.946 |
| Qwen3.5-2B | 186 | 4.236 | 2.358 |
| Qwen3.5-4B | 248 | 8.680 | 3.798 |
| Qwen3.5-9B | 248 | 17.980 | 8.517 |
| Qwen3.5-27B | 496 | 51.747 | 18.438 |

[Header results and pinned revisions](../benchmarks/qwen35/plans.json) record the exact bytes. The planner charges every MLP, linear attention and full attention projection the chosen number of bits per weight plus one 16-bit scale per 64 consecutive inputs. All remaining tensors keep their stored sizes, including vision and multi-token prediction weights when present. Each stored tensor counts once. This convention includes weights a text-only runtime may omit. File headers, alignment, activations, cache, workspaces and kernel overhead are excluded.

`4GB` means 4,000,000,000 bytes. `4GiB` means 4,294,967,296 bytes. A storage fit alone cannot establish GPU capacity or throughput. The `highest_fitting_bits` value is the largest of 2 through 8 within budget. It is null with no budget or when no tested width fits. Inspect `budget_bytes` to distinguish the two.

## Read a small part of the real 4B checkpoint

```sh
python -m quantgran --model Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --layers 0 3 --components linear_attn self_attn --memory-budget 4GB --max-relative-mse 0.01 --json attention.json --html attention.html
```

Layer indices start at zero. The two filters intersect. For this revision, layer 0 uses linear attention and layer 3 uses full attention. To scan just the three layer 0 MLP matrices use `--layers 0 --components mlp`.

A public ID uses HTTPS range requests and keeps no persistent weight cache. Scans transfer the requested tensors on every invocation. Without filters the 4B scan reads about 7.14 GB. A server that ignores range requests is rejected. For repeated scans, supply a local snapshot directory. Use `device="cuda"` or `--device cuda` to run the weight calculations on an available CUDA device. The library defaults to CPU.

```python
from quantgran import plan_model, analyze_model

plan = plan_model("Qwen/Qwen3.5-4B", memory_budget="4GiB")
plan.show()
report = analyze_model(plan["model"], revision=plan["revision"],
                       layers=[0], components=["mlp"],
                       max_relative_mse=0.01, memory_budget="4GiB")
report.show()
print(report["analyzed_bytes"], report["projection_count"])
```

Both reports are dictionaries. The storage table always covers the entire checkpoint. The error rows cover only the selected projections. The width check tests symmetric grouped quantization with relative squared weight error, using the sum of squared residuals divided by original weight energy. The largest per-matrix minimum is a lower bound on a shared passing width. Errors need not decrease monotonically between adjacent quantizer grids.

## Results and reproduction

The [attention scan](../benchmarks/qwen35/attention.json) covers 78,807,040 weights. The [MLP scan](../benchmarks/qwen35/mlp.json) covers 70,778,880. All 12 sampled matrices first passed at 5 bits with a 1% limit. At 4 GB only widths up to 3 bits fit the stated storage model. No tested common width satisfies both constraints for these samples. The experiment measured weight errors on CPU with PyTorch 2.14.1 and four threads. It did not measure task accuracy or GPU speed.

```sh
python -m examples.qwen35_reports
python -m examples.qwen35_reports --refresh --output results/refreshed
```

The first command renders the bundled JSON offline. The second repeats the header checks and samples at pinned revisions, transferring about 300 MB. The [4B model card](https://huggingface.co/Qwen/Qwen3.5-4B) describes the original checkpoint.

## Test the Transformers integration

```sh
python -m pip install "transformers>=5.18,<6"
python -m examples.qwen35_smoke
```

The offline check creates a randomly initialized two-layer Qwen3.5 text model. It saves and scans the checkpoint, compares uniform, NF4, GPTQ and AWQ, and runs diagonal empirical Fisher and per-projection KL checks. This tests API compatibility. It provides no evidence about pretrained model quality.

For a full FP16 versus bitsandbytes NF4 benchmark on a CUDA machine with a complete local snapshot and GPU dependencies, use `python -m examples.gpu run --model /path/to/Qwen3.5-4B`. The text-only runner selects probes from the loaded decoder's parameter names, which may omit the checkpoint's `language_model` prefix. This GPU path remains unverified for Qwen3.5.

## Benchmark NF4 decode

The experimental backend targets single-token, batch-one decoding on Qwen3.5-4B text models. It fuses the MLP gate, up projection and SiLU product, adds an NF4 down projection and optionally groups the input projections of each attention type. The full-attention gate, rotary embeddings, convolution, recurrent state and cache logic stay with Transformers. Other Qwen3.5 sizes and Qwen4 are outside this kernel path.

Use a CUDA-enabled PyTorch build, a compatible driver, bitsandbytes and an NVRTC installation that supports the GPU's exact compute capability. The minimum is 7.5. On a machine without a matching compiler or layout, use ordinary bitsandbytes inference. Offline compilation passed for sm_75, sm_80, sm_86, sm_89, sm_90 and sm_120. The measurements below cover only a Quadro RTX 8000 (sm_75).

The [full-model run](../benchmarks/qwen35/decode.json) used batch size one and 32 cached decode steps per trial. Rates are median tokens per second over five trials after warmup. Eager stock NF4 pools ten trials taken before and after the custom kernels.

| Prompt tokens | Eager stock NF4 | Eager fused NF4 | FP16 graph | Stock NF4 graph | Fused NF4 graph |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 15.47 | 21.03 | 45.64 | 61.51 | 75.86 |
| 512 | 15.49 | 21.08 | 44.29 | 58.32 | 71.30 |

With CUDA Graphs enabled on both paths, fusion improved NF4 throughput by 23.3% and 22.3% respectively. The fused graph matched eager stock NF4's top prediction at all 128 checked positions. Its setup took 0.86 and 1.17 seconds respectively. Both setup and prefill are excluded from the rates. To verify the saved measurements and rebuild the [HTML report](../benchmarks/qwen35/decode.html), run `python -m examples.kernel_report benchmarks/qwen35/decode.json decode.html`.

From a source checkout, run the checkpoint-free test first.

```sh
python -m pip install ".[gpu]"
python -m examples.qwen35_kernels
```

This compares random packed NF4 projections with stock bitsandbytes. The test checks four vectors per projection, rejects relative L2 error above 0.005 and alternates which implementation runs first. Reported microseconds describe repeated projection calls. They cannot predict end-to-end tokens per second.

With a local copy of the [4B checkpoint](https://huggingface.co/Qwen/Qwen3.5-4B), run the full test on a machine that can also fit FP16.

```sh
python -m examples.kernel_bench --qwen35 /path/to/Qwen3.5-4B --output results/qwen35.json
```

This uses 64- and 512-token prompts. Each candidate must pass 64 teacher-forced steps at each length, with mean forward KL at most 0.005 and top-1 agreement at least 95% relative to stock NF4. Timings exclude prefill and setup. The JSON preserves all trials and compares medians with stock runs before and after. Prefer stock unless improvements repeat on your workload. These checks measure agreement with NF4 and provide no guarantee of task quality.

To measure experimental [CUDA graph replay](guide.md#attention-fusion-and-cuda-graph-replay), use a fresh output path.

```sh
python -m examples.kernel_bench --qwen35 /path/to/Qwen3.5-4B --optimize --output results/qwen35-graphs.json
```

Use one unpadded text prompt per batch and a fixed prompt length per graph. The benchmark checks FP16 against eager FP16 and each NF4 graph against eager stock NF4. It also repeats the first decode step after resetting the full and recurrent attention caches. Compare `attention_graph` with `mlp_attention` for the effect of replay with fusion enabled, and with `stock_graph` for the effect of fusion under replay. Check `setup_ms` before choosing a graph for short requests.

To use a tested configuration, load a Qwen3.5-4B `AutoModelForCausalLM` in evaluation mode on one GPU with FP16 compute, NF4 uint8 weights, block size 64, float32 scales and double quantization disabled. Use the current CUDA stream throughout.

```python
import torch
from quantgran import qwen_nf4_decode

with torch.inference_mode(), qwen_nf4_decode(model, custom_attention=True) as stats:
    result = model.generate(input_ids=prompt_ids, max_new_tokens=64, do_sample=False)
print(stats)
```

Set `custom_attention=False` to test just the MLP. Unsupported layouts and failed startup checks raise before installing replacements. Multi-token prefills use the original forwards. The context restores them on exit. Keep the model idle outside this call while the context is active.
