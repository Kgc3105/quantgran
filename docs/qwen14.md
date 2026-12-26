# Qwen3-14B inference

The 0.3.0 development checkout adds support for [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18). This is the dense text model with 40 full-attention layers, 40 query heads and eight key/value heads. It has no DeltaNet layers.

## Measured decode throughput

On one Quadro RTX 8000, the combined NF4 kernels improved throughput over stock NF4 by **38.0% and 32.6%** with CUDA Graphs enabled for both paths. The [raw trials](../benchmarks/qwen14/decode.json) and [HTML report](../benchmarks/qwen14/decode.html) cover a single batch-one run. Values are median cached tokens per second.

| Prompt tokens | FP16 | Stock NF4 | Fused NF4 | FP16 graph | Stock NF4 graph | Fused NF4 graph |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 16.97 | 15.22 | 28.52 | 17.04 | 29.98 | 41.39 |
| 512 | 15.93 | 15.13 | 28.42 | 17.70 | 26.87 | 35.62 |

Peak PyTorch allocations for the combined graph were 9.95 and 10.24 GiB, compared with 27.55 and 27.71 GiB for the FP16 graph. Prefill took 111 and 345 ms versus 88 and 262 ms for the FP16 graph. The combined graph took 1.03 and 2.00 seconds to prepare. Its top prediction matched eager stock NF4 at all 128 checked positions, and the repeated cache-reset checks passed.

## Reproduce the benchmark

Install CUDA-enabled PyTorch, then install this checkout with `python -m pip install ".[gpu]"`. Use an NVIDIA GPU with compute capability 7.5 or newer, matching NVRTC, and sufficient free memory. The full comparison loads FP16 and NF4 sequentially. FP16 weights alone occupy about 27.51 GiB. The benchmark checks for at least 31 GiB free before loading FP16. Actual usage depends on the runtime.

For an offline layout and cache check with small random weights, run `python -m examples.qwen14_smoke`. To measure the real model, point the first command below at the complete local snapshot. The report verifies the pinned revision from the snapshot directory name, the CUDA source digest, kernel counts, quality checks and trial medians.

```sh
python -m examples.kernel_bench --qwen14 /path/to/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18 --output results/qwen14.json
python -m examples.kernel_report results/qwen14.json results/qwen14.html
```

Use `attention_graph` versus `stock_graph` to compare the kernels under replay, and `attention_graph` versus `fp16_graph` for the precision comparison. Use `mlp_attention` versus eager stock NF4 to measure fusion without replay. The two MLP-only runs help isolate the additional benefit of attention and normalization.

The test uses unpadded 64- and 512-token prompts, batch size one, 32 cached decode steps, and five timed trials after warmup. Rates exclude prefill and setup. The two eager stock NF4 measurements bracket the custom kernels. Each accelerated path is compared with the corresponding eager precision on 64 teacher-forced positions per prompt. Acceptance requires mean forward KL at most 0.005 and top-1 agreement of at least 95%. These checks do not establish downstream task quality.

## Use a loaded model

Load the checkpoint in evaluation mode on one GPU. The optimized paths require bitsandbytes NF4 with uint8 storage, FP16 compute, 64 weights per FP32 scale, and double quantization disabled. The attention path combines Q/K/V projections and applies custom RMSNorm to query heads, key heads and both block norms. The attention calculation and cache management remain in Transformers.

```python
from quantgran import qwen_inference

with qwen_inference(model, prompt_ids, new_tokens=33) as session:
    print(session.backend, session.measurements)
    output_ids = session.generate(prompt_ids)
```

Reuse the session for same-length unpadded prompts. Automatic selection measures warm request latency, including prefill. It can choose eager, stock replay, MLP replay or combined replay. The initial tuning overhead is separate. The returned tensor contains the generated IDs only. Generation does not stop on EOS.
