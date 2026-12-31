# Direct KV attention across model families

QuantGran 1.10.0 adds dense Qwen3 and Qwen3.5 text decoding to the
[direct K8/V4 path](kv.md#direct-attention). Model weights stay FP16.
The oldest full-attention tokens use INT8 keys and INT4 values, with one
FP32 scale per head, token and side. The 64 most recent tokens stay FP16.
Qwen3 uses query and key normalization. Qwen3.5 also needs partial rotary
embeddings, gated attention output and its native linear attention layers.
Their convolution and recurrent state remains separate from the packed KV cache.

```python
import quantgran as qg

# model is a standard Transformers text-only causal LM in eval mode,
# entirely FP16 on one NVIDIA GPU. ids is a single unpadded CUDA LongTensor.
with qg.fast_kv_session(model, ids, new_tokens=17, causal_mask=True) as run:
    generated = run.generate(ids)
    print(run.backend, run.measurements)
```

Use an SDPA prompt of 65 to 4,096 tokens for this example. Reuse the
session for prompts of the same length. Auto checks the candidate graphs
against the quantized PyTorch reference on a short continuation, then times
eligible backends. Its choices all use K8/V4. Measure FP16 separately.
Explicit graph mode bypasses the automatic check. Multimodal input, MoE,
padded batches and sliding windows are outside this direct path.

## Quadro RTX 8000 results

[Open the offline report with source](../benchmarks/kv-families-rtx8000.html)
or [inspect the raw timings](../benchmarks/kv-families-rtx8000.json).
This run used PyTorch 2.8.0+cu126, Triton 3.4.0 and Transformers 5.18.0.
Rates are tokens per second on one GPU. Both graph columns use FP16 weights.
The change compares the K8/V4 graph with the FP16 graph.

| Model | Prompt | Eager K8/V4 | Graph FP16 | Graph K8/V4 | Change | Full-attention KV saved |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B | 512 | 18.12 | 44.57 | 45.27 | +1.6% | 54.0% |
| Qwen3.5-4B | 4,096 | 18.05 | 37.71 | 39.99 | +6.1% | 60.7% |
| Qwen3-14B | 512 | 12.87 | 17.96 | 18.59 | +3.5% | 53.4% |
| Qwen2.5-1.5B | 512 | 15.36 | 103.06 | 117.29 | +13.8% | 53.4% |

At 4,096 tokens, Qwen3.5's eight full-attention layers used 50.46 MiB
instead of 128.50 MiB for KV. The other 24 layers retained 49.50 MiB of
recurrent and convolution state. The packed decoder also allocated 1.04 MiB
of shared scratch. Peak allocated memory during timing fell from 9,293 to
9,217 MiB, including weights. The KV percentage applies only to that cache.

**Prompt processing matters.** At 4,096 tokens, Qwen3.5 prefill took 1,082.3 ms
with the direct graph and 1,050.6 ms with the FP16 graph. Adding 16 median
decode steps gives an estimated 1,482.4 versus 1,475.0 ms per warm request.
Setup took 7.24 versus 5.58 seconds and is excluded. At 512 tokens the warm
estimates were 478.7 versus 483.7 ms. These differences are small and can vary
with workload and hardware.

All 64 forced positions across the four pretrained cases agreed on top-1 with
both eager FP16 and eager K8/V4. Qwen3.5 at 512 tokens still showed a mean
forward KL of 0.04147 against FP16 and 0.000581 against the K8/V4 reference.
The winning token alone misses that shift in probabilities. All four models,
including the random Llama, passed the streaming reset check. The four kernel
checks matched the reference integer codes after 70 updates each. Worst
relative L2 error for attention output was below 0.000235.

## Reproduce

With the checkout installed, CUDA PyTorch, Transformers and Triton available,
run the following from the source directory. No network access is required.

```sh
python -m examples.kv_families --cuda --hub /path/to/hf_home/hub --output families.json
python -m examples.kv_families_report families.json families.html
```

Pass additional `--hub` paths to search multiple local caches. The script
checks the pinned revisions listed in [the example](../examples/kv_families.py).
It records missing checkpoints as skipped and requires 34 GiB of free GPU
memory before trying Qwen3-14B. The tiny random Llama is a structural check.

For each model and prompt length, compare eager FP16, eager PyTorch K8/V4,
FP16 CUDA Graph replay and direct K8/V4 graph replay with a 64-token tile
and explicit causal mask. The benchmark reports median warm time across three
runs of 16 decode steps. It measures prompt processing separately and excludes
graph setup from warm timing. Each method receives the same forced tokens
from the eager FP16 model for the logit comparison. The direct graph is also
compared with the quantized reference. A separate session runs prompt A,
then B, then streams A again to check state reset. This short synthetic
prompt test does not establish task accuracy or portability to other devices.
