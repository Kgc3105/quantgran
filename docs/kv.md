# KV cache compression in 1.8

Use the `mixed` extra with Transformers 5.18. This feature changes past
attention states during eager decoding. It works independently of the
checkpoint's weight precision. Existing generation paths retain their defaults.

```python
import quantgran as qg

# model is an eval-mode text decoder. Each prompt is one unpadded [1, length]
# torch.long tensor on its embedding device. Use a separate calibration prompt.
plan = qg.plan_kv_cache(model, calibration_ids, recent_tokens=64,
                        max_relative_l2=.025)
print(plan.rows)
with qg.kv_session(model, prompt_ids, config=plan.config, new_tokens=32) as session:
    ids = session.generate(prompt_ids)
    print(session.measurements["kv"])
    for token in session.stream(prompt_ids):
        print(token.item())
```

For fixed widths skip calibration and use
`qg.KVConfig(key_bits=8, value_bits=4, recent_tokens=64, backend="torch")`.
Widths are 4, 8 or `None` to keep the source dtype. Set
`layer_bits=((0, None, 8), (3, 8, 4))` for overrides by decoder layer index.
The default uses 8 bits for each side, 128 recent tokens and PyTorch.
`backend="triton"` requires NVIDIA CUDA and compatible Triton. It fuses
unpacking, scaling and casting into writes to the attention buffer.
Compression and recent-window handling use PyTorch in both modes.

## Storage and quality

Each token and head has one FP32 absolute-maximum scale for keys and one for
values. INT4 uses symmetric codes from -7 to 7 packed high nibble first and
requires even head width. INT8 uses -127 to 127. A vector of width D needs
D/2 + 4 or D + 4 bytes respectively. After attention receives its inputs the
oldest tokens outside the recent window are packed once. Prefill returns
the original key/value tensors. Each decode step reconstructs only the
previously packed prefix and appends the exact tail and current states.

Calibration uses an uncompressed prefill. The prompt must be longer than the
recent window. For each eligible layer and side, select the smallest width
whose reconstructed prefix passes the relative L2 limit. If neither passes,
retain the original dtype. Reconstruction error does not guarantee a bound
on downstream logits. Check quality on separate prompts.

After a completed request, `session.measurements["kv"]` includes per-layer
and total `stored_bytes` (reserved prefix codes, scales and recent states),
`original_bytes` (same full-attention states in their input dtype),
`triton_launches` and `excluded_layers`. Prefix storage is sized for the
requested prompt plus new tokens minus one. Weights, recurrent states,
sliding-window caches and temporary attention buffers are excluded.
Peak GPU allocation can still increase and decoding can slow down.

## Scope and reproduction

Use supported QuantGran evaluation decoders with standard Transformers
DynamicLayer full attention. Other layers keep their native cache. A model
without any standard full-attention layer is rejected. Each generate or stream
call resets state. Requests within a session must match the example shape.
Generation is greedy for the requested token count. This path does not use
CUDA Graph replay, beam search or batching. Close a stream before reusing the
session. The planner and session expect finite activations.

Run `python examples/kv_smoke.py` for a tiny randomly initialized CPU Llama.
For a local checkpoint run the following from an installed checkout.

```sh
python examples/kv_smoke.py --cuda --checkpoint ./model --lengths 512 4096 --steps 16 --repeats 3 --output kv.json
```

The script uses different calibration and evaluation inputs. Decode quality
compares next-token logits on identical baseline-generated histories. Timings
use greedy generation, excluding prefill from tokens per second. The benchmark
also checks stream reset and the agreement of the two INT4 expansion paths.

## Qwen2.5-1.5B measurements

The [GPU report](../benchmarks/kv-qwen25-rtx8000.json) uses the pretrained
Qwen2.5-1.5B snapshot `8faed761d45a263340a0528343f099c05c9a4323` with
FP16 weights, a Quadro RTX 8000, PyTorch 2.8.0+cu126 and Transformers 5.18.0.
The recent window held 64 tokens. Each speed is a median of three warm greedy
runs with 16 decode steps after prefill. KV storage is for 4,112 positions
after the 4,096-token prompt and those decode steps.

| Keys / values | KV MiB | Peak allocated MiB | Decode tokens/s | Mean forward KL | Top-1 matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock FP16 | 112.44 | 5011.84 | 35.08 | 0 | 16/16 |
| INT8 / INT8 | 58.82 | 4962.69 | 22.55 | 0.000035 | 16/16 |
| INT8 / INT4 | 44.99 | 4948.86 | 20.68 | 0.001272 | 16/16 |
| INT4 / INT4 | 31.15 | 4935.02 | 19.01 | 0.544200 | 13/16 |
| Adaptive, Triton | 58.82 | 4962.69 | 20.37 | 0.000035 | 16/16 |
| INT4 / INT4, Triton | 31.15 | 4935.02 | 19.07 | 0.544200 | 13/16 |

The 0.025 reconstruction threshold selected INT8 keys and values for all
28 layers at both prompt lengths. At 512 tokens, INT8 keys and INT4 values
used 6.71 MiB versus 14.44 MiB in FP16 and matched all 16 predictions.
All compressed paths decoded more slowly than stock. Triton expansion did
not deliver a consistent speed improvement. At 4,096 tokens, the 60% KV
storage saving with INT8 keys and INT4 values corresponded to about 63 MiB
less peak allocation for the entire workload. Each length used one generated
train-record prompt. These short checks cannot establish task accuracy.
