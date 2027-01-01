# KV cache compression in 1.8

Use the `mixed` extra with Transformers 5.25 or newer in the 5.x series. This feature changes past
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

## Direct attention

Use a standard FP16 Qwen2, Qwen3, dense Qwen3.5 text or Llama decoder in evaluation mode
on one NVIDIA GPU with Triton. Supply one unpadded prompt longer than the
recent window and request at least two new tokens. Keep weights, device and
stream fixed throughout the session. Use standard rotary embeddings and full
attention, without hooks or sliding windows. Supported head widths are 32,
64, 128 and 256. In 1.10.0, Qwen3.5 linear attention uses the original
recurrent state. Only full attention uses packed storage. See the
[cross-model benchmark](kv-families.md).

```python
import quantgran as qg

with qg.fast_kv_session(model, prompt_ids, recent_tokens=64, new_tokens=32) as run:
    print(run.backend, run.measurements)
    output = run.generate(prompt_ids)
```

Auto compares the PyTorch K8/V4 reference against CUDA Graph replay at
32, 64 and 128 tokens per tile (32 and 64 for 256-wide heads).
It checks up to eight forced positions
against the quantized reference (mean forward KL at most 0.005 and at least
95% top-1 agreement), then ranks warm greedy decode time. Compilation,
capture and prefill are excluded. Reuse a session for repeated requests.
The reference remains available when CUDA is unavailable or no candidate
passes. This check cannot guarantee task accuracy or FP16 agreement.

Explicit `backend="direct"` and `backend="graph"` skip tuning and verification.
For SDPA prompts of up to 4,096 tokens, `causal_mask=True` explicitly supplies
a triangular prefill mask for the direct pipelines. The default uses the
model's native prefill. A mask costs one byte per pair of prompt tokens and
can change which attention implementation PyTorch uses.

Set `block=64` to fix the tile width. The fused update packs one old token
and stores the incoming token in a circular buffer. Each layer needs one
additional high-precision slot to keep the retiring token exact for the current
query. Each query head computes partial softmax results directly from
compressed history and the exact ring. A second reduction merges partial
results using their maxima and denominators. The workspace is shared across
layers. Cache bytes exclude workspace, graph pools and weights.

Run `python examples/kv_direct.py --cuda --checkpoint ./model --output results.json`
from an installed checkout. Inspect the JSON for a failure field before
interpreting measurements. The example uses separate warm timings for each
path and collects one profiler trace outside the timed region.

### Direct attention results

The [offline report with source code](../benchmarks/kv-direct-rtx8000.html)
compares the [first complete run](../benchmarks/kv-direct-rtx8000.json) with
the [follow-up including explicit causal masking](../benchmarks/kv-direct-mask-rtx8000.json).
Both used the same Qwen2.5-1.5B snapshot, FP16 weights, 64-token window and
Quadro RTX 8000 as above. Triton was 3.4.0. All three tile sizes passed 70
updates with identical packed codes versus the PyTorch reference. The maximum
relative L2 error of the attention outputs in these synthetic tests was 0.000228
or less. The first implementation had a one-code rounding mismatch, corrected
by computing scales using FP32 reciprocals before either complete run.

| Follow-up path | 512 tokens, tok/s | 4,096 tokens, tok/s | 4,096 prefill ms | Peak MiB at 4,096 |
| --- | ---: | ---: | ---: | ---: |
| FP16 eager | 37.04 | 29.02 | 846 | 5020 |
| PyTorch K8/V4 | 17.01 | 16.84 | 853 | 4957 |
| FP16 graph | 103.50 | 59.47 | 323 | 3351 |
| Fused update, expansion and SDPA | 24.55 | 24.33 | 857 | 4957 |
| Direct K8/V4, 64 | 33.35 | 33.30 | 858 | 4957 |
| Direct graph, 64 | 117.86 | 91.90 | 899 | 4957 |
| Direct graph, 64, explicit mask | 117.68 | 91.01 | 336 | 3283 |

The last row uses `backend="graph", block=64, causal_mask=True`. The 4,096
case used 45.01 MiB of cache plus 0.39 MiB of shared reduction scratch,
compared with 112.44 MiB of FP16 KV. Peak allocated memory fell by 67 MiB
versus the FP16 graph. Estimated warm time for prefill and 16 decode steps
was 512 ms versus 592 ms, adding the medians. Setup took 1.89 s and 1.86 s
respectively. Reuse the session to amortize setup. The explicit mask changed
mean forward KL from 0.000699 to 0.000862 at 4,096. Top-1 predictions matched
the FP16 reference at all 16 forced positions at both lengths. This is a small
verification set. Evaluate quality on your workload before deployment.

One profiled 512-token decode step recorded 2,823 host kernel launches for
the PyTorch K8/V4 path and 1,058 for direct attention. Replaying the captured
step used a single host graph submission. The graph still executes multiple
GPU kernels. The isolated update experiment includes a manual decoder and
SDPA, so the speed difference cannot be attributed solely to one kernel.
