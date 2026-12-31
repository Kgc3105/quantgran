# Profiling and chunked prefill

[Read the 32K profile](prefill-results.md) or inspect the
[original device traces and allocation counters](../benchmarks/prefill-rtx8000.json).

The [corrected paired measurements](../benchmarks/chunk-rtx8000.json)
used INT4 weights, K8/V4 storage and 32,768-token prompts. Every chunked
run matched the first token and all 16 forced-step top-1 predictions.

| Model | Chunk tokens | Prefill peak GiB | Median prefill seconds |
|---|---:|---:|---:|
| Qwen2.5-1.5B | full | 3.55 | 4.95 |
| Qwen2.5-1.5B | 2,048 | 2.06 | 6.42 |
| Qwen2.5-1.5B | 4,096 | 2.26 | 6.28 |
| Qwen3-14B | full | 16.34 | 34.31 |
| Qwen3-14B | 2,048 | 13.21 | 36.47 |
| Qwen3-14B | 4,096 | 13.45 | 37.24 |

Keep full prefill when latency matters and memory is sufficient. The
2,048-token option used the least memory in these tests, cutting peak
allocation by 42.1% and 19.2% respectively. The tradeoff was 29.6% and
6.3% longer prefill. With the corrected harness, both models released
the temporary prompt buffers before decode. The separate FP16 cache
controls peaked at 4.09 GiB and 19.36 GiB. Peaks exclude model conversion
and graph setup. Two repetitions on one device cannot establish a universal
chunk size.

On the Quadro RTX 8000 the attention module was the largest timed prefill
component for both models. With INT4 weights and K8/V4 it took 3.44 seconds
on Qwen2.5-1.5B and 19.68 seconds on Qwen3-14B. The corresponding feed-forward
blocks took 1.07 and 12.94 seconds. Component timings come from a separate
instrumented pass and do not add up exactly to the uninstrumented total.

In the K8/V4 decode trace, the partial attention kernel accounted for
70.9% and 66.9% of summed CUDA event durations respectively. Packed linear
projections accounted for 17.7% and 27.4%. The latter includes weight
unpacking and multiplication. The trace cannot isolate the cost of each or
prove that either kernel saturates memory bandwidth. Chunking targets
prefill workspace only.

Use the same prompt, model and precision to compare prefill methods. The
baseline profiler measures prompt processing separately from 32 warm decode
steps. The comparison reuses one CUDA Graph for decode. No replacement kernel
is required. Chunking is optional and disabled by default.

```python
import quantgran as qg

with qg.fast_kv_session(model.eval(), ids, new_tokens=256,
                        backend="graph", prefill_chunk_size=2048) as session:
    output = session.generate(ids)
```

Use a single unpadded prompt, a dense standard Transformers Qwen2, Qwen3
or Llama text decoder with SDPA and full attention, and no hooks. Graph mode
requires FP16 compute on one NVIDIA GPU with Triton. QuantGran INT4 projection
weights are supported. For CPU checks use the reference backend. As with
other direct sessions, the prompt must be longer than the recent window.
Use a positive integer chunk size and leave `causal_mask` disabled.
Chunking builds its own offset causal masks. Hybrid Qwen3.5 and sliding
windows are excluded. An explicit graph backend bypasses automatic verification.

Each layer processes successive query chunks against its unquantized prefix.
The layer's keys and values are packed only after its last query. Hidden states
for the whole prompt, temporary exact KV for a single layer and the final
K8/V4 cache remain resident. A query block's activations and mask scale with
chunk size. Smaller chunks increase the number of calls and can slow prefill.
The chunk size has no effect on the single-token decode kernel.

## Reproduce the measurements

Use the [evaluation bundle and pinned checkpoints](joint-kv.md#reproduce).
These examples process INT4 weights on Qwen2.5-1.5B and Qwen3-14B.
The default prompt length is 32,768 tokens. Run each in its own process.

```sh
python -m examples.prefill_profile --hub /path/to/hub --data joint.json.gz --output baseline.json
python -m examples.chunk_compare --hub /path/to/hub --data joint.json.gz --output chunks.json
python -m examples.prefill_report baseline.json report.md --comparison chunks.json
```

The baseline measures uninstrumented phases first. A separate instrumented
pass uses CUDA events around attention and MLP calls. Peak increases show
where PyTorch's allocation high-water mark rose. These measurements do not
identify every allocation or establish bandwidth saturation. The profiler
reports the largest contributors by summed CUDA event time when available.
CUDA event sums can overlap. They are distinct from synchronized wall time.
The comparison runs full, 2,048 and 4,096-token prefill in forward and reverse
order. A candidate must match the first token, have mean KL at most 0.005
and reach 95% top-1 agreement across 16 forced steps on each run. This
checks a short continuation against the same compressed model.

### Measurement correction

The 1.11.0 long-prompt example forced explicit head expansion with a recording
Python mock. Its call history kept full-precision K/V arguments alive. With
32,768 input tokens on Qwen2.5, 28 layers × 2 KV heads × 128 coordinates ×
2 sides × 2 bytes × 32,768 tokens accounts for 896 MiB. The first K8/V4
prefill ended exactly 896 MiB above its starting allocation. On Qwen3-14B,
the increase was exactly 5 GiB (40 layers, 8 KV heads). A weak-reference
test reproduced retention of all 56 inputs until garbage collection. The
corrected harness uses a non-recording function, with a regression test
for release of its inputs. This change affects the experiment, not the
cache format. Keep the original baseline profile as diagnostic evidence.
Compare peak memory within the corrected run only.

For a synthetic CPU check use the following commands.

```sh
python -m examples.prefill_cpu --output baseline.json
python -m examples.prefill_cpu --chunk 512 --output chunk512.json
```

The [CPU baseline](../benchmarks/prefill-cpu-baseline.json) and
[512-token test](../benchmarks/prefill-cpu-chunk512.json) use a seeded
two-layer Qwen3 with 4,096 input tokens. The largest positive self allocation
attributed to one operator fell from 16 MiB to 8 MiB. This is an operator
allocation measurement, not a process peak. Attention self time was about
259 and 266 ms respectively in these single instrumented runs.
