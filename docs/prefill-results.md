# Prefill and decode profile

Quadro RTX 8000 · 32,768 input tokens · INT4 weights

The baseline separates prompt processing and 32 decode steps. Each leading kernel share uses summed device event durations in a separate trace. Event durations can overlap. The traces alone cannot distinguish compute limits from memory bandwidth limits.

The baseline harness retained uncompressed K/V inputs in its attention override. Treat its peak allocations as diagnostic only. The paired comparison uses a corrected override.

## Qwen/Qwen2.5-1.5B

| Cache | Prefill s | Attention s | MLP s | Decode tok/s |
|---|---:|---:|---:|---:|
| FP16 | 4.502 | 3.288 | 1.047 | 12.86 |
| K8V4 | 4.623 | 3.438 | 1.066 | 36.21 |

| Cache | Phase | Leading device event | Share |
|---|---|---|---:|
| FP16 | prefill | `fmha_cutlassF_f16_aligned_32x128_rf_sm75` | 66.7% |
| FP16 | decode | `fmha_cutlassF_f16_aligned_32x128_rf_sm75` | 61.1% |
| K8V4 | prefill | `fmha_cutlassF_f16_aligned_32x128_rf_sm75` | 66.3% |
| K8V4 | decode | `_partial` | 70.9% |

### Paired prompt comparison

| Cache | Chunk | Median s | Peak GiB | Max KL | Min top-1 | Check |
|---|---|---:|---:|---:|---:|---|
| FP16 | full | 4.664 | 4.087 | — | — | control |
| K8/V4 | full | 4.949 | 3.554 | 0 | 100.0% | pass |
| K8/V4 | 2048 | 6.417 | 2.056 | 3.75655e-05 | 100.0% | pass |
| K8/V4 | 4096 | 6.279 | 2.261 | 0 | 100.0% | pass |

Peaks cover prefill only and include resident model and cache allocations. Quality uses 16 forced decode steps against full K8/V4 prefill. Passing this check does not establish downstream accuracy.

## Qwen/Qwen3-14B

| Cache | Prefill s | Attention s | MLP s | Decode tok/s |
|---|---:|---:|---:|---:|
| FP16 | 30.349 | 18.586 | 11.903 | 4.31 |
| K8V4 | 33.207 | 19.677 | 12.942 | 6.80 |

| Cache | Phase | Leading device event | Share |
|---|---|---|---:|
| FP16 | prefill | `fmha_cutlassF_f16_aligned_32x128_rf_sm75` | 46.1% |
| FP16 | decode | `void at::native::elementwise_kernel` | 46.3% |
| K8V4 | prefill | `fmha_cutlassF_f16_aligned_32x128_rf_sm75` | 45.3% |
| K8V4 | decode | `_partial` | 66.9% |

### Paired prompt comparison

| Cache | Chunk | Median s | Peak GiB | Max KL | Min top-1 | Check |
|---|---|---:|---:|---:|---:|---|
| FP16 | full | 32.335 | 19.357 | — | — | control |
| K8/V4 | full | 34.307 | 16.337 | 0 | 100.0% | pass |
| K8/V4 | 2048 | 36.466 | 13.208 | 0 | 100.0% | pass |
| K8/V4 | 4096 | 37.239 | 13.454 | 0 | 100.0% | pass |

Peaks cover prefill only and include resident model and cache allocations. Quality uses 16 forced decode steps against full K8/V4 prefill. Passing this check does not establish downstream accuracy.
