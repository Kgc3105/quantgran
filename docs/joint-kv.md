# Combining INT4 decoder weights with a K8/V4 cache

Install the checkout with the GPU extra in a CUDA environment with Triton.
Load one standard dense Qwen2, Qwen3, Qwen3.5 text or Llama causal LM with
FP16 weights on one NVIDIA GPU. Use an unpadded batch of one.

```python
import quantgran as qg

# model.eval() and ids are on the same GPU
packed = qg.pack_int4_model(model.eval())
del model  # release the source if it is no longer needed
with qg.fast_kv_session(packed, ids, new_tokens=256, recent_tokens=64) as run:
    output_ids = run.generate(ids)
    print(run.backend, run.measurements)
```

The returned copy is for inference. Packing uses symmetric uniform INT4,
one FP32 scale for 64 consecutive weights and two codes per byte. This is
4.5 bits per projected weight including scales. Keep the model in the
original compute dtype. Calling `.half()` after packing also casts its scales.
The source and destination coexist during conversion. Budget memory for both.
Every dense linear projection inside decoder blocks is packed. Embeddings,
the vocabulary head, biases, convolutions and normalization remain unquantized.
For prefill a temporary decoded weight serves each matrix multiply. For a
single CUDA token Triton reads the packed codes directly. CPU uses a reference
implementation. The model must have ordinary linear layers with input widths
divisible by 64. Keep a separate source checkpoint for future conversions.

KV quantization is an independent choice. Only full-attention layers pack
old keys to INT8 and values to INT4. The 64 most recent tokens stay FP16.
The direct backend and its limitations are described in [KV decoding](kv.md).
Automatic selection checks alternative implementations of the same K8/V4
cache. Compare quality to the original FP16 model independently.

## Five pretrained models on a Quadro RTX 8000

[Open the GPU report](../benchmarks/joint-rtx8000.html) or
[inspect the raw measurements](../benchmarks/joint-rtx8000.json).
The complete run used PyTorch 2.8.0+cu126, Transformers 5.18.0 and Triton
3.4.0. All four controls completed 36 timing cases with two warm requests
per case. An earlier partial run was excluded. The following table reports
decode tokens per second at each final output length. Column labels give
projection weights followed by the cache format.

| Model | Prompt | Output | FP16 / FP16 | FP16 / K8V4 | INT4 / FP16 | INT4 / K8V4 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B | 512 | 1,024 | 86.37 | 109.94 | 85.47 | 108.35 |
| Qwen2.5-1.5B | 8,192 | 256 | 40.46 | 74.63 | 40.49 | 73.77 |
| Qwen2.5-1.5B | 16,384 | 256 | 22.54 | 54.69 | 22.66 | 54.28 |
| Qwen2.5-1.5B | 32,768 | 256 | 12.61 | 35.40 | 12.64 | 35.12 |
| Qwen3-14B | 512 | 256 | 17.82 | 18.35 | 17.11 | 17.69 |
| Qwen3-14B | 32,768 | 256 | 4.10 | 6.68 | 4.15 | 6.71 |
| Qwen3.5-4B text | 512 | 256 | 43.44 | 44.38 | 44.11 | 44.48 |
| TinyLlama-1.1B-Chat-v1.0 | 512 | 1,024 | 109.49 | 158.13 | 108.47 | 155.94 |
| SmolLM2-135M | 512 | 1,024 | 136.72 | 277.66 | 140.80 | 282.21 |

At 32,768 tokens the cache path delivered most of the speed gain. Packing
weights additionally reduced model storage. Qwen3-14B's combined configuration
took 73.05 seconds per warm request versus 94.41 seconds for FP16. Prefill
alone rose from 32.18 to 35.03 seconds. At 512 tokens, the combined rate on
that model was 0.7% below FP16. Two runs provide limited precision.

**Correction to 1.11.0 memory measurements.** The long-context benchmark
used a recording mock to select explicit head expansion. Its call history
retained the uncompressed K/V inputs. The original figures below are
preserved for reproducibility. Do not use the 8K–32K peak figures for
capacity planning. The 1.12.0 benchmark uses a non-recording function.
See the [prefill profile](prefill.md).

At 32,768 tokens Qwen3-14B full
KV storage fell from 5,159.84 to 2,021.81 MiB. PyTorch peak allocation reached
37.04 GiB for FP16, 44.05 GiB for FP16 with K8/V4, 19.39 GiB for INT4 with
FP16 cache and 26.37 GiB for INT4 with K8/V4. In this run, INT4 with FP16
cache had the lowest peak. The timing harness records a peak over the
entire request and cannot attribute that peak to a specific operation.

**Quality was measured separately on short prompts.** Compared with FP16,
the combined configuration increased continuation perplexity by 13.77% on
Qwen2.5, 7.30% on Qwen3, 10.64% on Qwen3.5, 5.69% on TinyLlama and 40.42%
on SmolLM2. With FP16 weights the cache path changed perplexity by less
than 1% on each model. At 32K only speed and memory were measured.
Do not pool the CPU and GPU SmolLM2 checks. Their tokenizer loading paths
produced different WikiText window offsets.

## SmolLM2-135M CPU quality results

The [offline report](../benchmarks/joint-smol-cpu.html) shows each prediction
and the matching reference answer. The [raw results](../benchmarks/joint-smol-cpu.json)
include the prediction lists, example indices and per-window losses. These
results use pretrained SmolLM2-135M, a Llama-architecture model, with
PyTorch 2.14.1+cpu and Transformers 5.18.0. The CPU check expands the 210
quantized projections to FP16 once and evaluates their numerical effect.
No GPU performance is inferred.

| Weights | Cache | WikiText PPL | PPL change | ARC-Easy | BoolQ |
|---|---|---:|---:|---:|---:|
| FP16 | FP16 | 12.361 | baseline | 20/64 | 37/64 |
| FP16 | K8/V4 | 12.371 | +0.08% | 20/64 | 35/64 |
| INT4 | FP16 | 17.125 | +38.54% | 17/64 | 37/64 |
| INT4 | K8/V4 | 17.034 | +37.81% | 15/64 | 35/64 |

The weight conversion produced the largest perplexity shift. The two INT4
rows are close on this subset. A slightly smaller perplexity in the combined
row does not establish a benefit from compressing KV. The FP16 control picked
B in 61 of 64 ARC-Easy questions. The combined model picked C in 59 of 64.
On BoolQ, 18 of 64 answers changed between those two runs, with a net loss
of two correct answers. Treat these as diagnostics on one small model.

## Four controls

The [GPU benchmark](../examples/joint_kv.py) runs the same prompts in
four configurations per model.

| Projection weights | Full-attention cache | Comparison |
|---|---|---|
| FP16 | FP16 | Original baseline |
| FP16 | K8/V4 | Cache effect alone |
| INT4 | FP16 | Weight effect alone |
| INT4 | K8/V4 | Combined effect |

All paths use greedy CUDA Graph replay. Forced configurations bypass the
automatic tuner. Compare like contexts and output counts within each model.
Storage includes parameter and buffer bytes and separately reports allocated
full-attention KV capacity, shared scratch, and peak PyTorch allocations.
On hybrid Qwen3.5, recurrent state contributes to peak memory and is excluded
from KV payload. Timing omits model loading, weight packing, graph setup
and tokenization. Prefill returns the first token. Decode timing covers
the remaining N−1 steps. Generation deliberately ignores EOS to measure the
requested number of steps, even on repetitive continuations.

| Pretrained checkpoint | Prompt tokens | Generated tokens |
|---|---|---|
| Qwen2.5-1.5B | 512 | 256, 512 and 1,024 |
| Qwen2.5-1.5B | 8,192, 16,384 and 32,768 | 256 |
| Qwen3-14B | 512 and 32,768 | 256 |
| Qwen3.5-4B text | 512 | 256 |
| TinyLlama-1.1B-Chat-v1.0 and SmolLM2-135M | 512 | 256, 512 and 1,024 |

This table describes the scheduled workloads. A 1,024-token run records
cumulative timings at each milestone. Two warm requests share a graph.
The long-prompt harness explicitly expands grouped KV heads during prefill
for both cache controls and requests efficient or flash SDPA. This avoids
the quadratic math fallback on Turing. It temporarily overrides a Transformers
dispatch helper in the single-process benchmark. Run the benchmark by itself.
At long lengths, use 64-token tiles for the direct cache.

## Quality protocol

The dataset builder checks file digests before reading parquet. Use these
revisions and splits.

- [WikiText-2 raw test](https://huggingface.co/datasets/Salesforce/wikitext/tree/00aa25585682d4957f9e86edc73f59be7419af99/wikitext-2-raw-v1)
- [ARC-Easy test](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453/ARC-Easy)
- [BoolQ validation](https://huggingface.co/datasets/google/boolq/tree/35b264d03638db9f4ce671b711558bf7ff0f80d5/data)

Each of eight disjoint WikiText windows prefills 256 tokens, then consumes
the true next 64 inputs one at a time and scores the following token at
each step. Perplexity is the exponential of pooled mean negative log likelihood
over those 512 targets. It measures continuation perplexity on a subset.
Changing the tokenizer changes the prediction task, so compare perplexity
within each model.

Each downstream test uses 64 deterministic examples after shuffling with
seed 1110. ARC-Easy uses four-choice items. BoolQ maps yes and no to A and B.
The prompt includes two fixed demonstrations. The last prompt token is
passed through decode after prefill, ensuring a read from the compressed
cache. Rank the next-token logits for the allowed answer letters. The
generated reports include changes in predictions, which can occur even
when aggregate scores stay the same. These custom two-shot subsets cannot
establish equivalence to a full benchmark or long-context answer quality.

## Reproduce

Use the three raw parquet files with PyArrow locally. The resulting
compressed file includes evaluation text and should remain outside the
published artifacts. On the GPU host, point `--hub` at a local Hugging Face
cache holding the pinned revisions in the example. Use the same QuantGran
wheel or checkout for all paths.

```sh
python -m examples.joint_data --wiki wikitext.parquet --arc arc.parquet --boolq boolq.parquet --output joint.json.gz
python -m examples.joint_kv --hub /path/to/hf_home/hub --models qwen2 qwen3 qwen35 tiny smol --data joint.json.gz --output metrics.json
python -m examples.joint_report metrics.json metrics.md
python -m examples.joint_gpu_report metrics.json metrics.html
```

For the CPU-only quality check, supply the pinned SmolLM2-135M snapshot.
Alternatively, replace `--checkpoint /path/to/snapshot` with `--stream-smol`
to read and hash the public config, tokenizer and safetensors in memory.
This CPU test expands the stored INT4 values into FP16 once to isolate
rounding effects. It measures neither packed-weight performance nor GPU memory.

```sh
python -m examples.joint_cpu --checkpoint /path/to/snapshot --data joint.json.gz --output cpu.json
python -m examples.joint_report cpu.json cpu.md
python -m examples.joint_quality_report cpu.json cpu.html
python -m examples.joint_long_cpu --output boundaries.json
```

The [CPU boundary check](../benchmarks/joint-long-cpu.json) packs a random
one-layer Qwen3 with 64-wide attention and uses the PyTorch K8/V4 cache.
It generated 1,024 tokens at each requested length from 8K to 32K and
verified the final cache sizes. This checks cache accounting and generation
limits. It provides no evidence of pretrained long-context accuracy or speed.
