# Optimizer validation

We checked memory planning, backend selection and prediction quality on a 30B
MoE model. Separate experiments compare warm requests on a [4B GPU workload](#warm-gpu-requests)
and a [1.5B CPU workload](#warm-cpu-requests).

## Automatic selection under a 24 GiB target

[Recorded optimizer run](../benchmarks/qwen30-optimizer.json) ·
[API and memory accounting](optimizer.md)

We reused the Qwen3-30B-A3B 18 GiB export on a Quadro RTX 8000. The optimizer
planned for 512 prompt tokens and five generated tokens. It estimated 22.27 GiB
including 2.40 GiB of headroom, tested four candidates and selected
`moe_graph` for both lengths. Streaming matched generation. The highest
observed reservation was 22.50 GiB, 0.23 GiB higher than the estimate and
within the 24 GiB target. This one measurement cannot guarantee that the
model fits on a 24 GiB card.

| Prompt | Tuning and setup | Warm request | Peak allocated | Peak reserved |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 45.05 s | 167.09 ms | 19.79 GiB | 22.29 GiB |
| 512 | 55.86 s | 376.23 ms | 19.88 GiB | 22.50 GiB |

Warm time is the median of two measured requests during tuning, including
prefill. Peak figures cover generation and streaming after setup. The
optimizer ran on a larger GPU with about 47 GiB free, using a software budget.
Run this check with the same export to measure your device.

```sh
python -m examples.optimize_gpu --packed ./packed-30b --memory-budget 24GiB --output selection.json
```

## Held-out Qwen3-30B-A3B predictions

[Raw scores and environment](../benchmarks/qwen30-heldout.json) ·
[Source revision](https://huggingface.co/Qwen/Qwen3-30B-A3B/tree/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39)

| Path | Correct / 4,096 | Accuracy | Perplexity | Mean KL from BF16 |
| --- | ---: | ---: | ---: | ---: |
| Original BF16 on CPU | 2,182 | 53.27% | 11.725 | 0 |
| Packed eager on GPU | 2,184 | 53.32% | 11.859 | 0.03996 |
| Packed grouped prefill on GPU | 2,186 | 53.37% | 11.858 | 0.04006 |

The evaluation used eight evenly spaced windows with 512 distinct next-token
targets each. A fresh context starts each window. We measured full teacher-forced
forwards and used the source tokenizer. The same 18 GiB mixed export as
[the speed test](moe-speed.md) used FP16 compute on a Quadro RTX 8000.
The grouped path kept four more correct predictions than the source in this
sample, while perplexity increased by about 1.13%. The small hit difference
does not establish an accuracy gain. The comparison includes differences
in arithmetic and device. It does not test open-ended generation quality.

To reproduce, obtain the [WikiText-2 raw test split](https://huggingface.co/datasets/Salesforce/wikitext/tree/00aa25585682d4957f9e86edc73f59be7419af99/wikitext-2-raw-v1)
and the [pinned mixed export](moe-benchmark.md). The first command requires
PyArrow. It verifies the parquet digest and joins the text rows with two
line breaks. The decompressed UTF-8 input has SHA-256
`696cca6b65a171b0a358a4be6732cdfdf2dd6164a32e20fd70e3c13fc4dfae83`.

```sh
python -c "from examples.throughput import prepare; from pathlib import Path; prepare(Path('test-00000-of-00001.parquet'), Path('test.txt.gz'))"
python -m examples.heldout --source ./Qwen3-30B-A3B --packed ./packed-30b --text test.txt.gz --cuda --windows 8 --length 512 --output heldout.json
```

## Warm GPU requests

[Raw trials, prompt IDs and generated IDs](../benchmarks/qwen35-engines.json) ·
[Qwen3.5-4B source revision](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a)

On one Quadro RTX 8000, QuantGran 1.0.0rc2 selected `delta_norm` for both
prompt lengths. Each cell gives median request time and generated tokens per
second. Each request includes prefill, 32 greedy output tokens and transfer
of token IDs. Each engine ran in a separate process with batch size one,
one warmup and five timed trials per prompt.

| Engine and weights | 64 prompt tokens | 512 prompt tokens |
| --- | ---: | ---: |
| PyTorch eager FP16 | 1,670.20 ms · 19.16 tok/s | 1,708.55 ms · 18.73 tok/s |
| PyTorch eager bitsandbytes NF4 | 2,112.60 ms · 15.15 tok/s | 2,179.88 ms · 14.68 tok/s |
| QuantGran NF4 | 342.04 ms · 93.56 tok/s | 430.50 ms · 74.33 tok/s |
| llama.cpp via llama-cpp-python 0.3.37, F16 GGUF | 563.80 ms · 56.76 tok/s | 634.60 ms · 50.43 tok/s |

QuantGran delivered 1.65× and 1.47× the warm throughput of this llama.cpp
configuration. The formats differ. The run did not include a four-bit GGUF
or GPU vLLM. The llama.cpp process requested all layers on GPU and
`nvidia-smi` reported 8,826 MiB for that process. This sample cannot be
compared directly to peak PyTorch memory reservations.

Model loading, conversion and session setup are excluded. QuantGran took
30.88 s and 33.78 s to set up the two sessions. Reuse matters for these
workloads. During tuning, three trials per candidate gave a 1.70× and
1.57× throughput ratio over the stock NF4 CUDA Graph path. The table's
eager NF4 baseline uses no CUDA Graphs.

The two NF4 paths agreed at all 64 generated positions. The FP16 and
llama.cpp paths also agreed at all 64. Between these groups, 32 of 32
positions matched for the shorter prompt and 29 of 32 for the longer
one. Two prompts cannot establish accuracy or performance on other GPUs.

### Repeat the GPU comparison

Run from the source checkout with the pinned snapshot and the GPU extra.
The example replays prompt IDs from the saved report, allowing identical
inputs without a tokenizer in the llama.cpp environment. Use
[llama.cpp b8500](https://github.com/ggml-org/llama.cpp/blob/b8500/convert_hf_to_gguf.py)
with gguf 0.19.0 to convert the same source weights. Run the last command
in an environment with CUDA-enabled llama-cpp-python and `nvidia-smi`.
The example records the GGUF hash and warns if it differs from the
reference file. Confirm the source and conversion settings independently.

```sh
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
python -m examples.qwen35_engines --engine fp16 --model ./Qwen3.5-4B --output fp16.json
python -m examples.qwen35_engines --engine nf4 --model ./Qwen3.5-4B --output nf4.json
python -m examples.qwen35_engines --engine quantgran --model ./Qwen3.5-4B --output quantgran.json
NO_LOCAL_GGUF=1 python convert_hf_to_gguf.py ./Qwen3.5-4B --outtype f16 --outfile qwen35-f16.gguf
python -m examples.qwen35_engines --engine llama.cpp --model qwen35-f16.gguf --output llama.json
```

## Warm CPU requests

[Raw trials and token IDs](../benchmarks/qwen15-engines.json) ·
[Qwen2.5-1.5B source](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323)

| Engine and weight representation | 64 prompt tokens | 512 prompt tokens |
| --- | ---: | ---: |
| QuantGran packed eager | 39,612 ms | 43,725 ms |
| QuantGran with CPU weight cache | 3,059 ms | 6,971 ms |
| vLLM 0.36.0+cpu, restored BF16 | 2,502 ms | 5,748 ms |
| llama.cpp via llama-cpp-python 0.3.38, restored BF16 GGUF | 3,255 ms | 17,534 ms |

Each entry is the median wall time for one unpadded prompt and eight new
greedy tokens, including prefill. Each run used one warmup and three timed
requests. Tokenization, model loading, conversion and cache setup are excluded.
We disabled prefix reuse between requests. All engines ran sequentially in
Ubuntu under WSL2 on an AMD Ryzen 7 PRO 7840U with four threads pinned to
logical CPUs 0, 2, 4 and 6. The laptop was not isolated from other workloads.
These short measurements should be repeated on the intended machine.

QuantGran assigned 133 projections to NF4 and 63 to INT8 in a 1,342,041,088-byte
payload. The CPU cache expands the packed projections once and keeps their codes.
It trades additional RAM for 12.95× and 6.27× faster warm requests versus
repeated unpacking. vLLM was fastest here. The external engines read BF16
reconstructions of the same rounded weights. This aligns the source values
while allowing different memory footprints, kernels and rounding. The GGUF
converter can keep small tensors in FP32. Both QuantGran modes and llama.cpp
returned identical IDs at all 16 generated positions. vLLM matched 14.
Greedy agreement on two prompts is a sanity check only.

### Run each engine separately

Use Python 3.12 and a compatible CPU installation of PyTorch, Transformers,
Accelerate, [vLLM](https://docs.vllm.ai/en/stable/getting_started/installation/cpu/)
and [llama-cpp-python](https://github.com/abetlen/llama-cpp-python).
The recorded environment used torch 2.14.0+cpu, Transformers 5.27.1 and
gguf 0.19.0. Use the [llama.cpp b7600 converter](https://github.com/ggml-org/llama.cpp/blob/b7600/convert_hf_to_gguf.py).
Set CPU affinity to match your own physical cores. The benchmark expects a
local tokenizer.json and uses the first 64 and 512 tokens of the
[frozen input](../benchmarks/moe-input.txt). Run the commands in order.
Keep the same export for all four paths. The report verifies workload
metadata and prompt hashes, not the ancestry of arbitrary external weights.

```sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
export VLLM_CPU_OMP_THREADS_BIND=0,2,4,6 VLLM_ENABLE_V1_MULTIPROCESSING=0
python -m quantgran.mixed_cli export ./Qwen2.5-1.5B ./packed --memory-budget 1.25GiB
python -m quantgran.mixed_cli restore ./packed ./restored
python convert_hf_to_gguf.py ./restored --outtype bf16 --outfile restored.gguf
taskset -c 0,2,4,6 python -m examples.engine_compare --engine vllm --packed ./packed --model ./restored --output vllm.json
taskset -c 0,2,4,6 python -m examples.engine_compare --engine llama.cpp --packed ./packed --model ./restored.gguf --output llama.json
taskset -c 0,2,4,6 python -m examples.engine_compare --engine quantgran --packed ./packed --output packed.json
taskset -c 0,2,4,6 python -m examples.engine_compare --engine quantgran_cached --packed ./packed --output cached.json
python -m examples.engine_compare --compare packed.json cached.json vllm.json llama.json --output engines.json
```
