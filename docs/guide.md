# QuantGran user guide

Start with [text inference in 2.0](inference.md) to load a checkpoint,
choose weight and cache formats, generate text and inspect the selected plan.
`quantgran.load` serves one unpadded request at a time on CPU or CUDA.

Run the example modules from the root of the source distribution.

See the [1.x Python API](api.md) for supported imports, result fields,
exception handling, file compatibility and the experimental CUDA namespace.

Start with [automatic optimization](optimizer.md) for an end-to-end workflow
with a runtime memory budget, optional accuracy check and measured selection.

Check [decoder and GPU compatibility](compatibility.md) before choosing an inference backend.
For [mixed-precision export](mixed.md), start with a supported local checkpoint.
For routed models, see [MoE storage, selective scans and routing profiles](moe.md)
and [accelerated inference and token streaming](moe-speed.md).
For dense Qwen3.5 checkpoints, see the [storage planner and selective scanner](qwen35.md).

## Try it

From this checkout, use Python 3.11 or later. The commands below work in PowerShell.

```powershell
python -m pip install -e .
python -m unittest discover -s tests -v
python -m quantgran --help
python -m quantgran --demo --max-relative-mse 0.01 --html demo.html --json demo.json
quantgran-compare --help
quantgran-hardware --help
```

This Python example needs no checkpoint.

```python
import torch
from quantgran import inspect_matrix

x = torch.ones(1, 128)
x[0, 0] = 70
result = inspect_matrix(x)
print(result["tensor"]["zero_fraction"])  # 127 / 128
print(result["g64"]["zero_fraction"])     # 63 / 128
```

The outlier sets a step size of 10 for the entire matrix. With two groups, the other 64 weights have their own scale and survive exactly.

To scan a real model, set `$model` to a local directory containing one checkpoint or to a single safetensors file.

```powershell
$model = "C:\models\my-checkpoint"
python -m quantgran $model --json scan.json --html report.html
python -m quantgran $model --codebook --json grids.json --html grids.html
```

The equivalent API is `analyze(matrices(path))` from `quantgran`. For a PyTorch model you can also pass an iterable of selected `(name, weight)` pairs to `analyze`. The default name pattern selects two-dimensional weights under numbered `layers`, `blocks` or `h` modules. Inspect the names in the JSON before interpreting a new architecture. Use `--pattern` to narrow the selection. The input dimension must divide evenly into groups of 64. Dense floating-point checkpoints only. Already packed weights, convolutional layouts, transposed projections and expert tensors require separate adapters.

### Screen candidate bit widths

Add `--max-relative-mse 0.01` to test symmetric round-to-nearest reconstruction with one scale per 64 inputs. Each row's `minimum_bits_g64` is the first passing width from 2 through 8, or JSON `null` if all fail. The summary counts failures in `no_passing_width`. This is separate from `equivalent_bits`, the continuous estimate of per-tensor precision needed to match grouped INT4 resolution.

The test divides the sum of squared reconstruction errors by the sum of squared original weights. All-zero matrices have zero reconstruction error. A large outlier can dominate the denominator. Check zero fractions and validate the final choice on held-out text.

```python
import torch
from quantgran import minimum_bits

w = torch.linspace(-1, 1, 256).reshape(2, 128)
print(minimum_bits(w, max_relative_mse=0.01, candidates=[2, 4, 8]))  # 4
print(minimum_bits(w, max_relative_mse=0, candidates=[4], group=None))  # None
```

Use integer candidates from 2 to 16. Set `group=None` for a single scale or supply a positive group size dividing the input width.

## Choose a format from GPU measurements

The source distribution includes three full-model runs on a Quadro RTX 8000. At batch size one, bitsandbytes NF4 reduced peak allocated memory by 59.7–64.6% and decode throughput by 28.0–32.6%. FP16 was faster in each pair. Only NF4 fit a 2 GiB peak reserved-memory budget for each model individually.

| Model | Format | Peak allocated GiB | Peak reserved GiB | Prefill ms | Decode tokens/s | Forward KL | Mean NLL |
|---|---|---:|---:|---:|---:|---:|---:|
| [Qwen2.5-1.5B](../benchmarks/gpu/20261225T043819_299894Z/) | FP16 | 2.897 | 3.096 | 33.39 | 35.86 | 0 | 2.399 |
| Qwen2.5-1.5B | NF4 | 1.167 | 1.186 | 44.98 | 25.73 | 0.24459 | 2.625 |
| [Pythia-1.4B](../benchmarks/gpu/20261225T045714_868751Z/) | FP16 | 2.657 | 2.723 | 15.98 | 70.52 | 0 | 3.182 |
| Pythia-1.4B | NF4 | 1.068 | 1.098 | 24.23 | 50.81 | 0.05222 | 3.249 |
| [Phi-2](../benchmarks/gpu/20261225T045749_998922Z/) | FP16 | 5.209 | 5.416 | 24.81 | 45.45 | 0 | 2.550 |
| Phi-2 | NF4 | 1.841 | 1.889 | 34.90 | 30.64 | 0.05014 | 2.641 |

The same timing text yields 40 tokens for Qwen and Phi and 41 for Pythia. We measured 32 cached greedy decode steps, discarded one warmup and report medians of three trials. The continuations can differ by format. Memory covers PyTorch forward passes including warmup. Allow additional space for loading, CUDA and other processes.

The two quality passages cover 77 positions for Qwen, 66 for Pythia and 65 for Phi. NF4 got one more next token correct in each pair while mean negative log likelihood (NLL) worsened in all three. These short probes cannot establish a general accuracy improvement. Compare each model with its own FP16 reference because tokenizers and vocabularies differ.

From the source distribution, the first example selects NF4 for all three models. The second selects NF4 for Pythia and Phi and returns no match for Qwen. These are illustrative limits.

```powershell
python -m quantgran.hardware_cli benchmarks/gpu --max-gib 2 --min-tokens-s 25 --max-kl 0.25 --html gpu.html --json summary.json
python -m quantgran.hardware_cli benchmarks/gpu --max-gib 2 --min-tokens-s 30 --max-kl 0.10
```

```python
from quantgran import load_benchmark, recommend_hardware

run = load_benchmark("benchmarks/gpu/20261225T043819_299894Z")
result = recommend_hardware(run, max_gib=2, min_tokens_s=25, max_kl=0.25)
print(result["selected"], result["excluded"])  # nf4 {'fp16': ['max_gib']}
```

The limits are inclusive and use unrounded measurements. `--max-gib` caps peak reserved memory. `--max-prefill-ms` and `--min-accuracy` (fraction from 0 to 1) are optional. The default objective chooses the fastest eligible decode. Use `--objective memory` for the lowest peak reserve. Omitted limits are unconstrained. Each completed run gets its own decision. The tool never pools different snapshots, devices or prompt lengths.

### Reproduce the CUDA runs

Each linked run includes the manifest, package versions, individual timing trials and a separate comparison on two projections. The dashboard shows that comparison under each model. The hardware selector uses only full-model results. The full-model NF4 runs used FP16 compute with double quantization disabled and contained 196, 96 and 192 four-bit linear modules for Qwen, Pythia and Phi respectively.

The following forward KL values measure reconstructing only the two selected matrices using local implementations with group size 64. NF4 used the PyTorch implementation here. These numbers cannot establish a full-model ranking of the four methods.

| Model | Uniform INT4 | NF4 | GPTQ | AWQ |
|---|---:|---:|---:|---:|
| Qwen2.5-1.5B | 0.0008752 | 0.0006342 | 0.0010117 | 0.0007612 |
| Pythia-1.4B | 0.0016570 | 0.0008835 | 0.0014421 | 0.0015624 |
| Phi-2 | 0.0008204 | 0.0006972 | 0.0007003 | 0.0006986 |

On a CUDA machine with the package, Transformers, Accelerate and bitsandbytes installed, set `QG_HUB` to an offline Hugging Face hub cache. Verify that the snapshot matches the manifest because discovery can fall back to another cached revision. Alternatively pass its exact local snapshot directory to `--model`. From the source tree run

```bash
python -m pip install ".[gpu]"
python -m examples.gpu check
python -m examples.gpu run --model qwen --steps 32 --repeats 3
python -m examples.gpu run --model pythia --steps 32 --repeats 3
python -m examples.gpu run --model phi --steps 32 --repeats 3
python -m quantgran.hardware_cli results --html gpu.html --json summary.json
```

The CLI discovers nested directories with `benchmark.json` and checks each against its manifest, timing medians and any per-format copies. If present, `projections.json` must agree with the snapshot, probe names and baseline. The CLI also checks the reported projection KL and storage against per-sample and per-matrix measurements. Directories without a completed benchmark are skipped.

## Does quantization improve throughput?

On the Quadro RTX 8000, all three short, single-request tests favored FP16 for speed. Qwen went from 35.86 to 25.73 decode tokens/s, or about 27.9 to 38.9 ms per cached token. NF4 reduced memory usage. A latency-sensitive application may prefer FP16 when it fits. A memory-limited application should check whether NF4 meets the required rate and quality.

The timings alone cannot identify the bottleneck. The [bitsandbytes 0.50.2 CUDA backend](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.50.2/bitsandbytes/backends/cuda/ops.py) selects kernels according to the matrix shape and device. GPU profiling would be needed to attribute the observed gap to particular operations.

QuantGran exposes two measurements for evaluation-mode causal language models. Inputs are unpadded `torch.long` tensors on the model device. The timing function returns median aggregate cached decode throughput, the rate for each sequence in the static batch, prefill latency, and raw trial values.

```python
from quantgran import measure_throughput, window_perplexity

# batch_ids has shape [batch, prompt_tokens]. test_ids is a flat test stream.
timing = measure_throughput(model.eval(), batch_ids, steps=32, repeats=3)
print(timing["decode_tokens_s"], timing["per_sequence_tokens_s"])
print(window_perplexity(model, test_ids, windows=32, length=512)["perplexity"])
```

### Reproduce the batch and context sweep

Run from the source distribution with the three model revisions in `QG_HUB`. Prepare the corpus on a machine with PyArrow and transfer only the gzip file if the GPU machine is offline. Use the `wikitext-2-raw-v1/test-00000-of-00001.parquet` file from Salesforce/wikitext revision `00aa25585682d4957f9e86edc73f59be7419af99`. The preparation step checks the original file's SHA-256.

```bash
python -m examples.throughput test.txt.gz --prepare /path/to/test-00000-of-00001.parquet
python -m examples.throughput test.txt.gz --output results/profile
python -m examples.throughput_report results/profile
```

The sweep uses batches of 1, 4 and 8 with 64, 512 and 1,536 input tokens. Each trial starts with a fresh KV cache, performs one prefill and runs 32 greedy cached steps regardless of EOS. The timer synchronizes CUDA at the boundaries, excludes one warmup and saves three trials per shape. Prefill requests only the final logit vector when the model exposes `logits_to_keep`. The earlier short runs used full prefill logits. Compare formats inside the same sweep. The batch rate counts every sequence, so a higher total rate can coexist with slower responses for individual requests. These fixed batches exclude queuing and tokenization.

Quality uses 32 evenly spaced windows of 512 next-token predictions from the raw test split joined with two newlines and tokenized without added special tokens. Each window starts with a fresh context. This is sampled perplexity over 16,384 targets per model and format, separate from the timing grid. Checkpoints, token hashes, sample offsets and individual losses are recorded in the JSON. Compare perplexities within each tokenizer. The CSV repeats each format's quality score across shapes. Out-of-memory rows have no speed ratio.

## Experimental Qwen NF4 CUDA backend

The 0.2.0 checkout selects the current GPU architecture at runtime. It requires NVIDIA compute capability 7.5 or newer and an NVRTC build supporting that target. The timings below apply only to the recorded Qwen2.5 runs. See [Qwen3.5 kernel checks](qwen35.md#benchmark-nf4-decode) to test the new path.

Version 0.1.0a8 introduced an opt-in backend for Qwen2.5-1.5B on Linux CUDA devices with compute capability 7.5. One Quadro RTX 8000 run reported 15.7% and 16.0% higher median throughput than its paired stock NF4 measurements at 64 and 512 prompt tokens, using both MLP kernels. This preliminary result comes from console output. The archived three-model results above used stock bitsandbytes in a separate experiment.

Each of the 28 decoder layers has two 1,536 to 8,960 projections in the MLP. During batch-one decoding, one CUDA kernel reads their packed weights, applies group scales, computes both dot products and writes the product of SiLU(gate) and up. A second optional kernel computes the 8,960 to 1,536 down projection. The implementation uses FP32 accumulation and FP16 activations. Differences in accumulation order and rounding can change generated tokens.

Use an unmodified evaluation-mode Transformers Qwen2.5-1.5B loaded entirely on the current GPU with bitsandbytes NF4, uint8 packing, FP32 scales per 64 weights, FP16 compute and double quantization disabled. The original benchmark environment used Torch 2.8.0+cu126, Transformers 5.18.0, bitsandbytes 0.50.2 and `nvidia-cuda-nvrtc-cu12==12.6.77`. The CUDA source ships in the wheel. NVRTC compiles it on first use without nvcc. No CUDA compiler is needed for the ordinary CPU analysis APIs.

```python
import torch
from quantgran import measure_throughput, qwen_nf4_decode

# model and prompt_ids are on one GPU. prompt_ids has shape [1, sequence_length].
baseline = measure_throughput(model, prompt_ids)
with torch.inference_mode(), qwen_nf4_decode(model, custom_down=False) as stats:
    trial = measure_throughput(model, prompt_ids)
print(baseline["decode_tokens_s"], trial["decode_tokens_s"], stats.fused_calls)
```

Set `custom_down=True` to try the second kernel. The context temporarily replaces the MLP forward methods and restores them on exit. Use a dedicated model and CUDA stream. Do not train, move, share or modify the model during the experiment. The implementation bypasses individual projection hooks. Multi-token prompts, batches above one, gradients, other streams and unsupported input layouts use the original path. Unsupported models or failed initialization checks raise an exception before installation.

### Compare the kernels with stock NF4 and FP16

Prepare `test.txt.gz` with the WikiText-2 command above, then run from the source distribution on the GPU host.

```bash
python -m examples.kernel_bench test.txt.gz --output results/kernel.json
```

The experiment checks each layer on a seeded input against stock NF4 before activation. The default experimental cutoffs are 0.005 maximum relative L2 error for checked outputs, mean forward KL at most 0.005 from stock NF4 and at least 95% top-token agreement on the same 64 teacher-forced cached steps. These are short numerical checks. Broader quality evaluation remains necessary.

The JSON compares the fused gate/up path with stock down projection and the two-kernel path. It includes five trials of 32 greedy cached steps for 64- and 512-token prompts, pooled stock NF4 timings from before and after the trials, FP16 timings and repeated layer-5 MLP latency. A positive `change_vs_stock_pct` shows a higher observed median than stock NF4. Check `change_vs_fp16_pct` separately. Layer timings and end-to-end speed can differ because attention, the output head and other work remain unchanged.

### Attention fusion and CUDA graph replay

QuantGran includes an optional single-token QKV kernel that reads the three original packed matrices and their biases and writes one 2,048-element output. A second kernel handles the attention output projection. Transformers still handles rotary embeddings, the KV cache and the attention calculation. Set `custom_attention=True` in `qwen_nf4_decode` to test this combination in eager execution. It requires the original Qwen2 projection layout and FP16 biases.

On one Quadro RTX 8000 the combined kernels improved median decode throughput over stock NF4 by **26.0% and 23.1% with CUDA Graphs enabled on both sides**. The [raw run](../benchmarks/kernels/20261225T054358_608511Z/kernel.json) used alpha 9 with batch size one. The table shows cached tokens per second. Each entry is the median of five 32-step trials after warmup. Eager stock NF4 pools the before and after trials.

| Path | Eager, 64 tokens | Eager, 512 tokens | Replay, 64 tokens | Replay, 512 tokens |
|---|---:|---:|---:|---:|
| FP16 | 35.69 | 35.77 | 114.28 | 102.96 |
| Stock NF4 | 25.61 | 25.65 | 149.91 | 129.68 |
| NF4 + MLP | 29.91 | 29.97 | 175.25 | 150.29 |
| NF4 + MLP + attention | 38.04 | 38.18 | 188.90 | 159.58 |

Adding attention fusion to the MLP kernels raised throughput by 7.8% and 6.2% under replay. The combined path used 1.227 and 1.268 GiB of peak allocated memory, about 57% less than FP16 replay. Its graph setup took 522 and 608 ms, excluded from the steady-state rates along with prefill. The combined NF4 graph agreed with the eager stock NF4 top prediction at all 128 teacher-forced positions. This measures numerical agreement within NF4. Longer task evaluations are still needed.

Rebuild the offline report from the source distribution without a GPU.

```powershell
python -m examples.kernel_report benchmarks/kernels/20261225T054358_608511Z/kernel.json qwen-kernels.html
```

For repeated requests of the same size, `qwen_decode_graph` captures one decode step with a preallocated cache. Use `backend="stock"` for an unmodified model, `"mlp"` for the previous NF4 kernels or `"attention"` for MLP plus attention kernels. Use SDPA or eager full attention. The original timings used an older Transformers release. The context owns the CUDA stream, inference mode and any kernel replacements. Keep all decoder operations inside it.

```python
import torch
from quantgran import qwen_decode_graph

# prompt_ids is an unpadded [1, T] CUDA long tensor, with T >= 2.
with qwen_decode_graph(model, prompt_ids, max_steps=32, backend="attention") as decoder:
    tokens = [decoder.token.clone()]  # first token from prefill
    for _ in range(32):
        tokens.append(decoder.step().clone())
    generated = torch.cat(tokens, dim=1)
    # decoder.prefill(other_ids) resets the cache for another same-length prompt.
```

The output buffers are reused on each step. This fixed-length greedy loop does not stop on EOS. Capture requires extra memory and setup time. For a single short request setup can outweigh any reduction in launch overhead. See the [PyTorch CUDA Graphs guide](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/) for the replay model.

Use the prepared WikiText-2 test file to compare against fresh MLP-only and stock baselines.

```bash
python -m examples.kernel_bench test.txt.gz --optimize --output results/optimized/kernel.json
```

The experiment reports setup time separately from steady-state throughput. Graph replay includes the static cache and a fixed-size attention mask. Compare `attention_graph` with `stock_graph` for the contribution from custom NF4 kernels under replay, with `gate_up_down` for the overall change from the prior implementation, and with `fp16_graph` for the replayed FP16 baseline. Each replay configuration must pass the 64-step logit check against the matching eager precision for its prompt length. Check the JSON for rejected configurations and raw trial variation.

## Compare four-bit methods

QuantGran supports four-bit packing, offline projection comparisons and readers for common packed layouts. For a local Transformers model, put one plain-text passage per line in two separate UTF-8 files. Choose the full parameter names from the JSON scan. This example uses Qwen2.5 names. Run from a source checkout in PowerShell.

```powershell
python -m pip install -e ".[compare]"
quantgran-compare $model --weight model.layers.0.self_attn.q_proj.weight --weight model.layers.5.mlp.up_proj.weight --calibration calibration.txt --evaluation evaluation.txt --json methods.json --html methods.html --max-kl 0.01
```

The command loads the local checkpoint in FP32 on CPU. It captures activations from the original model, packs each selected matrix independently and measures all selected replacements together on the evaluation passages. It keeps the rest of the model unchanged. It rejects identical lines shared between the two files. Use short, independent passages and new output paths. The example KL limit is illustrative. When a limit is given, the report selects the smallest passing payload and breaks storage ties by lower KL.

| Method | Implementation in this release |
|---|---|
| Uniform | Symmetric INT4 with nearest rounding to integer codes from −7 through 7 |
| NF4 | Nearest NF4 level after dividing by the group maximum magnitude. The default uses PyTorch. Install the `nf4` extra and add `--nf4-backend bitsandbytes` to use [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/main/bitsandbytes/functional.py) with uncompressed scales. |
| GPTQ | Local [GPTQ](https://github.com/IST-DASLab/gptq/blob/main/gptq.py) implementation with static symmetric groups, descending activation order, 1% diagonal damping and 128-column error updates. Calibration runs on the original input to each projection. |
| AWQ | Local [activation-aware scaling](https://github.com/mit-han-lab/llm-awq/blob/main/awq/quantize/auto_scale.py) with a 20-step scale search and group clipping. The objective is linear output error. Each projection keeps an explicit inverse rescaling operation instead of changing upstream layers. |

The CLI caps captured calibration positions at 256 per projection by default. Set `--max-tokens` to change it. The evaluator uses complete evaluation lines. The model must fit in memory alongside FP32 reconstructions for the selected projections, activation samples and GPTQ's square input-width matrices. Start with one or two projections. The Python API requires an eager model on one device. QuantGran uses functional replacements, so the original weights stay available after the call.

```python
from quantgran import compare_projections, recommend

# model is an evaluation-mode causal LM. Each sample is an unpadded [1, T] ID tensor.
result = compare_projections(
    model.eval(), ["model.layers.0.self_attn.q_proj.weight"],
    calibration_samples, evaluation_samples, group=64,
)
print(recommend(result["results"], max_kl=0.01))
```

### Pack and restore one matrix

```python
import torch
from quantgran import PackedWeight, pack_weight

w = torch.randn(128, 256)
x = torch.randn(64, 256)  # Replace with observed inputs to this linear layer.
packed = pack_weight(w, "gptq", calibration=x, group=64)
print(packed.payload_bytes, packed.bpw)
packed.save("projection.safetensors")
weight = PackedWeight.load("projection.safetensors").dequantize()
```

The QuantGran v1 format packs two four-bit codes per byte, first column in the high nibble. Each output row uses an FP32 scale per contiguous input group. An input group must be even and divide the width. The optional bitsandbytes path supports powers of two from 64 through 4096. AWQ also stores one FP32 scale per input channel. At group size 64, the packed payload costs **4.5 bits per weight** before AWQ input scales. The earlier scanner's **4.25** estimate assumes FP16 group scales. Neither number includes safetensors headers, runtime memory or unselected weights. QuantGran files store individual projections for analysis. They are not full inference-engine checkpoints.

### Read an exported projection

```python
from quantgran import read_packed_linear

weight = read_packed_linear(
    "path/to/packed-checkpoint", "model.layers.0.self_attn.q_proj", layout="awq-gemm"
)
```

Supply a safetensors file or directory and identify the four-bit layout explicitly. The reader handles int32-packed weights and zeros with floating scales, returning an FP32 matrix shaped [output, input] on CPU. It supports [AWQ GEMM interleaving](https://github.com/casper-hansen/AutoAWQ/blob/main/awq/utils/packing_utils.py), [legacy GPTQ](https://github.com/AutoGPTQ/AutoGPTQ/blob/main/auto_gptq/nn_modules/qlinear/qlinear_cuda.py) (`gptq-v1`, zero points stored minus one) and `gptq-v2` (direct zero points). GPTQ uses `g_idx` if present, otherwise contiguous groups. The reader rejects ambiguous legacy zero-point overflow. It does not infer layouts or support GEMV, Marlin, padded widths or fused kernel-specific buffers. AWQ returns the stored scaled basis. Compare it with matching transformed inputs, since upstream rescaling can change what the matrix represents. Reader tests use constructed packed fixtures.

### Reproduce the four-method check

From the source checkout, set `$model` to the cached Qwen2.5-0.5B-Instruct snapshot below. Run `python -m pip install -e ".[compare,nf4]"` followed by `python -m examples.compare $model check.json --nf4-backend bitsandbytes`. This creates `check.json` and `check.html`. Without the optional dependency, omit the backend flag to run the PyTorch path.

The included run used bitsandbytes 0.51.0 and the two projections in the CLI example. It calibrated on 85 positions and evaluated 77 separate positions, using the four prompts in `examples/validate.py`. Only 5,160,960 weights changed. Every candidate was reconstructed before inference.

| Method | Packed payload in bytes | Forward KL in nats |
|---|---:|---:|
| Uniform | 2,903,040 | 0.002145 |
| NF4 | 2,903,040 | 0.001581 |
| GPTQ | 2,903,040 | 0.012094 |
| AWQ | 2,910,208 | 0.001627 |

This is an integration check. The short calibration and restricted layer selection cannot establish a general ordering, full-model quality, production throughput or peak VRAM.

## How to read the report

- **Relative MSE** is the sum of squared reconstruction errors divided by the original matrix's squared norm. The HTML table ranks matrices by the error reduction from grouping. This is a weight statistic. Causal importance requires a model intervention.
- **Peak index** is the zero-based row and column of a largest absolute weight. A large value alone does not establish a super weight.
- **Estimated bits** uses the ratio of the largest absolute weight to the lower median absolute weight within each scale unit. Compute parameter-weighted mean ratios T for whole matrices and G for 64-input groups. Match typical resolution using `1 + log2(1 + 7*T/G)`. This continuous estimate compares symmetric round-to-nearest grids. It has no built-in guarantee for output KL, task accuracy, GPTQ, AWQ or NF4. The program returns null if any required median is zero.
- **Storage** assumes densely packed codes and one 16-bit scale per unit. Grouped INT4 costs 4 + 16/64 = 4.25 bits per selected weight. Simulations use FP32 arithmetic. They do not pack weights or measure runtime VRAM.

## Learned grids and sparse restoration

The optional scan solves the scalar squared-error partition problem by dynamic programming on the sorted distinct weight values with repetition counts. The solver uses float64 arithmetic and up to 16 centers. It explicitly rejects matrices with more than 65,536 distinct values. Very large dense FP32 matrices may exceed that limit. The default uniform scan remains available.

The diagnostic orients the largest absolute weight toward the positive side. Its extreme set contains weights on that side at or above half the peak. It compares the error saved by giving these values one center with the extra cost of reducing the bulk grid from 16 to 15 centers. A positive margin suggests a level may be available. This test is a heuristic for reaching half the peak. It cannot establish exclusive ownership of a level or downstream importance.

The test abstains on a missing bulk, zero bulk median, overlapping ranges or a peak below twice the Gaussian maximum estimate. The latter threshold is `2 * sqrt(2 * log(max(N, 2))) * median(abs(bulk)) / 0.6745` for N bulk values. The codebook is still fitted when the test abstains.

```python
import torch
from quantgran import inspect_codebook, simulate_codebook

torch.manual_seed(42)
w = torch.randn(128, 128)
w[0, 0] = 20
fit = inspect_codebook(w)
plain = simulate_codebook(w, fit["levels"])
restored = simulate_codebook(w, fit["levels"], ppm=100)
control = simulate_codebook(w, fit["levels"], ppm=100, random_seed=42)
```

The intervention holds centers fixed, restores original checkpoint values and rounds the exception count up per matrix. Magnitude ties use the lowest flat indices. Storage assumes four bits for every weight, 16 centers of 16 bits each, and for an exception-enabled matrix a 32-bit count plus a 32-bit flat index and 16-bit value per exception. It excludes padding, kernel overhead and unscanned parameters. Simulated centers use float32. These are storage projections, not measured file sizes.

### Qwen2.5-0.5B-Instruct on WikiText-2

The fitted grid reached the extreme range in 20 of 141 eligible matrices. The predictor correctly classified 108 misses and 20 reaches. Its remaining 13 predictions all overestimated reach. Always predicting a miss would score 121/141, compared with 128/141 for this test. The other 27 matrices were unscored.

| Trial | Bits per selected weight | Relative weight MSE | Forward KL | Perplexity |
|---|---:|---:|---:|---:|
| Original checkpoint in FP32 | — | 0 | 0 | 16.18 |
| INT4, groups of 64 | 4.250000 | 1.342% | 0.3613 | 21.91 |
| INT4, per output channel | 4.013599 | 3.203% | 1.0855 | 42.74 |
| Learned 16-level grid | 4.000120 | 1.515% | 6.9842 | 13,544.42 |
| Learned + largest 0.001% | 4.000631 | 1.432% | 0.6690 | 26.42 |
| Learned + largest 0.01% | 4.004945 | 1.323% | 0.4282 | 21.83 |
| Learned + random 0.01% | 4.004945 | 1.515% | 6.9800 | 13,491.26 |

Restoring 35,856 high-magnitude weights lowered KL on all 12 articles. The same number of random restorations gave a small change. This comparison uses one random seed. The small difference in perplexity between grouped INT4 and the largest 0.01% trial is insufficient to establish superiority.

The pilot takes 96 next-token positions from the first qualifying paragraph in each of the first 12 qualifying articles, without extra special tokens. These 1,152 positions are a subset of WikiText-2 test. The file digest, row numbers, per-article KL and exploratory 95% paired bootstrap intervals for KL reduction versus the learned grid are in `benchmarks/rescue.json`. Intervals resample those articles 5,000 times with seed 42. They do not cover other models, seed variation or selection across trials.

### Compare loaded models in Python

QuantGran includes a common evaluator. Pass a full-precision reference and candidates you have already loaded, including GPTQ, AWQ, NF4 or uniform variants. Each must support the same token IDs, vocabulary order and context formatting. The evaluator checks the logit shapes. Verify tokenizer identity yourself. The two local variables below are example model objects.

```python
from quantgran import compare_models, recommend

samples = [tokenizer(text, return_tensors="pt").input_ids for text in texts]
comparison = compare_models(
    original.eval(),
    {"candidate": quantized.eval()},
    samples,
    bits_per_weight={"candidate": measured_bpw},
)
print(comparison["results"]["candidate"]["perplexity"])
print(recommend(comparison["results"], max_kl=0.5))
```

Each unpadded integer tensor has shape [1, T] and contributes T−1 positions. The result includes forward KL in nats, perplexity, next-token top-1 accuracy and per-sample totals. Aggregate scores weight each position equally. The evaluator processes one sample at a time and normalizes logits on CPU in blocks of 32 positions. It uses the model's input embedding device where available. For custom runtimes supply a callable accepting `input_ids` and `use_cache=False` and returning raw floating logits shaped [1, T−1, vocabulary] or an object with a `logits` attribute.

Omit `bits_per_weight` for quality-only evaluation. For selection, supply comparable costs including scale, codebook and exception overhead for each candidate. For this loaded-model API, the caller handles loading, backend compatibility and storage measurement.

### Screen measured candidates

```python
from pathlib import Path
import json
from quantgran import recommend

data = json.loads(Path("benchmarks/rescue.json").read_text())
print(recommend(data["results"], max_kl=0.5, max_bpw=4.25))  # top100
print(recommend(data["results"], max_kl=0.4, max_bpw=4.25))  # g64
```

The selector minimizes bits per weight among passing trials. It also accepts `max_perplexity` and returns `None` when none pass. Thresholds here are illustrative. Compare candidates on the same examples and confirm the choice on fresh data. Forward KL measures distribution drift, not task accuracy.

### Probe individual matrices

Use `empirical_fisher(model, calibration, names)` on an eager model in evaluation mode. Each input is an unpadded integer tensor shaped [1, T]. For each example the function differentiates the log probability of the final observed token given its prefix. It squares gradients before averaging. This is an empirical diagonal for observed tokens, distinct from an expectation over model-sampled labels.

`layer_sensitivity(model, evaluation, candidates, fisher=diagonal)` takes a mapping from parameter name to a dictionary of trial names and replacement tensors. It measures each intervention separately using functional calls. It reports per-position KL across the evaluation prefixes and an optional score of half the sum of diagonal entries times squared weight changes. That score is a proxy. Memory grows with selected parameter count and cached reference logits. Run small subsets first. Use independent calibration and evaluation inputs.

The example in `examples/sensitivity.py` chooses two matrices each from the low, middle and high end of peak retention. It uses the final tokens of two calibration prompts and 77 positions on two other prompts. Among these six matrices, replacing layer 21's MLP down projection with the learned grid gave the largest KL (0.3132). The Fisher score was 0.0405. This tiny calibration example illustrates why direct checks matter.

## Reproduce the Qwen smoke test

The checkout includes `benchmarks/qwen.html`, the matrix results in `benchmarks/qwen.json`, and a forward-pass check in `benchmarks/validation.json`. Use the same checkpoint for both commands. The validation script loads a full FP32 model into CPU memory. It uses local files only.

```powershell
python -m pip install -e ".[benchmark]"
$model = Join-Path $HOME ".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
python -m quantgran $model --json scan.json --html report.html --title Qwen2.5-0.5B-Instruct
python -m examples.validate $model scan.json validation.json
```

To reproduce the extended study from the checkout, use the same model and the local [WikiText-2 raw test parquet](https://huggingface.co/datasets/Salesforce/wikitext/tree/00aa25585682d4957f9e86edc73f59be7419af99/wikitext-2-raw-v1). The workflow writes to the bundled benchmark paths. Preserve a copy if you want to compare runs. The recorded run used NumPy 2.4.6 and PyArrow 26.0.1.

```powershell
$wiki = "C:\datasets\wikitext-2-raw-v1\test-00000-of-00001.parquet"
python -m quantgran $model --codebook --json benchmarks/qwen-codebook.json
python -m examples.rescue $model benchmarks/qwen-codebook.json $wiki benchmarks/rescue.json
python -m examples.sensitivity $model benchmarks/qwen-codebook.json benchmarks/sensitivity.json
python -m examples.report
```

The example assumes that [this Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) is cached. The run used Python 3.11.9, PyTorch 2.14.1+cpu, safetensors 0.8.0 and Transformers 5.21.0, with four PyTorch CPU threads. Quantization starts from the original checkpoint for every candidate. Only the 168 selected projections change, covering 357,826,560 weights. Embeddings, normalization, biases and the output head stay at baseline precision.

| Simulated grid | Mean forward KL, nats per position |
|---|---:|
| Grouped INT4, 64 inputs | 0.3661 |
| Per-tensor INT4 | 17.4406 |
| Per-tensor INT5 | 8.8556 |
| Per-tensor INT6 | 1.0209 |
| Per-tensor INT7 | 0.3654 |
| Per-tensor INT8 | 0.1977 |

The scanner estimated **6.88 bits**. For this experiment, a trial passes when its next-token KL from the FP32 baseline is at most twice grouped INT4's KL, or **0.7322** pooled. **7 bits** was the first integer to pass. Interpolating linearly in log KL puts the crossing at **6.32 bits**, an absolute gap of **0.55 bits** from the estimate. Rounding both up hides that discrepancy.

The four short, hand-written inputs in `examples/validate.py` contribute 162 next-token positions. Each prompt is evaluated independently, omitting its final logit. The pooled value weights each position equally. The prose prompt passed at 6 bits and the others at 7 under their own relative thresholds. This small check demonstrates the workflow. It cannot establish generalization, a domain effect or task accuracy.
