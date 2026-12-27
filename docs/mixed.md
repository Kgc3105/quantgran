# Mixed-precision checkpoint export

QuantGran can measure, pack and restore local [dense checkpoints](compatibility.md)
and supported [mixture-of-experts models](moe.md). Use an unquantized FP16,
BF16 or FP32 safetensors directory with `config.json`. Keep the source files
unchanged while planning and exporting. The planner reads every selected weight on CPU.

## Try an export

Run these commands from a source checkout. Choose fresh output paths.

```sh
python -m pip install .
python -m quantgran.mixed_cli plan ./checkpoint --memory-budget 6GiB --json plan.json
python -m quantgran.mixed_cli export ./checkpoint ./packed --memory-budget 6GiB
python -m quantgran.mixed_cli restore ./packed ./reconstructed
```

The equivalent installed command is `quantgran-mixed`. The budget here is an example.
In Python you can give a positive integer byte count or a string with GB or GiB units.
The CLI expects units. Set `--threads` to change the default of four CPU threads.
For large exports, pass `progress=callback` to `plan_mixed` or `export_mixed`.
The callback receives `(stage, done, total)`. The `measure` stage counts
projections. The `encode` stage counts all exported tensors and expert slices,
including tensors kept at their original precision. The export is ready for use
when `export_mixed` returns.

```python
from quantgran import plan_mixed, export_mixed, restore_mixed

# Choose the cheapest format for each matrix under a 1% weight error limit.
preview = plan_mixed("./checkpoint", max_relative_mse=0.01)
print(preview["counts"], preview["payload_bytes"])
for row in preview["rows"][:3]:
    print(row["name"], row["method"], row["relative_mse"])

# Alternatively, impose both constraints. Export measures the source again.
report = export_mixed("./checkpoint", "./mixed-model",
                      memory_budget="6GiB", max_relative_mse=0.01)
restore_mixed("./mixed-model", "./dense-model")
```

Supply at least one of the two constraints. If no combination fits, QuantGran
raises a size error. Export and restoration stage files in a temporary directory
and leave existing destinations alone.

## What the planner optimizes

Each decoder projection gets four candidates. The three packed formats use
one FP32 scale per 64 input weights per row. The header-only `plan_model`
estimate assumes FP16 scales, so use `plan_mixed` for this exporter.

| Format in the plan | Storage per weight | Encoding |
| --- | ---: | --- |
| `uniform` | 4.5 bits | Symmetric INT4 with signed values from -7 to 7 |
| `nf4` | 4.5 bits | NF4 codebook |
| `int8` | 8.5 bits | Symmetric INT8 with signed values from -127 to 127 |
| `original` | 16 or 32 bits | Unchanged checkpoint tensor |

For each choice, the planner decodes into the original dtype and measures
squared reconstruction error. Relative MSE divides that sum by the original
matrix's squared norm. A zero matrix has zero error. Embeddings, output heads,
biases, norms and tensors outside the selected projections retain their original
precision. The budget includes those tensors, packed codes and scales. File headers,
tokenizer assets, activations, temporary weights and KV caches are excluded.

The planner starts with the cheapest passing choice for each projection,
breaking equal costs by lower error. With a budget it then spends remaining
bytes on the largest available reduction in total squared error per extra byte.
For MoE checkpoints, an optional [routing profile](moe.md#allocate-precision-using-observed-traffic)
weights these reductions by estimated expert use. Every matrix must still meet the error limit.
This greedy rule can leave space unused and has no global optimality guarantee.
It does not estimate language-model accuracy or latency.

## Load and verify

Install the optional dependencies with `python -m pip install ".[mixed]"`.

```python
import torch
from transformers import AutoModelForCausalLM
from quantgran import compare_models, load_mixed

packed = load_mixed("./packed", device="cpu")
ids = torch.tensor([[1, 2, 3, 4]])
with torch.inference_mode():
    logits = packed(input_ids=ids).logits

# On a machine with enough memory, compare with the original floating model.
original = AutoModelForCausalLM.from_pretrained(
    "./checkpoint", local_files_only=True, trust_remote_code=False,
    use_safetensors=True, dtype="auto"
).eval()
print(compare_models(original, {"packed": packed}, [ids])["results"]["packed"])
```

Use representative held-out prompts and the original tokenizer for a real
evaluation. The example IDs above only exercise the API. `load_mixed` provides
eager reference inference. It stores packed projections as buffers and
reconstructs blocks during each forward pass. Expect overhead.
To use [grouped MoE decode](moe-decode.md) or [MoE session backends](moe-speed.md), load on CUDA with
`compute_dtype=torch.float16`. This converts the working model and leaves
the files unchanged. It preserves FP32 scales and NF4 tables. Avoid calling
`model.half()` on a packed model because it also converts those buffers.
Evaluate any change of compute precision for overflow and quality loss.

The packed directory contains `quantgran.json` with the plan and tensor map,
`quantgran-*.safetensors` shards, the original config and recognized tokenizer
and processor assets. Load it with QuantGran. For standard Transformers workflows
use the reconstructed directory, which holds full-width tensors with the
quantization error still present. Keep the original files to recover the original
values. For multimodal Qwen3.5, direct loading uses the text decoder only.
Restoration retains vision and other stored tensors. Custom Python files are never copied.

## Reproduce the CPU checks

Run `python -m examples.mixed_smoke --json my-results.json`. The
[recorded results](../benchmarks/mixed-smoke.json) cover tiny random models.
The script compares direct loading against the reconstructed model for logits
and four greedy tokens, then measures forward KL against the original model
on eight next-token positions. These checks exercise serialization and computation.
Use your own checkpoint and evaluation set for deployment decisions.
