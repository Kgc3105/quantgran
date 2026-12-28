# Decoder and GPU compatibility

Use the current source checkout for these features. Install PyTorch first, then run
`python -m pip install ".[gpu]"` for NVIDIA inference. The scanner uses the base install.

| Decoder family | Header planning and scans | Eager and stock graph candidates | Experimental fused NF4 shapes |
| --- | --- | --- | --- |
| Qwen2 / Qwen2.5 | Yes | Full attention for graphs | Qwen2.5-1.5B |
| Qwen3 | Yes | Full attention for graphs | Qwen3-14B |
| Qwen3.5 | Text projections | Hybrid text decoder | Qwen3.5-4B |
| Llama | Yes | Full attention | Llama 3 8B layout |
| Mistral | Yes | Graph must fit the attention window | Mistral 7B layout |
| [Qwen3 and Qwen3.5 MoE](moe.md) | Yes, including individual experts | Eager, plus packed graph replay for Qwen3-MoE | [Top-eight grouped experts and prefill](moe-speed.md) |
| [Qwen2-MoE and Mixtral](moe.md) | Yes, including individual experts | Eager only | None |

`plan_model` and `analyze_model` accept local safetensors directories or public Hugging Face model IDs.
Use local files for gated checkpoints. The scanner requires dense floating-point matrices with input widths
divisible by 64. It expects separate gate, up, down, query, key, value and output projections on
ordinary decoder layers. It also recognizes Qwen3.5 linear attention and supported expert stacks.
Already packed checkpoints are outside the scanner's scope.

```python
from quantgran import plan_model, analyze_model

plan_model("./checkpoint", memory_budget="6GiB").show()
analyze_model("./checkpoint", layers=[0], components=["mlp"]).show()
```

## Select a backend

Pass an idle eval-mode causal LM and one unpadded prompt on the embedding device.
Sessions generate a fixed count of new greedy tokens, even after EOS. Keep the prompt length fixed.

```python
from quantgran import inference_options, inference_session

print(inference_options(model, prompt_ids, new_tokens=33))
with inference_session(model, prompt_ids, new_tokens=33) as session:
    print(session.backend, session.measurements)
    output = session.generate(prompt_ids)
```

`qwen_inference` remains available. The options report screens the device, layout and context.
Automatic selection measures eligible paths on the current device. It compares up to 32
teacher-forced decode steps with eager inference, checks prefill and cache reset, and skips failures.
The selected path minimizes median warm request latency including prefill. Explicit backends bypass
automatic comparison. On CPU or ROCm the automatic path uses eager PyTorch.

For packed MoE, [session selection](moe-speed.md) can time grouped expert execution,
FP16 attention caching and, for Qwen3-MoE, full-model graph replay. For manual
control, `moe_decode` can accelerate supported layers inside an eager session.
The following requirements apply to dense decoders. Replay uses a single NVIDIA
device and SDPA or eager attention. Fused execution additionally
needs compute capability 7.5 or higher, matching NVRTC, bitsandbytes NF4 with 64 weights per
FP32 scale, FP16 compute, uint8 storage and no double quantization. The shared Llama and Mistral
kernels expect 32 layers, 4096 hidden units, a 14336-wide SiLU MLP, 32 query heads and 8 KV
heads of width 128, with bias-free projections. Other shapes can still use eager or stock replay.

## Check the installation

```sh
python -m quantgran.gpu_check
python -m quantgran.gpu_check --sm 75 80 86 89 90 100 120
python -m examples.architecture_smoke
python -m examples.qwen35_kernels --gqa --output results/gqa.json
```

The first command checks compilation for visible NVIDIA GPUs. The second targets SM numbers
offline and accepts `--nvrtc` with a path to a local NVRTC library. The third tests small random
Llama and Mistral models on CPU. The last requires an NVIDIA GPU, compares random NF4 projections
to bitsandbytes and records raw timings. No checkpoint download is needed. Compilation alone
provides no evidence about runtime accuracy or speed on another device. Validate your full model
on representative prompts before deployment.

## Verify another NVIDIA GPU

Use the installed wheel and a CUDA-enabled PyTorch build with matching NVRTC.
No model files or bitsandbytes are required for this check.

```sh
python -m quantgran.gpu_check --run --output gpu-check.json
```

This compiles the combined sources and launches four NF4 output projections
on each visible NVIDIA GPU. The check compares synthetic outputs with
PyTorch using the same packed weights and FP16 inputs. Each relative L2
error must be finite and at most 0.005. A kernel failure, compiler failure
or absence of a device returns a nonzero exit status. Check `mode` is
`runtime`, inspect each device's `passed` flag and keep the JSON with the
device name and capability. The output file must be new.

The [release candidate's offline report](../benchmarks/cuda-compile-rc2.json)
records successful NVRTC 12.9.86 compilation for SM 75, 80, 86, 89, 90, 100
and 120. All seven targets were compiled on a CPU machine. On a Quadro
RTX 8000 (SM 75), [all four runtime projections passed](../benchmarks/cuda-runtime-rc2.json).
The largest relative L2 error was 0.000326. The same GPU also ran a
[Qwen3.5-4B comparison](validation.md#warm-gpu-requests). The other six
targets have compilation results only. Full-model performance, MoE kernels,
CUDA Graph replay and peak memory need separate measurements on each device.
