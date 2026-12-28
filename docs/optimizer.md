# Optimize a local decoder

Install the development checkout with `python -m pip install ".[mixed]"`. Use
a local unquantized safetensors directory, a model ID already in your Hugging
Face cache, or a QuantGran mixed export. Cached IDs never trigger a download.
Supply a revision to select a cached snapshot.

## Check fit first

```sh
python -m quantgran.optimize_cli ./checkpoint --device cuda --memory-budget 24GiB --prompt-tokens 512 --new-tokens 32 --plan
```

This reads tensor headers or the packed manifest. It works on a CPU laptop
when planning for a CUDA machine. The budget includes the tensor payload,
FP32 scale and codebook storage, the KV cache, hybrid recurrent state, an
estimate of live activations and scratch memory, and a reserve for allocator
overhead. The default reserve on CUDA is the larger of 512 MiB or 10% of
the budget. On CPU it is 128 MiB. Override it with `--headroom 2GiB`.

For standard attention, the KV estimate in bytes is
`2 × batch × attention layers × (prompt + new tokens − 1) × KV heads × head width × element bytes`.
Sliding layers count the full context conservatively. For linear attention
the estimator adds the convolution history and FP32 recurrent state instead.
The workspace includes one layer of live activations, a full score matrix,
64 MiB of decoding scratch and last-token logits. Actual implementations can
use different workspaces. Use the same `batch_size` in `plan_runtime` and
`optimize` to plan for simultaneous requests.

Read `fits` before exporting. On a source model, `minimum_payload_bytes` uses
four-bit codes with one FP32 scale per 64 weights and retained tensors at
their source dtype. `payload_budget_bytes` is the upper bound available to
the allocator after runtime overhead. On an export, `payload_bytes` is the
recorded payload. `estimated_bytes` includes an eligible attention cache
when it fits. For CPU expansion add `cpu_cache_bytes` to the estimate and
check `cpu_cache_fits`. A source can be feasible at four bits and still
fail a strict weight error requirement.

The estimate is a target for generation on an idle device. It cannot cap
allocator behavior, other processes, host RAM for the source, or validation
logits. CUDA tuning resets peak statistics, frees unused allocator blocks
between candidates and checks PyTorch peak reserved bytes. Tuning may
temporarily exceed the target. Driver allocations are outside PyTorch's
memory counters. Keep free space for the export and model loading.

## Pack, validate and generate

```sh
python -m quantgran.optimize_cli ./checkpoint --device cuda --memory-budget 24GiB --prompt "Explain sparse routing." --prompt-tokens 512 --new-tokens 32 --destination ./packed --validation-text evaluation.txt --max-accuracy-loss 0.01 --json run.json
```

The prompt determines the actual request shape. The declared capacity is
the maximum prompt length. The optimizer refuses larger prompts. A fresh
destination is required. Omit it for a temporary export. Reuse an existing
export by passing its directory in place of `./checkpoint` and omitting
`--destination`. In that case validation requires `--reference ./checkpoint`.

```python
import quantgran as qg

with qg.optimize("./packed", memory_budget="24GiB", device="cuda",
                 prompt_tokens=512, new_tokens=32) as model:
    print(model.generate("Explain sparse routing."))
    print(model.report["selections"])

    with model.session("What is a KV cache?") as (session, ids):
        print(session.backend)
        for token in session.stream(ids):
            print(token.item(), flush=True)
```

Strings use the checkpoint tokenizer without a chat template. Tensor input
must contain unpadded long IDs shaped `[1, length]`. The return is only the
new text or IDs. Generation is greedy and uses the requested token count
through EOS. Reuse a session for repeated requests of the same shape to
amortize setup. The handle caches the selected backend by prompt length.
Opening a new session recreates the cached weights or graph.

## Generate a batch

Set `batch_size` to the maximum number of prompts processed together.
The default is one. `generate_batch` splits a longer list into consecutive
groups and returns one result per input in the original order.

```python
import quantgran as qg

with qg.optimize("./packed", device="cpu", memory_budget="8GiB",
                 prompt_tokens=128, new_tokens=32, batch_size=2) as model:
    replies = model.generate_batch(
        ["What is INT4?", "Explain the memory cost of attention.", "What is a router?"],
        new_tokens=[8, 32, 16],
    )
```

Each prompt must fit `prompt_tokens`. Each response limit must be between
one and the planned `new_tokens`. Omit the limit to use the planned count
or pass one integer for every row. Supply `eos_token_id` as an ID or list
of IDs to stop each row at its first matching token. The default runs to
the requested length. Returned token tensors include the stop token.
Text decoding skips special tokens.

The batch path uses eager PyTorch with a fresh KV cache for each group.
It left pads to the longest prompt in that group, masks padding and tracks
logical positions per row. Finished rows are masked until the last one
finishes. It does not refill those rows or tune single-token CUDA kernels.
For lower padding overhead group similar lengths yourself. The separate
`generate` and `session` methods keep their single-request behavior.

Repeat `--prompt` to get a JSON array on standard output. A single prompt
still prints plain text. `--eos-token-id` is repeatable. The CLI uses one
output limit for all rows.

```sh
python -m quantgran.optimize_cli ./packed --device cpu --memory-budget 8GiB --batch-size 2 --prompt-tokens 128 --new-tokens 32 --prompt "What is INT4?" --prompt "Explain a KV cache."
```

Run `python -m examples.batch_smoke` to compare single and batched predictions
with tiny synthetic Qwen2, Llama, Mistral, Qwen3-MoE, Qwen3.5 and Qwen3.5-MoE
decoders. This CPU test checks token agreement and independent stopping.
It makes no performance claim.

## Selection and accuracy

- With `objective="throughput"` the existing mixed allocator starts with the
  cheapest passing option per matrix. It spends the remaining payload budget
  on lower measured weight error. A routing profile can prioritize frequently
  selected experts. On eligible GPUs, the plan reserves room to cache attention
  projections. Backend selection then minimizes median warm request time on
  this one export. This is a heuristic, with no global speed guarantee.
- With `objective="memory"` the allocator stops at the cheapest passing
  choices and excludes expanded weight caches. Set `max_relative_mse` to
  control reconstruction error per projection. The error and accuracy
  requirements are separate.
- A requested `max_accuracy_loss` needs a nonempty validation set. In Python
  pass `validation=[ids1, ids2, ...]`, with each sample shaped `[1, T]` for
  2 through `prompt_tokens + 1` tokens. The CLI splits a UTF-8 file into
  adjacent windows with disjoint prediction targets. The check compares
  pooled next-token hits against the unquantized CPU reference and reports
  perplexity and forward KL. A limit of 0.01 allows one percentage point of
  absolute loss. It rejects a failing export before saving it. Use separate
  data for final testing. This checks packed eager inference before kernel
  selection and only applies to the supplied samples.
- CUDA uses FP16 compute. The [MoE selection checks](moe-speed.md) cover
  grouped experts, attention caching and graph replay where eligible.
  Unsupported models stay on the packed eager path. For CPU throughput,
  a packed model with enough headroom can compare eager unpacking against
  `cpu_cached`. This path keeps the codes and adds a full-width copy of
  each packed projection for the session. Its setup and the reference
  measurements can be expensive. CPU throughputs depend on hardware and
  thread count. Use `model.report` to inspect raw measurements and rejections.

Run `python -m examples.optimizer_smoke` to test both dense and routed
models offline. See [release checks](validation.md) for recorded experiments.
