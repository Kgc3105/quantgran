# Inference with a loaded decoder

Install with `python -m pip install "quantgran[mixed]==1.14.0"`.
This offline example uses random weights to demonstrate the API.

```python
import torch
import quantgran as qg
from transformers import Qwen2Config, Qwen2ForCausalLM

torch.manual_seed(7)
cfg = Qwen2Config(vocab_size=32, hidden_size=32, num_hidden_layers=1,
                  num_attention_heads=4, num_key_value_heads=2,
                  intermediate_size=64, max_position_embeddings=64)
model = Qwen2ForCausalLM(cfg).eval()
ids = torch.tensor([[1, 2, 3]])
print(qg.detect_hardware(model))
with qg.optimize(model, objective="balanced", new_tokens=4) as engine:
    generated = engine.generate(ids)
    print(engine.summary())
    assert torch.equal(generated, torch.cat(list(engine.stream(ids)), dim=1))
    with engine.session(ids) as session:
        print(session.generate(ids))
```

Use a single eval decoder on CPU or CUDA. Supported text configs include
Qwen2, Qwen3, Qwen3.5 text, Llama, Mistral and the [supported MoE families](moe-speed.md).
Supply one unpadded `[1, length]` torch.long tensor on the embedding device.
Generation returns only new greedy IDs for the requested count, including
tokens after EOS. Close a partially consumed stream before reusing the engine.
Use one request at a time. Keep model weights, dtype and device fixed.

## Selection

- `throughput` (default for optimize) chooses the lowest median warm latency
  across eligible backends that pass the existing output checks.
- `balanced` keeps eager when it fits the tuning budget and the best alternative
  reduces median latency by less than 5%.
- `memory` skips tuning and uses eager. This avoids graph setup without
  guaranteeing minimum memory use.

CPU runs eager. CUDA tuning reserves a margin of 5% of device memory or
256 MiB, whichever is larger. The tuner checks peak PyTorch reservations
after each trial. It can reset peak counters and empty unused allocator
pools. Insufficient headroom skips trials. The estimate cannot prevent OOM.
The engine caches the last measured choice by shape while memory permits.
Use a session for repeated requests of identical shape to amortize graph setup.
First-call benchmarking can cost more than a single eager request.

The hardware snapshot before generation describes the model's device.
After generation the report includes candidates, backend, reason and any
timings. Without a model, `detect_hardware()` reports the current CUDA
device if available, otherwise CPU. The engine does not move or quantize
weights. For checkpoint packing use [the budgeted optimizer](optimizer.md).
For opt-in cache compression and chunking see [prefill](prefill.md).
