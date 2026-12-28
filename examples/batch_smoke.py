"""Offline batch checks on tiny synthetic packed decoders. No network or checkpoint needed."""
from pathlib import Path
import tempfile

import torch
from transformers import (AutoModelForCausalLM, LlamaConfig, MistralConfig, Qwen2Config,
                          Qwen3MoeConfig, Qwen3_5TextConfig, Qwen3_5MoeTextConfig)

from examples.moe_smoke import tiny
from quantgran import optimize


def check(cfg, root):
    folder = root / cfg.model_type
    model = AutoModelForCausalLM.from_config(cfg).eval()
    model.save_pretrained(folder)
    prompts = [torch.randint(0, 128, (1, n)) for n in (2, 9, 5, 1, 5)]
    limits = [4, 2, 1, 3, 4]
    with optimize(folder, device="cpu", objective="memory", memory_budget="1GiB",
                  prompt_tokens=12, new_tokens=4, batch_size=3) as handle:
        expected = [handle.generate(p)[:, :n] for p, n in zip(prompts, limits)]
        results = handle.generate_batch(prompts, new_tokens=limits)
        assert len(results) == len(expected)
        for row, single in zip(results, expected):
            torch.testing.assert_close(row, single)
        stop = int(expected[0][0, 0])
        stopped = handle.generate_batch(prompts, new_tokens=limits, eos_token_id=stop)
        for row, single in zip(stopped, expected):
            hits = (single[0] == stop).nonzero()
            end = int(hits[0, 0]) + 1 if len(hits) else single.size(1)
            torch.testing.assert_close(row, single[:, :end])
        print(cfg.model_type, "variable lengths, per-row stopping and cache reuse passed", flush=True)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(29)
    opts = dict(vocab_size=128, hidden_size=128, intermediate_size=128, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    configs = [Qwen2Config(**opts), LlamaConfig(**opts), MistralConfig(**opts, sliding_window=32),
               tiny(Qwen3MoeConfig),
               Qwen3_5TextConfig(**opts, head_dim=32, linear_num_key_heads=2, linear_num_value_heads=2,
                                 linear_key_head_dim=32, linear_value_head_dim=32,
                                 layer_types=["linear_attention", "full_attention"]),
               tiny(Qwen3_5MoeTextConfig)]
    with tempfile.TemporaryDirectory() as directory:
        for cfg in configs:
            check(cfg, Path(directory))


if __name__ == "__main__":
    main()
