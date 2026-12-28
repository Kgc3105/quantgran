"""Run the optimizer end to end with tiny offline dense and MoE models."""
from pathlib import Path
import tempfile

import torch
from transformers import AutoModelForCausalLM, Qwen2Config, Qwen3MoeConfig
from examples.moe_smoke import tiny
from quantgran import optimize, plan_runtime


def main():
    torch.set_num_threads(2)
    torch.manual_seed(17)
    configs = [Qwen2Config(vocab_size=128, hidden_size=128, num_attention_heads=4, num_key_value_heads=2,
                           num_hidden_layers=2, intermediate_size=256, max_position_embeddings=128),
               tiny(Qwen3MoeConfig)]
    with tempfile.TemporaryDirectory() as work:
        for cfg in configs:
            src = Path(work)/cfg.model_type
            packed = src.with_name(src.name + "-packed")
            model = AutoModelForCausalLM.from_config(cfg).bfloat16().eval()
            model.save_pretrained(src)
            opts = dict(device="cpu", memory_budget="1GiB", prompt_tokens=32, new_tokens=4)
            ids = torch.randint(0,128,(1,12))
            samples = [torch.randint(0,128,(1,33)) for _ in range(2)]
            estimate = plan_runtime(src, **opts)
            with optimize(src, destination=packed, objective="memory", max_accuracy_loss=1,
                          validation=samples, **opts) as opt:
                assert opt.report["quality"]["positions"] == 64
                assert opt.report["runtime"]["payload_bytes"] == estimate["minimum_payload_bytes"]
                expected = opt.generate(ids)
            with optimize(packed, **opts) as opt:
                assert opt.report["reused"]
                with opt.session(ids) as (session, tokens):
                    streamed = torch.cat(list(session.stream(tokens)), dim=1)
                assert torch.equal(streamed,expected)
            print(cfg.model_type, "export, validation, load and streaming passed")


if __name__ == "__main__":
    main()
