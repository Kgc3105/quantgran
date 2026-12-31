"""Checkpoint-free CPU boundary check. Never use these numbers to predict GPU speed."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import Qwen3Config, Qwen3ForCausalLM
import quantgran as qg


@torch.inference_mode()
def run():
    torch.manual_seed(1110)
    cfg = Qwen3Config(vocab_size=512, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=1, num_key_value_heads=1, num_attention_heads=1, head_dim=64,
                      max_position_embeddings=40960, attn_implementation="sdpa")
    model = qg.pack_int4_model(Qwen3ForCausalLM(cfg).eval().float())
    result = dict(version=qg.__version__, torch=str(torch.__version__), device="cpu", seed=1110,
                  pretrained=False, model="one-layer random Qwen3, FP32 compute", cases=[])
    for length in (8192, 16384, 32768):
        ids = torch.randint(0, 512, (1, length))
        # Force the memory-efficient CPU implementation for causal prefill.
        # The single full-attention head needs no grouped attention expansion.
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION), qg.kv_session(
                model, ids, new_tokens=1024, config=qg.KVConfig(8, 4, 64)) as session:
            output = session.generate(ids)
            kv = session.measurements["kv"]
            tokens = length + 1023
            expected = (tokens-64)*(64+32+8) + 64*64*8
            if (output.shape != (1, 1024) or not ((output >= 0) & (output < 512)).all()
                    or kv["tokens"] != tokens or kv["stored_bytes"] != expected):
                raise RuntimeError("Invalid cache accounting or token stream")
            row = dict(prompt=length, generated=output.numel(), cache_tokens=tokens,
                       original_bytes=kv["original_bytes"], stored_bytes=expected,
                       milestone_ids=[output[0,i-1].item() for i in (256, 512, 1024)])
            result["cases"].append(row)
            print(row, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_bytes((json.dumps(run(), indent=2)+"\n").encode())
