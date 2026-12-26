"""Offline CPU tests of tiny Llama and Mistral decoders, plus full-size layouts on meta."""
import tempfile

import torch
from transformers import LlamaConfig, LlamaForCausalLM, MistralConfig, MistralForCausalLM

from examples.qwen35_smoke import check_cache
from quantgran import analyze_model, inference_options, inference_session
from quantgran.cuda_nf4 import _layout


def main():
    torch.manual_seed(41)
    torch.set_num_threads(2)
    for config, cls in ((LlamaConfig, LlamaForCausalLM), (MistralConfig, MistralForCausalLM)):
        full = config(hidden_size=4096, intermediate_size=14336, num_hidden_layers=32,
                      num_attention_heads=32, num_key_value_heads=8, head_dim=128)
        with torch.device("meta"):
            model = cls(full).eval()
        mlp_class, suffix = _layout(model)
        assert suffix == "4096"
        assert all(type(layer.mlp).__name__ == mlp_class for layer in model.model.layers)
        for kind in ("sdpa", "eager"):
            opts = dict(sliding_window=64) if cls is MistralForCausalLM else {}
            cfg = config(hidden_size=64, intermediate_size=128, num_hidden_layers=2, vocab_size=128,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                         max_position_embeddings=128, attn_implementation=kind, **opts)
            model = cls(cfg).eval()
            with tempfile.TemporaryDirectory() as folder:
                model.save_pretrained(folder)
                scan = analyze_model(folder)
                assert scan["projection_count"] == scan["matrices"] == 14
            ids = torch.tensor([[3, 2, 1, 5]])
            assert inference_options(model, ids)["candidates"] == ["eager"]
            with inference_session(model, ids, new_tokens=4) as session:
                for x in (ids, ids.flip(1), ids):
                    expected = model.generate(x, max_new_tokens=4, do_sample=False, eos_token_id=None,
                                              pad_token_id=0, attention_mask=torch.ones_like(x))
                    torch.testing.assert_close(session.generate(x), expected[:, x.size(1):])
            print(cfg.model_type, kind, check_cache(model, length=16, steps=8), flush=True)


if __name__ == "__main__":
    main()
