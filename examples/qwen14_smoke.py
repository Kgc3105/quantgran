"""Exercise Qwen3-14B layout and cache behavior offline, without loading a checkpoint."""
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from examples.qwen35_smoke import check_cache
from quantgran import qwen_inference
from quantgran.cuda_nf4 import _layout


def main():
    torch.manual_seed(14)
    torch.set_num_threads(2)
    config = Qwen3Config(hidden_size=5120, intermediate_size=17408, num_hidden_layers=40,
                         num_attention_heads=40, num_key_value_heads=8, head_dim=128, vocab_size=151936,
                         attention_bias=False, tie_word_embeddings=False, max_position_embeddings=40960)
    with torch.device("meta"):
        model = Qwen3ForCausalLM(config).eval()
    assert _layout(model) == ("Qwen3MLP", "14")
    assert sum(w.numel() for w in model.parameters()) == 14768307200
    for kind in ("sdpa", "eager"):
        tiny = Qwen3Config(vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                           num_attention_heads=4, num_key_value_heads=2, head_dim=32,
                           attn_implementation=kind, max_position_embeddings=1024)
        model = Qwen3ForCausalLM(tiny).eval()
        for n in (64, 512):
            result = check_cache(model, n, 64)
            print(kind, result)
            assert result["positions"] == result["top1_matches"]
            ids = torch.randint(256, (1, n))
            with qwen_inference(model, ids, new_tokens=6) as session:
                expected = model.generate(ids, max_new_tokens=6, do_sample=False, eos_token_id=None,
                                          pad_token_id=0, attention_mask=torch.ones_like(ids))
                torch.testing.assert_close(session.generate(ids), expected[:, n:])


if __name__ == "__main__":
    main()
