"""Offline Qwen3.5 integration test with small random weights and CPU inputs."""

from pathlib import Path
import tempfile

import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

import quantgran as qg
from examples.gpu import probe_names
from quantgran.decode_graph import _DecodeState


@torch.inference_mode()
def check_cache(model, length=8, steps=4):
    """Compare reusable static and fresh dynamic caches across distinct prompts on CPU."""
    prompts = torch.randint(model.config.vocab_size, (2, length + steps))
    state = _DecodeState(model, prompts[:1, :length], steps)
    max_error = 0.0
    matches = 0
    for index in (0, 1, 0):
        ids = prompts[index:index + 1]
        prompt = ids[:, :length]
        ref = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
        torch.testing.assert_close(state.prefill(prompt), ref.logits[:, -1].argmax(-1, keepdim=True))
        for i in range(length, length + steps):
            token = ids[:, i:i + 1]
            ref = model(input_ids=token, past_key_values=ref.past_key_values, use_cache=True)
            state.step(token)
            expected = ref.logits[:, -1]
            torch.testing.assert_close(state.logits, expected, atol=1e-5, rtol=1e-4)
            max_error = max(max_error, (state.logits - expected).abs().max().item())
            matches += int(state.token.item() == expected.argmax(-1).item())
    return dict(prompt_length=length, positions=3 * steps, top1_matches=matches, max_error=max_error)


def main():
    torch.manual_seed(2026)
    torch.set_num_threads(2)
    config = Qwen3_5TextConfig(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=32,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=32,
        linear_value_head_dim=32, layer_types=["linear_attention", "full_attention"],
        max_position_embeddings=256,
    )
    model = Qwen3_5ForCausalLM(config).eval()
    with tempfile.TemporaryDirectory() as directory:
        model.save_pretrained(directory)
        scan = qg.analyze_model(Path(directory), max_relative_mse=0.01)
        assert scan["matrices"] == scan["projection_count"] == 15
    names = probe_names(model)
    calibration = [torch.tensor([[1, 2, 3, 4, 5, 6]])]
    evaluation = [torch.tensor([[6, 4, 1, 5, 2, 3]])]
    comparison = qg.compare_projections(model, names, calibration, evaluation)
    assert set(comparison["results"]) == {"uniform", "nf4", "awq", "gptq"}
    fisher = qg.empirical_fisher(model, calibration, names)
    trials = {name: {"int4": qg.simulate(model.get_parameter(name), group=64)} for name in names}
    rows = qg.layer_sensitivity(model, evaluation, trials, fisher=fisher)
    assert len(rows) == 2 and all(torch.isfinite(torch.tensor([r["kl"], r["fisher_score"]])).all() for r in rows)
    print("CPU static cache", check_cache(model))
    with qg.qwen_inference(model, calibration[0], new_tokens=4) as session:
        for ids in (calibration[0], evaluation[0], calibration[0]):
            reference = model.generate(ids, max_new_tokens=4, do_sample=False, eos_token_id=None,
                                       pad_token_id=0, attention_mask=torch.ones_like(ids))
            torch.testing.assert_close(session.generate(ids), reference[:, ids.shape[1]:])
    print("Qwen3.5 integration passed with random weights, 15 projections and two attention types")


if __name__ == "__main__":
    main()
