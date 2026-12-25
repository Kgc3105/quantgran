"""Offline Qwen3.5 integration test with small random weights and CPU inputs."""

from pathlib import Path
import tempfile

import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

import quantgran as qg
from examples.gpu import probe_names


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
    print("Qwen3.5 integration passed with random weights, 15 projections and two attention types")


if __name__ == "__main__":
    main()
