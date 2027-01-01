"""A five-part offline CPU demonstration. Run with python -m examples.explain_quantgran."""
import torch
from transformers import LlamaConfig, LlamaForCausalLM

import quantgran as qg


def main():
    torch.manual_seed(3105)
    torch.set_num_threads(2)
    print("QuantGran", qg.__version__, "| Synthetic examples, no pretrained weights")
    print("\n1. Why split weights into groups?")
    w = torch.ones(1, 128)
    w[0, 0] = 70
    stats = qg.inspect_matrix(w)
    for key in ("tensor", "g64"):
        print(f"{key:8}  {stats[key]['zero_fraction']:.1%} of reconstructed weights are zero")
    print("Minimum width at 1% relative MSE:", qg.minimum_bits(w, max_relative_mse=.01))

    print("\n2. Does lower weight error cost more storage?")
    sample = torch.randn(128, 128)
    standard = qg.pack_weight(sample, "uniform")
    refined = qg.pack_weight(sample, "uniform", refine_scales=True)
    for label, packed in (("Standard", standard), ("Refined", refined)):
        mse = (sample - packed.dequantize()).square().mean().item()
        print(f"{label:8}  MSE {mse:.6f}  {packed.bpw:.2f} bits/weight  {packed.payload_bytes:,} bytes")

    print("\n3. How do we test a single layer?")
    config = LlamaConfig(vocab_size=256, hidden_size=128, intermediate_size=256,
                         num_hidden_layers=2, num_attention_heads=2,
                         num_key_value_heads=1, max_position_embeddings=512)
    model = LlamaForCausalLM(config).eval()
    name = "model.layers.0.mlp.down_proj.weight"
    matrix = dict(model.named_parameters())[name]
    calibration = [torch.randint(0, 256, (1, 24)) for _ in range(3)]
    fisher = qg.empirical_fisher(model, calibration, [name])
    trials = {name: {f"{b} bits": qg.simulate(matrix, bits=b, group=64) for b in (4, 8)}}
    for row in qg.layer_sensitivity(model, calibration, trials, fisher=fisher):
        # FP32 round-off may give a tiny negative KL for near-identical distributions.
        kl = f"{row['kl']:.3g}" if abs(row["kl"]) >= 1e-7 else "below 1e-7 (check rounding)"
        print(row["trial"], "| KL", kl, "| Fisher estimate", f"{row['fisher_score']:.3g}")

    print("\n4. What did the loader choose?")
    validation = [torch.randint(0, 256, (1, 96)) for _ in range(2)]
    # Permit original weights and KV so that a fully uncompressed fallback exists.
    with qg.load(model, device="cpu", objective="memory", prefill="full",
                 max_context=256, validation=validation, max_perplexity_increase=.05) as run:
        report = run.summary()
        for attempt in report["validation"]["attempts"]:
            delta = attempt["perplexity_increase"]
            print(attempt["weights"], attempt["kv_cache"],
                  "unscorable" if delta is None else f"PPL change {delta:+.2%}",
                  attempt["rejected"] or "accepted")
        print("Estimated bytes:", report["plan"]["estimated_bytes"])

        print("\n5. Are streaming and generation consistent?")
        prompt = torch.arange(80)[None, :]
        options = dict(max_new_tokens=8, stop_on_eos=False)
        direct = run.generate(prompt, **options)
        streamed = torch.cat(list(run.stream(prompt, **options)), dim=1)
        if not torch.equal(direct, streamed):
            raise RuntimeError("Streaming and generation disagree")
        print("Backend:", run.summary()["backend"], "| Matching IDs:", direct.tolist()[0])
    print("These random tokens demonstrate behavior only. Use real text to assess language quality.")


if __name__ == "__main__":
    main()
