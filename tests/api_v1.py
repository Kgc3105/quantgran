"""Existing import paths and call signatures recorded from the 1.0.0.dev0 wheel."""

CALLS = {
    "DEFAULT_PATTERN": '',
    "ModelReport": '',
    "ModelReport.show": '(self)',
    "OptimizedModel": '',
    "OptimizedModel.__enter__": '(self)',
    "OptimizedModel.__exit__": '(self, *_)',
    "OptimizedModel.close": '(self)',
    "OptimizedModel.generate": '(self, prompt)',
    "OptimizedModel.session": '(self, prompt)',
    "PackedWeight": '(method, codes, scales, input_scale=None)',
    "PackedWeight.dequantize": '(self)',
    "PackedWeight.load": '(path)',
    "PackedWeight.save": '(self, path)',
    "Session.generate": '(self, prompt)',
    "Session.stream": '(self, prompt)',
    "__version__": '',
    "analyze": '(items, *, codebook=False, max_relative_mse=None)',
    "analyze_model": "(model, *, layers=None, components=None, experts=None, memory_budget=None, revision=None, max_relative_mse=None, device='cpu', codebook=False)",
    "benchmark_moe": '(model, samples, *, steps=16, repeats=3, grouped=True)',
    "compare_models": '(reference, candidates, samples, *, bits_per_weight=None)',
    "compare_projections": "(model, names, calibration, evaluation, *, group=64, max_tokens=256, nf4_backend='torch', methods=('uniform', 'nf4', 'gptq', 'awq'))",
    "empirical_fisher": '(model, samples, names)',
    "export_mixed": '(checkpoint, destination, *, memory_budget=None, max_relative_mse=None, routing_profile=None, progress=None, minimize_size=False)',
    "inference_options": '(model, prompt, *, new_tokens=32)',
    "inference_session": "(model, prompt, *, new_tokens=32, backend='auto', repeats=3)",
    "inspect_codebook": '(weight)',
    "inspect_matrix": '(weight, *, codebook=False)',
    "layer_sensitivity": '(model, samples, candidates, *, fisher=None)',
    "load_benchmark": '(directory)',
    "load_mixed": "(checkpoint, *, device='cpu', compute_dtype=None)",
    "matrices": "(path, pattern='(?:^|\\\\.)(?:layers|h|blocks)\\\\.\\\\d+\\\\..*\\\\.weight$')",
    "measure_throughput": '(model, ids, *, steps=32, repeats=3, last_only=True)',
    "minimum_bits": '(weight, *, max_relative_mse, candidates=range(2, 9), group=64)',
    "moe_decode": '(model, *, prefill=False, cache_attention=False)',
    "optimal_codebook": '(weight, levels=16)',
    "optimize": "(checkpoint, *, memory_budget, prompt_tokens=512, new_tokens=32, device=None, destination=None, objective='throughput', headroom=None, max_relative_mse=None, routing_profile=None, max_accuracy_loss=None, validation=None, reference=None, repeats=3, revision=None, progress=None)",
    "pack_weight": "(weight, method, *, group=64, calibration=None, backend='torch')",
    "plan_mixed": '(checkpoint, *, memory_budget=None, max_relative_mse=None, routing_profile=None, progress=None, minimize_size=False)',
    "plan_model": '(model, *, memory_budget=None, revision=None)',
    "plan_runtime": "(checkpoint, *, memory_budget, prompt_tokens, new_tokens=32, batch_size=1, device='cuda', headroom=None, revision=None)",
    "profile_routing": '(model, samples, *, reference=None)',
    "qwen_decode_graph": "(model, ids, *, max_steps=64, backend='stock')",
    "qwen_inference": "(model, prompt, *, new_tokens=32, backend='auto', repeats=3)",
    "qwen_nf4_decode": '(model, *, custom_down=True, custom_attention=False, _delta=False, _norm=False)',
    "read_packed_linear": '(path, module, *, layout)',
    "recommend": '(results, *, max_kl, max_bpw=None, max_perplexity=None)',
    "recommend_hardware": "(run, *, max_gib=None, min_tokens_s=None, max_prefill_ms=None, max_kl=None, min_accuracy=None, objective='speed')",
    "restore_mixed": '(checkpoint, destination)',
    "simulate": '(weight, bits=4, group=None)',
    "simulate_codebook": '(weight, levels, *, ppm=0, random_seed=None)',
    "summarize_codebooks": '(rows)',
    "window_perplexity": '(model, tokens, *, windows=32, length=512)',
}

# Required keys are listed separately from the library so that deleting a
# field from both a producer and its TypedDict still fails compatibility CI.
REQUIRED = {
    "RuntimePlan": (
        "model_type packed device budget_bytes prompt_tokens new_tokens batch_size capacity kv_cache_bytes "
        "recurrent_bytes table_bytes workspace_bytes headroom_bytes minimum_payload_bytes payload_budget_bytes "
        "payload_bytes attention_cache_bytes cpu_cache_bytes cpu_cache_fits cache_fits estimated_bytes "
        "without_attention_cache_bytes fits"
    ),
    "FormatChoice": "method bytes squared_error relative_mse",
    "ProjectionPlan": "name candidates method bytes squared_error relative_mse",
    "MixedPlan": "model_type checkpoint_bytes retained_bytes payload_bytes budget_bytes max_relative_mse group counts rows",
    "OptimizationReport": "runtime objective reused counts selections",
    "QualityReport": ("positions accuracy_loss max_accuracy_loss source_accuracy packed_accuracy "
                      "source_perplexity packed_perplexity kl"),
    "Selection": "backend measurements",
    "InferenceOptions": "model_type device candidates",
    "SensitivityRow": "name trial positions kl mse",
    "ThroughputReport": ("batch_size prompt_tokens decode_steps repeats warmup_runs last_logits_only prefill_ms "
                         "decode_tokens_s per_sequence_tokens_s ms_per_step raw_prefill_ms raw_decode_tokens_s"),
    "PerplexityReport": "positions window_length starts nll_sums mean_nll perplexity",
}
