"""Static client tests. Run with mypy --strict against the installed wheel."""
from typing_extensions import assert_type
import torch
import quantgran as qg
from quantgran.kernels import TopKRouter, RotaryQK
from quantgran.types import MixedPlan, RuntimePlan, Session, SensitivityRow, ThroughputReport


def use_enhance(model: torch.nn.Module, x: torch.Tensor) -> None:
    with qg.load(model, objective="memory", kv_cache="k8v4") as text:
        assert_type(text, qg.TextModel)
        assert_type(text.generate("Hello"), str)
        assert_type(text.generate(x), torch.Tensor)
        assert_type(next(text.stream("Hello")), torch.Tensor)
    qg.load(model, kv_cache="invalid")  # type: ignore[arg-type]
    assert_type(qg.load(model, weights="int4_mse", validation=[x],
                        max_perplexity_increase=.05), qg.TextModel)
    assert_type(qg.pack_weight(x, "uniform", refine_scales=True), qg.PackedWeight)
    engine = qg.optimize(model, objective="balanced")
    assert_type(engine, qg.InferenceEngine)
    assert_type(engine.generate(x), torch.Tensor)
    assert_type(qg.pack_int4_model(model), torch.nn.Module)
    assert_type(TopKRouter(2), TopKRouter)
    assert_type(RotaryQK(), RotaryQK)
    with qg.plan(model, x, objective="memory") as selected:
        assert_type(selected, qg.InferencePlan)
        assert_type(selected.selected, str)
    with qg.plan(model, x, precision="auto", max_relative_l2=.02) as mixed:
        assert_type(mixed, qg.InferencePlan)
    with qg.enhance(model, x, dynamic=True, max_shapes=2, cache=True) as run:
        assert_type(run, qg.EnhancedModel)
        run(x)
        run.report()


def use_model(path: str, ids: torch.Tensor) -> None:
    plan = qg.plan_runtime(path, memory_budget="24GiB", prompt_tokens=64)
    assert_type(plan, RuntimePlan)
    assert_type(plan["estimated_bytes"], int)
    assert_type(plan["fits"], bool)
    assert_type(qg.analyze_model(path), qg.ModelReport)
    assert_type(qg.plan_mixed(path, memory_budget=123456), MixedPlan)
    assert_type(qg.export_mixed(path, "./out", max_relative_mse=.01), MixedPlan)
    with qg.optimize(path, memory_budget="24GiB", objective="memory") as handle:
        assert_type(handle, qg.OptimizedModel)
        assert_type(handle.report["selections"]["64"]["backend"], str)
        assert_type(handle.generate("hello"), str)
        assert_type(handle.generate(ids), torch.Tensor)
        assert_type(handle.generate_batch(["one", "two"], new_tokens=[2, 3]), list[str])
        assert_type(handle.generate_batch([ids, ids], eos_token_id=0), list[torch.Tensor])
        assert_type(handle.generate_batch(ids), list[torch.Tensor])
        with handle.session(ids) as (session, tokens):
            assert_type(session, Session)
            assert_type(next(session.stream(tokens)), torch.Tensor)
    model = qg.load_mixed("./out")
    assert_type(qg.plan_kv_cache(model, ids), qg.KVPlan)
    with qg.fast_kv_session(model, ids, backend="auto") as fast:
        assert_type(fast, Session)
    with qg.kv_session(model, ids, config=qg.KVConfig(8, 4)) as kv:
        assert_type(kv, Session)
        assert_type(kv.generate(ids), torch.Tensor)
    with qg.inference_session(model, ids) as session:
        assert_type(session.generate(ids), torch.Tensor)
    assert_type(qg.measure_throughput(model, ids), ThroughputReport)
    fisher = qg.empirical_fisher(model, [ids], ["weight"])
    assert_type(fisher, dict[str, torch.Tensor])
    assert_type(qg.layer_sensitivity(model, [ids], {"weight": {"a": ids}}), list[SensitivityRow])
    # If these annotations degrade to Any, --strict flags the unused ignores.
    qg.optimize(path)  # type: ignore[call-overload]
    qg.optimize(path, memory_budget=1, objective="unknown")  # type: ignore[call-overload]
    qg.plan_runtime(path, prompt_tokens="64", memory_budget=1)  # type: ignore[arg-type]
    print(plan["missing"])  # type: ignore[typeddict-item]
