"""Compare equal-budget allocations on small random MoE models, entirely offline."""
import argparse
import json
from pathlib import Path
import tempfile

import torch
import transformers
from transformers import AutoModelForCausalLM, MixtralConfig, Qwen2MoeConfig, Qwen3MoeConfig, Qwen3_5MoeTextConfig

from examples.moe_smoke import tiny
from quantgran import (__version__, compare_models, export_mixed, load_mixed,
                       plan_model, profile_routing)


@torch.inference_mode()
def compare(cls, root):
    cfg = tiny(cls)
    model = AutoModelForCausalLM.from_config(cfg).eval()
    source = root / "source"
    model.save_pretrained(source)
    rng = torch.Generator().manual_seed(704)
    calibration = [torch.randint(0, 128, (1, 16), generator=rng) for _ in range(8)]
    evaluation = [torch.randint(0, 128, (1, 16), generator=rng) for _ in range(8)]
    profile = profile_routing(model, calibration)
    info = plan_model(source)
    budget = info["retained_bytes"] + info["projection_weights"] * 9 // 16 + 32768
    plans, models, overlap = {}, {}, {}
    for key, routes in (("default", None), ("profiled", profile)):
        plan = export_mixed(source, root / key, memory_budget=budget, routing_profile=routes)
        assert plan["payload_bytes"] <= budget
        plans[key] = plan
        models[key] = load_mixed(root / key)
        routes = profile_routing(models[key], evaluation, reference=model)
        overlap[key] = sum(r["top_k_overlap"] for r in routes["layers"]) / len(routes["layers"])
    scores = compare_models(model, models, evaluation)["results"]
    weighted = {r["name"]: r for r in plans["profiled"]["rows"]}
    changed = sum(weighted[r["name"]]["method"] != r["method"] for r in plans["default"]["rows"])
    half = load_mixed(root / "profiled", compute_dtype=torch.float16)
    assert all(b.dtype == torch.float32 for n, b in half.named_buffers() if n.endswith((".scales", ".table")))
    assert torch.isfinite(half(evaluation[0]).logits).all()
    stats = {}
    for name, plan in plans.items():
        loss = sum(weighted[r["name"]]["routing_weight"] * r["squared_error"] for r in plan["rows"])
        stats[name] = dict(payload_bytes=plan["payload_bytes"], counts=plan["counts"],
                           weighted_squared_error=loss, kl=scores[name]["kl"],
                           top_k_overlap=overlap[name])
    print(cfg.model_type, changed, "format changes", stats, flush=True)
    return dict(model_type=cfg.model_type, budget_bytes=budget, changed_projections=changed,
                profile=profile, measurements=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="Write results to a new JSON file")
    args = parser.parse_args()
    torch.manual_seed(704)
    torch.set_num_threads(2)
    rows = []
    for cls in (Qwen3MoeConfig, Qwen2MoeConfig, MixtralConfig, Qwen3_5MoeTextConfig):
        with tempfile.TemporaryDirectory() as temp:
            rows.append(compare(cls, Path(temp)))
    if args.json:
        with args.json.open("x", encoding="utf8") as f:
            json.dump(dict(quantgran=__version__, torch=str(torch.__version__), transformers=transformers.__version__,
                           scope="Tiny random CPU models, 128 calibration tokens, 120 held-out prediction positions",
                           seed=704, results=rows), f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
