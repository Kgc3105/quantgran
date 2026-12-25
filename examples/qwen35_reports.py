"""Rebuild Qwen3.5 HTML reports offline or refresh the measurements from pinned weights."""
import argparse
import json
from pathlib import Path

import torch

from quantgran import analyze_model, plan_model
from quantgran.__main__ import render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/qwen35"))
    parser.add_argument("--refresh", action="store_true",
                        help="Read current headers at pinned revisions and about 300 MB of selected weights")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    reference = Path(__file__).resolve().parents[1] / "benchmarks/qwen35"

    def read(stem):
        return json.loads((reference / f"{stem}.json").read_text(encoding="utf-8"))

    def write(stem, data):
        (args.output / f"{stem}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    plans = read("plans")
    if args.refresh:
        plans = {model: plan_model(model, revision=plan["revision"], memory_budget="4GB")
                 for model, plan in plans.items()}
    write("plans", plans)
    model = "Qwen/Qwen3.5-4B"
    for stem, layers, components in (("attention", [0, 3], ["linear_attn", "self_attn"]),
                                     ("mlp", [0], ["mlp"])):
        if args.refresh:
            data = analyze_model(model, revision=plans[model]["revision"], layers=layers,
                                 components=components, memory_budget="4GB", max_relative_mse=0.01)
        else:
            data = read(stem)
        if any(data.get(key) != value for key, value in plans[model].items()):
            raise ValueError("The 4B header and scan results disagree")
        write(stem, data)
        title = f"Qwen3.5-4B · {stem.upper() if stem == 'mlp' else 'Attention'}"
        (args.output / f"{stem}.html").write_text(render(data, title), encoding="utf-8")
    print(f"Reports written to {args.output}")


if __name__ == "__main__":
    main()
