"""Check standalone pipelines and mixed precision on a synthetic residual MLP."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
import quantgran as qg


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(512, 512)
        self.up = nn.Linear(512, 512)
        self.down = nn.Linear(512, 512)

    def forward(self, x):
        a, b = self.gate(x), self.up(x)
        return x + self.down(nn.functional.silu(a) * b)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(123)
    device = "cuda" if args.cuda else "cpu"
    model = nn.Sequential(*(Block() for _ in range(4))).to(device).eval()
    x, val, test = [torch.randn(16, 512, device=device) for _ in range(3)]
    data = dict(version=qg.__version__, torch=str(torch.__version__), cuda=args.cuda,
                device=torch.cuda.get_device_name() if args.cuda else "cpu")
    with qg.plan(model, x, objective="throughput", validation_inputs=(val,), repeats=7) as run:
        torch.testing.assert_close(run(test), model(test))
        data["speed"] = run.report()
        run.show()
    if tuple(map(int, qg.__version__.split(".")[:2])) >= (1, 6):
        with qg.plan(model, x, precision="auto", objective="memory", candidates=("cuda_graph",),
                     validation_inputs=(val,), max_relative_l2=.02, repeats=5) as run:
            output = run(test)
            expected = model(test)
            error = ((output - expected).norm() / expected.norm()).item()
            if not error <= .02:
                raise AssertionError(f"Unexpected held-out relative L2 {error}")
            data.update(memory=run.report(), heldout_relative_l2=error)
            run.show()
            print("Held-out relative L2", error)
    if args.output:
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
