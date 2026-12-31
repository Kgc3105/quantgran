"""Exercise all six Triton patterns on synthetic data with reference verification."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
import quantgran as qg
from quantgran.kernels import RotaryQK, TopKRouter


class Gated(nn.Module):
    def forward(self, gate, up):
        return nn.functional.silu(gate) * up


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=1e-6)

    def forward(self, x, residual):
        return self.norm(x + residual)


class Masked(nn.Module):
    def forward(self, scores, mask):
        return scores.masked_fill(mask, -torch.inf).softmax(-1)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    device = "cuda" if args.cuda else "cpu"
    torch.manual_seed(952)
    report = dict(version=qg.__version__, cuda=args.cuda, torch=str(torch.__version__),
                  device=torch.cuda.get_device_name() if args.cuda else "cpu", cases={})
    if args.cuda:
        import triton
        report["triton"] = str(triton.__version__)

    def rand(*shape):
        return torch.randn(*shape, device=device)

    def check(label, model, inputs, **options):
        model = model.eval().to(device)
        valid = tuple(x.flip(-1) if x.dtype == torch.bool else x + .125 for x in inputs)
        test = tuple(x if x.dtype == torch.bool else x * .75 for x in inputs)
        with qg.plan(model, inputs, candidates=("cuda_graph", "triton", "triton+cuda_graph"),
                     repeats=11, validation_inputs=(valid,), max_relative_l2=2e-5, **options) as run:
            torch.testing.assert_close(run(*test), model(*test), atol=1e-5, rtol=1e-4)
            result = run.report()
            report["cases"][label] = result
            print(label, run.selected, flush=True)
            for row in result["trials"]:
                if row["status"] != "ok" and args.cuda:
                    print(row["name"], row["reason"], flush=True)

    check("swiglu", Gated(), (rand(257, 1536), rand(257, 1536)))
    check("residual_norm", Residual(960), (rand(127, 960), rand(127, 960)))
    mask = rand(96, 513) < 0
    mask[:, 0] = False
    check("masked_softmax", Masked(), (rand(96, 513), mask))
    check("rotary_qk", RotaryQK(), (rand(2, 8, 63, 96), rand(2, 2, 63, 96),
                                     rand(2, 63, 96), rand(2, 63, 96)))
    scores = rand(128, 73)
    scores[0].zero_()
    check("topk_router", TopKRouter(4), (scores,))
    # Separately compare the fused kernels against the SAME packed weights.
    from quantgran._precision import _Packed
    x = rand(3, 320)
    linear = nn.Linear(320, 317).to(device).eval()
    for method in ("int8", "uniform", "nf4", "gptq", "awq"):
        check("packed_" + method, _Packed(linear, method, x), (x,))
    with qg.plan(linear, x, candidates=("triton", "triton+cuda_graph"), precision="auto",
                 methods=("int8",), objective="memory", max_relative_l2=.02,
                 validation_inputs=(x+.125,), repeats=7) as plan:
        report["integration"] = plan.report()
        plan.show()
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
