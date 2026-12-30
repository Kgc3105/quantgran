"""Exercise diagnosis, selection and FX rewrites without a checkpoint."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
import quantgran as qg


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(512, 1024)
        self.up = nn.Linear(512, 1024)
        self.down = nn.Linear(1024, 512)

    def forward(self, x):
        gate, up = self.gate(x), self.up(x)
        return self.down(nn.functional.silu(gate) * up)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(123)
    device = "cuda" if args.cuda else "cpu"
    model = Gate().to(device).eval()
    x = torch.randn(16, 512, device=device)
    report = dict(version=qg.__version__, torch=str(torch.__version__), cuda=args.cuda,
                  device=torch.cuda.get_device_name() if args.cuda else "cpu",
                  diagnosis=qg.diagnose(model, x))
    names = ["cuda_graph"]
    if tuple(map(int, qg.__version__.split(".")[:2])) >= (1, 4):
        names.append("fusion")
        cnn = nn.Sequential(nn.Conv2d(3, 8, 3), nn.BatchNorm2d(8)).to(device).eval()
        image = torch.randn(2, 3, 32, 32, device=device)
        for key, m, sample in (("conv", cnn, image), ("gate", model, x)):
            with qg.enhance(m, sample, backend="fusion") as run:
                for value in (sample, sample + 0.125):
                    torch.testing.assert_close(run(value), m(value))
                report[key] = run.report()["signatures"][0]
    if args.compile:
        names.append("compile")
    with qg.enhance(model, x, candidates=tuple(names), repeats=25) as run:
        torch.testing.assert_close(run(x + 0.25), model(x + 0.25))
        report["selection"] = run.report()["signatures"][0]
    data = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(data, encoding="utf-8")
    print(data)


if __name__ == "__main__":
    main()
