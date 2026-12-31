"""Offline single-request stress test. No downloads, deliberate allocator exhaustion or installs."""
import argparse
import gc
import json
from pathlib import Path
import tempfile
import weakref

import torch
import quantgran as qg

if __package__:
    from .verify_inference import tiny
else:
    from verify_inference import tiny


def stress(folder, device, requests=1000, *, record=None):
    if requests < 10:
        raise ValueError("Use at least ten requests")
    cuda = str(device).startswith("cuda")
    def sample():
        gc.collect()
        if cuda:
            torch.cuda.synchronize(device)
        return dict(live_tensors=sum(1 for x in gc.get_objects() if type(x) is torch.Tensor),
                    allocated=torch.cuda.memory_allocated(device) if cuda else None,
                    reserved=torch.cuda.memory_reserved(device) if cuda else None)

    ids = (torch.arange(72)[None] + 1).long()
    with qg.load(folder, device=device, objective="memory", max_context=512,
                 recent_tokens=8, local_files_only=True) as run:
        prompts = [ids[:, :n] for n in (9, 17, 32, 48, 64)]
        def generate(x):
            return run.generate(x, max_new_tokens=3, stop_on_eos=False)
        expected = [generate(x) for x in prompts]
        snapshots = [sample()]
        cancelled = 0
        for i in range(requests):
            j = i % len(prompts)
            if i % 7 == 0:
                stream = run.stream(prompts[j], max_new_tokens=3, stop_on_eos=False)
                if not torch.equal(next(stream), expected[j][:, :1]):
                    raise RuntimeError("Cancelled stream changed output")
                stream.close()
                cancelled += 1
            if not torch.equal(generate(prompts[j]), expected[j]):
                raise RuntimeError("Request changed output")
            if (i+1) % (requests//10) == 0:
                snapshots.append(sample())
        plan = run.summary()["plan"]
    del expected
    # Vary graph shapes on CUDA and ensure close drops ownership of the entire model.
    released = []
    for n in range(5):
        with qg.load(folder, device=device, max_context=128, local_files_only=True,
                     weights="original", kv_cache="original", repeats=1) as handle:
            ref = weakref.ref(handle._model)
            handle.generate(ids[:, :32+n], max_new_tokens=4, stop_on_eos=False)
        released.append(sample())
        if ref() is not None:
            raise RuntimeError("Closed handle retained its model")
    report = dict(version=qg.__version__, device=device, requests=requests, cancellations=cancelled,
                  snapshots=snapshots, after_close=released, plan=plan)
    if record is not None:
        record(report)
    for phase, series in (("generation", snapshots), ("reload", released)):
        if cuda and series[-1]["allocated"] - series[0]["allocated"] > 2**20:
            growth = series[-1]["allocated"] - series[0]["allocated"]
            raise RuntimeError(f"{phase} live CUDA allocations grew by {growth} bytes (limit 1 MiB)")
        if series[-1]["live_tensors"] > series[0]["live_tensors"] + 4:
            raise RuntimeError("Live tensor count increased by more than four")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=Path("stress.json"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        tiny(Path(tmp))
        report = stress(Path(tmp), args.device, args.requests,
                        record=lambda r: args.output.write_text(json.dumps(r, indent=2, allow_nan=False)+"\n"))
    print(report["requests"], "requests,", report["cancellations"], "cancellations, five reloads passed")


if __name__ == "__main__":
    main()
