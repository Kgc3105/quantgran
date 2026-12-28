"""Check runtime estimates and automatic selection on a local packed CUDA model."""
import argparse
import json
from pathlib import Path
import time

import torch

from examples.gpu import environment, save
from quantgran import __version__, optimize, plan_runtime


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packed", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--memory-budget", default="24GiB")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output")
    text = (Path(__file__).resolve().parents[1]/"benchmarks"/"moe-input.txt").read_text(encoding="utf8")
    tokenizer = AutoTokenizer.from_pretrained(args.packed, local_files_only=True, trust_remote_code=False)
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids
    if ids.size(1) < 610:
        parser.error("Not enough tokens")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    env = environment(torch)
    plan = plan_runtime(args.packed, memory_budget=args.memory_budget, device=device,
                        prompt_tokens=512, new_tokens=5)
    print("Predicted peak with headroom", round(plan["estimated_bytes"]/2**30,3), "GiB", flush=True)
    rows = []
    with optimize(args.packed, memory_budget=args.memory_budget, device=device, prompt_tokens=512,
                  new_tokens=5, repeats=2) as handle:
        for prompt in [ids[:,:64],ids[:,81:593]]:
            start = time.perf_counter()
            with handle.session(prompt) as (session, x):
                torch.cuda.synchronize()
                setup = time.perf_counter() - start
                torch.cuda.reset_peak_memory_stats()
                expected = session.generate(x)
                actual = torch.cat(list(session.stream(x)),dim=1)
                if not torch.equal(expected,actual):
                    raise ValueError("Streaming changed the result")
                reserved = torch.cuda.max_memory_reserved()
                if reserved > plan["budget_bytes"]:
                    raise ValueError("Selected backend exceeded budget")
                print(prompt.size(1), session.backend, round(reserved/2**30,3), "GiB reserved", flush=True)
                rows.append(dict(prompt_tokens=prompt.size(1), backend=session.backend, stream_match=True,
                                 tuning_and_setup_s=setup, peak_reserved_bytes=reserved,
                                 peak_allocated_bytes=torch.cuda.max_memory_allocated()))
        data = dict(version=__version__,environment=env,report=handle.report,rows=rows)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    save(args.output, data)


if __name__ == "__main__":
    main()
