"""Compare fused Qwen3.5 recurrence against the v0.2.0 graph on one cached NF4 model."""
import argparse
import hashlib
from importlib.resources import files
from pathlib import Path
from statistics import median
import time
import traceback

import torch
from quantgran import __version__, qwen_inference
from examples.gpu import environment, load_model, save
from examples.kernel_bench import graph_trial, trace
from examples.validate import PROBES


def check_auto(model, tokens, length, steps, repeats):
    a, b = tokens[:, :length], tokens[:, 32:length+32]
    with qwen_inference(model, a, new_tokens=steps+1, backend="eager") as session:
        reference = [session.generate(ids) for ids in (a, b)]
    torch.cuda.synchronize()
    start = time.perf_counter()
    with qwen_inference(model, a, new_tokens=steps+1, repeats=repeats) as session:
        torch.cuda.synchronize()
        setup = 1000 * (time.perf_counter() - start)
        outputs = [session.generate(ids) for ids in (a, b, a)]
        row = dict(prompt_tokens=length, new_tokens=steps+1, selected=session.backend,
                   setup_ms=setup, measurements=session.measurements,
                   reset_ok=torch.equal(outputs[0], outputs[2]),
                   greedy_matches=[int((x == y).sum()) for x, y in zip(outputs, reference)])
    print(length, "selected", row["selected"], "repeated prompt", row["reset_ok"],
          "greedy matches", row["greedy_matches"], flush=True)
    return row


def run(path, steps, repeats, auto=False):
    from transformers import AutoTokenizer

    text = "\n\n".join(PROBES.values()) * 8
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    ids = tokenizer.encode(text, add_special_tokens=False, verbose=False)[:577]
    if len(ids) != 577:
        raise ValueError("The benchmark needs 577 tokens")
    tokens = torch.tensor([ids], device="cuda")
    model = load_model(path, "cuda", nf4=True)
    data = dict(version=__version__, snapshot=path.name, environment=environment(torch),
                text_sha256=hashlib.sha256(text.encode()).hexdigest(), graphs={}, comparison=[],
                sources={name: hashlib.sha256(files("quantgran").joinpath(name).read_bytes()).hexdigest()
                         for name in ("qwen_nf4.cu", "qwen_delta.cu")})
    if auto:
        data["visible_gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        data["auto"] = [check_auto(model, tokens, n, steps, repeats) for n in (64, 512)]
        return data
    for length in (64, 512):
        ref = trace(model, tokens, length)
        rows = data["graphs"][str(length)] = {}
        for label in ("stock", "attention", "delta", "delta_norm", "attention_after"):
            backend = "attention" if label == "attention_after" else label
            try:
                row = graph_trial(model, tokens, length, ref, backend, steps, repeats)
                rows[label] = row
                print(length, label, row.get("decode_tokens_s", "rejected"), row["quality"], flush=True)
            except (ValueError, RuntimeError, AttributeError, TypeError, LookupError, OSError) as exc:
                rows[label] = {"error": str(exc)}
                traceback.print_exc()
        if all("raw_decode_tokens_s" in rows[k] for k in ("attention", "attention_after")):
            baseline = median(rows["attention"]["raw_decode_tokens_s"] + rows["attention_after"]["raw_decode_tokens_s"])
            for name in ("delta", "delta_norm"):
                if "decode_tokens_s" in rows[name]:
                    speed = rows[name]["decode_tokens_s"]
                    gain = 100 * (speed / baseline - 1)
                    data["comparison"].append(dict(prompt_tokens=length, backend=name,
                        baseline_tps=baseline, tokens_s=speed, change_pct=gain))
                    print(f"{name} L={length} {speed:.2f} vs {baseline:.2f} tokens/s ({gain:+.2f}%)", flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen35", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--auto", action="store_true", help="Check automatic session selection and cache reuse")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.steps, args.repeats) < 1 or args.output.exists() or not args.qwen35.is_dir():
        parser.error("Use a local checkpoint, positive steps and repeats, and a fresh output path")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    data = run(args.qwen35, args.steps, args.repeats, args.auto)
    save(args.output, data)
    if args.auto and not all(row["reset_ok"] for row in data["auto"]):
        raise SystemExit("Cache reset check failed")
    if any("decode_tokens_s" not in r for rows in data["graphs"].values() for r in rows.values()):
        raise SystemExit("Some paths failed validation. See the saved JSON.")


if __name__ == "__main__":
    main()
