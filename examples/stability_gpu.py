"""Offline GPU release checks. Use pinned joint data and local snapshots only."""
import argparse
import gc
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import torch
import transformers as hf
import quantgran as qg
from quantgran._dispatch import reference

if __package__:
    from .joint_kv import DEMO, PINS, locate
    from .stability import stress, tiny
else:
    from joint_kv import DEMO, PINS, locate
    from stability import stress, tiny


HELLA = "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd"
JOINT = "d227216a172a427ec6be7d6031cc7d0a047e0fd5aa4579c7381238b9dd56bdf2"


def prepare(joint, hella, output):
    import pyarrow.parquet as pq
    raw = gzip.decompress(joint.read_bytes())
    if hashlib.sha256(raw).hexdigest() != JOINT or hashlib.sha256(hella.read_bytes()).hexdigest() != HELLA:
        raise ValueError("Unexpected input data")
    data = json.loads(raw)
    data["hellaswag"] = []
    for i, row in enumerate(pq.read_table(hella).slice(0, 32).to_pylist()):
        choices = "\n".join(f"{letter}. {s}" for letter, s in zip("ABCD", row["endings"]))
        data["hellaswag"].append(dict(index=i, query="Which continuation fits? " + row["ctx"] + "\n" + choices,
                                      answer=int(row["label"])))
    output.write_bytes(gzip.compress(json.dumps(data).encode(), mtime=0))


@torch.inference_mode()
def quality(run, data, wiki, n=32):
    # Teacher forcing measures the chosen representation on the reference decoder.
    decoder = reference(run._model, run._plan, 1024, 64)
    losses, correct = [], 0
    for i in range(4):
        block = wiki[None, i*512:i*512+289].to(run._device)
        decoder.prefill(block[:, :256])
        for pos in range(256, 288):
            guess = decoder.step(block[:, pos:pos+1])
            label = block[:, pos+1]
            losses.append(torch.nn.functional.cross_entropy(decoder.logits.float(), label))
            correct += int(guess.item() == label.item())
    mean = torch.stack(losses).mean().item()
    if not math.isfinite(mean):
        raise RuntimeError("Nonfinite held-out loss")
    result = dict(perplexity=math.exp(mean), correct=correct, positions=len(losses))
    if n == 0:
        return result
    encode = lambda s: run.tokenizer.encode(s, add_special_tokens=False)
    for task in ("arc", "hellaswag"):
        hits = 0
        indices = []
        for row in data[task][:n]:
            prompt = DEMO + row["query"] + "\nAnswer:"
            ids = encode(prompt)
            answers = [encode(prompt+" "+c) for c in "ABCD"]
            if (not all(x[:-1] == ids for x in answers) or len({x[-1] for x in answers}) != 4
                    or not 65 < len(ids) <= 1024):
                continue
            tokens = torch.tensor([ids], device=run._device)
            decoder.prefill(tokens[:, :-1])
            decoder.step(tokens[:, -1:])
            scores = decoder.logits[0, [a[-1] for a in answers]]
            if not torch.isfinite(scores).all():
                raise RuntimeError("Nonfinite choice logits")
            indices.append(row["index"])
            hits += int(scores.argmax().item() == row["answer"])
        if not indices:
            raise RuntimeError("No eligible multiple-choice questions")
        result[task] = dict(correct=hits, count=len(indices), indices=indices)
    return result


def request(run, wiki, length, count):
    # A deterministic retrieval probe, with the answer embedded near the middle.
    encode = lambda s: torch.tensor(run.tokenizer.encode(s, add_special_tokens=False))
    fact = encode("\nThe secret lighthouse number is 7391.\n")
    question = encode("\nQuestion: What is the secret lighthouse number?\nAnswer:")
    ids = wiki[4096:4096+length].clone()
    ids[length//2:length//2+len(fact)] = fact
    ids[-len(question):] = question
    torch.cuda.synchronize()
    start = perf_counter()
    stream = run.stream(ids[None], max_new_tokens=count, stop_on_eos=False)
    output = [next(stream)]
    torch.cuda.synchronize()
    first = perf_counter()
    output.extend(stream)
    torch.cuda.synchronize()
    end = perf_counter()
    if len(output) != count:
        raise RuntimeError("Incomplete fixed-length generation")
    text = run.tokenizer.decode(torch.cat(output[:16], dim=1)[0].tolist(), skip_special_tokens=True)
    summary = run.summary()
    peak = torch.cuda.max_memory_allocated()
    return dict(length=length, output=count, time_to_first_s=first-start,
                decode_tokens_s=(count-1)/(end-first), peak_allocated=peak,
                budget=summary["memory_budget"], within_budget=peak <= summary["memory_budget"],
                backend=summary["backend"], plan=summary["plan"], recoveries=summary["recoveries"],
                found_number="7391" in text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hub", action="append", type=Path, default=[])
    parser.add_argument("--models", nargs="+", default=["qwen2", "tiny", "qwen35", "qwen3", "moe"])
    parser.add_argument("--packed", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data.gz"))
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    parser.add_argument("--skip-stress", action="store_true")
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args()
    data = json.loads(gzip.decompress(args.data.read_bytes()))
    report = dict(version=qg.__version__, torch=str(torch.__version__), transformers=hf.__version__,
                  device=qg.detect_hardware(), finished=False, models={}, errors=[], data=[JOINT, HELLA])

    def save(status):
        print(status, file=sys.stderr, flush=True)
        raw = json.dumps(report, allow_nan=False)
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(raw)
        tmp.replace(args.output)
        if args.progress:
            print("QGJSON " + raw, flush=True)

    def failure(key, stage, exc):
        report["errors"].append(dict(model=key, stage=stage, error=type(exc).__name__))
        save(f"{key} {stage}: {type(exc).__name__} {str(exc)[:240]}")

    if not args.skip_stress:
        try:
            with tempfile.TemporaryDirectory() as td:
                tiny(Path(td))
                report["stress"] = stress(Path(td), "cuda", record=lambda r: report.update(stress=r))
            save("1,000 requests, cancellations and reloads passed")
        except Exception as exc:
            failure("synthetic", "stress", exc)
    for key in args.models:
        gc.collect()
        torch.cuda.empty_cache()
        row = report["models"][key] = dict(timings=[])
        try:
            folder = args.packed if key == "moe" else locate(args.hub, key)
            if key == "moe" and (folder is None or not (folder/"quantgran.json").is_file()):
                raise FileNotFoundError("Missing QuantGran MoE export")
            row["revision"] = folder.name if key == "moe" else PINS[key][1]
            config = hf.AutoConfig.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
            capacity = min(getattr(config, "text_config", config).max_position_embeddings,
                           8448 if key == "moe" else 33024)
            tokenizer = hf.AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
            wiki = torch.tensor(tokenizer.encode(data["wiki"], add_special_tokens=False))
        except Exception as exc:
            failure(key, "snapshot", exc)
            continue
        if key == "qwen2":
            for method, cache in (("original", "original"), ("int4", "k8v4")):
                try:
                    with qg.load(folder, device="cuda", weights=method, kv_cache=cache, max_context=1024,
                                 tokenizer=tokenizer, local_files_only=True) as run:
                        row[method] = quality(run, data, wiki)
                        row[method]["greedy"] = run.generate(wiki[:256][None], max_new_tokens=32,
                                                           stop_on_eos=False)[0].tolist()
                    save(key+" "+method+" held-out scores")
                except Exception as exc:
                    failure(key, method, exc)
        for length in dict.fromkeys([512] + [min(n, capacity-256) for n in (8192, 16384, 32768)]):
            count = min(1024 if length == 512 and key != "moe" else 256, capacity-length)
            if count < 2 or length < 128:
                continue
            save(f"Loading {key} for {length}+{count}")
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            budget = {"qwen2": "12GiB", "qwen3": "24GiB", "qwen35": "40GiB",
                      "tiny": "8GiB", "moe": "40GiB"}[key]
            opts = (dict(kv_cache="original") if key == "moe" else
                    dict(weights="int4", kv_cache="k8v4",
                         prefill=2048 if key in ("qwen2", "qwen3") and length > 4096 else "auto"))
            try:
                with qg.load(folder, device="cuda", memory_budget=budget, max_context=length+count,
                             objective="throughput", tokenizer=tokenizer, local_files_only=True,
                             repeats=1, **opts) as run:
                    result = request(run, wiki, length, count)
                row["timings"].append(result)
                save(f"{key} {length}+{count} {result['decode_tokens_s']:.2f} tokens/s")
            except Exception as exc:
                failure(key, str(length), exc)
    report["finished"] = True
    save("Finished")


if __name__ == "__main__":
    main()
