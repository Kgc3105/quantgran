"""Check raw counts and timing identities before writing a four-way comparison."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


PATHS = ("fp16_fp16", "fp16_k8v4", "int4_fp16", "int4_k8v4")
LABELS = ("FP16 / FP16", "FP16 / K8V4", "INT4 / FP16", "INT4 / K8V4")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def validate_quality(result, base):
    rows = result["windows"]
    require(result["positions"] == 512 and len(rows) == 8 and
            [w["start"] for w in rows] == [w["start"] for w in base["windows"]] and
            all(0 <= w["correct"] <= 64 and 0 <= w["nll"] < math.inf for w in rows) and
            all(b["start"]-a["start"] >= 321 for a,b in zip(rows, rows[1:])), "Invalid WikiText windows")
    expected = math.exp(math.fsum(w["nll"] for w in rows)/512)
    require(math.isclose(result["perplexity"], expected), "Perplexity mismatch")
    for task, n in (("arc", 4), ("boolq", 2)):
        x = result[task]
        require(all(x[k] == base[task][k] for k in ("indices", "labels")), "Task inputs changed")
        require(len(set(x["indices"])) == len(x["indices"]) == len(x["labels"]) == len(x["predictions"]) == 64
                and all(0 <= i < n for i in x["labels"]+x["predictions"]), "Invalid task choices")
        correct = sum(a == b for a,b in zip(x["labels"], x["predictions"]))
        require(correct == x["correct"] and correct/64 == x["accuracy"], "Invalid task score")


def validate_run(row, compressed):
    samples = row["samples"]
    require(row["prompt"] >= 512 and row["generated"] in (256, 1024) and
            row["repeats"] == len(samples) == 2 and row["peak_bytes"] > 0, "Invalid timed request")
    require(0 < row["kv_bytes"] <= row["fp16_kv_bytes"] and
            (row["kv_bytes"] < row["fp16_kv_bytes"]) == compressed, "Incorrect KV payload")
    expected = [str(n) for n in (256, 512, 1024) if n <= row["generated"]]
    require(set(row["points"]) == set(expected), "Missing generation milestones")
    for sample in samples:
        times = [sample[k] for k in expected]
        require(0 < sample["prefill_ms"] < math.inf and all(0 < t < math.inf for t in times)
                and all(t > s for s,t in zip(times, times[1:])), "Invalid timing samples")
    require(math.isclose(row["prefill_ms"], median(s["prefill_ms"] for s in samples)), "Invalid prefill time")
    for n in expected:
        v = row["points"][n]
        ms = median(s[n] for s in samples)
        total = median(s["prefill_ms"]+s[n] for s in samples)
        require(math.isclose(v["tokens_s"], (int(n)-1)*1000/ms) and math.isclose(v["decode_ms"], ms)
                and math.isclose(v["total_ms"], total), "Invalid warm throughput")


def quality_table(results):
    base = results[PATHS[0]]
    table = ["| Weights / KV | PPL | PPL change | ARC-Easy | BoolQ | ARC flips | BoolQ flips |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for key, label in zip(PATHS, LABELS):
        row = results[key]
        validate_quality(row, base)
        flips = [sum(x != y for x,y in zip(base[t]["predictions"], row[t]["predictions"])) for t in ("arc","boolq")]
        delta = 100*(row["perplexity"]/base["perplexity"]-1)
        table.append(f"| {label} | {row['perplexity']:.3f} | {delta:+.2f}% | {row['arc']['correct']}/64 | "
                     f"{row['boolq']['correct']}/64 | {flips[0]} | {flips[1]} |")
    return table


def model_report(model, long_only):
    lines = ["## "+model["model"], ""]
    paths = model["paths"]
    require(set(paths) == set(PATHS), "Missing weight/cache control")
    require(model["projections"] and model["packed_layers"] > 0 and
            all(0 <= x < .005 for r in model["projections"].values() for x in r.values()),
            "INT4 projection check failed")
    sizes = [paths[k]["model_bytes"] for k in PATHS]
    require(sizes[0] == sizes[1] > sizes[2] == sizes[3] > 0, "Inconsistent weight sizes")
    lines.append(f"Parameter and buffer storage fell from {sizes[0]/2**20:.1f} to {sizes[2]/2**20:.1f} MiB.")
    lines.append("")
    if not long_only:
        lines.extend(quality_table({k: paths[k]["quality"] for k in PATHS}))
    lengths = set(paths[PATHS[0]]["runs"])
    require(lengths and all(set(p["runs"]) == lengths for p in paths.values()), "Unmatched timing controls")
    schedule = {}
    if not long_only:
        schedule["512"] = 256 if model["model_type"] in ("qwen3", "qwen3_5_text") else 1024
    if model["model_type"] == "qwen2":
        schedule.update({str(min(n, model["context"]-256)): 256 for n in (8192, 16384, 32768)})
    if model["model_type"] == "qwen3":
        schedule["32768"] = 256
    require(lengths == set(schedule), "Missing context lengths")
    lines.extend(["", "| Prompt | Output | Weights / KV | Tokens/s | Prefill ms | Request ms | KV MiB | Peak MiB |",
                  "|---:|---:|---|---:|---:|---:|---:|---:|"])
    for n in sorted(lengths, key=int):
        base = paths[PATHS[0]]["runs"][n]
        for key,label in zip(PATHS,LABELS):
            r = paths[key]["runs"][n]
            require("failure" not in r, f"Incomplete timing for {key} at {n} tokens")
            validate_run(r, key.endswith("k8v4"))
            require(r["prompt"] == int(n) and r["generated"] == base["generated"] == schedule[n]
                    and r["fp16_kv_bytes"] == base["fp16_kv_bytes"], "Mismatched timing sample")
            for count, point in r["points"].items():
                lines.append(f"| {n} | {count} | {label} | {point['tokens_s']:.2f} | "
                             f"{r['prefill_ms']:.1f} | {point['total_ms']:.1f} | "
                             f"{r['kv_bytes']/2**20:.2f} | {r['peak_bytes']/2**20:.1f} |")
    return lines


def render(data):
    lines = ["# Weight and cache quantization", "", f"QuantGran {data['version']} on {data['device']}.", "",
             "Perplexity uses 512 teacher-forced WikiText-2 test targets. Task columns count correct "
             "answers on two-shot subsets. Flips count predictions that changed from the FP16 control, "
             "including changes between two incorrect options. Small samples cannot prove equivalence.", ""]
    if data["device"] == "cpu":
        lines += ["## "+data["model"], "", data["mode"]+". No GPU timing is inferred.", ""]
        lines += quality_table(data["paths"])
    else:
        require(data.get("finished"), "Incomplete GPU run")
        require(any("skipped" not in m for m in data["models"].values()), "All checkpoints skipped")
        lines += ["Each row uses the median of two warm requests. Prefill produces token one. Decode rates "
                  "exclude prefill. Counts within a 1,024-token request are cumulative. KV capacity and peak "
                  "memory refer to the full request. Setup and tokenization are excluded.", ""]
        for model in data["models"].values():
            if "skipped" in model:
                lines.extend(["Skipped "+model["model"]+".", ""])
                continue
            require("failure" not in model, "Failed model "+model["model"])
            if not data["long_only"]:
                require(all("quality" in p and "failure" not in p["quality"] for p in model["paths"].values()),
                        "Incomplete quality checks for "+model["model"])
            lines += model_report(model, data["long_only"]) + [""]
    return "\n".join(lines).rstrip()+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_bytes(render(json.loads(args.input.read_bytes())).encode())
