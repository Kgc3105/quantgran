"""Render an offline Markdown profile, optionally with paired chunk measurements."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def check(ok, message):
    if not ok:
        raise ValueError(message)


def check_phase(row):
    check(0 < row["ms"] < math.inf and 0 < max(row["start_bytes"],row["end_bytes"]) <= row["peak_bytes"],
          "Invalid phase measurements")


def render(profile, comparison=None):
    check(profile.get("finished") and profile["models"], "Incomplete profile")
    lines = ["# Prefill and decode profile", "",
             f"{profile['device']} · {profile['prompt']:,} input tokens · {profile['weights'].upper()} weights",
             "", "The baseline separates prompt processing and 32 decode steps. Each leading kernel share "
             "uses summed device event durations in a separate trace. Event durations can overlap. "
             "The traces alone cannot distinguish compute limits from memory bandwidth limits.", ""]
    if profile.get("records_sdpa_arguments", True):
        lines += ["The baseline harness retained uncompressed K/V inputs in its attention override. "
                  "Treat its peak allocations as diagnostic only. The paired comparison uses a corrected override.", ""]
    if comparison:
        check(comparison.get("finished") and comparison.get("records_sdpa_arguments") is False and
              all(profile[k] == comparison[k] for k in ("weights","device","data_sha256","prompt","torch","transformers")),
              "Incompatible comparison")
    for key,m in profile["models"].items():
        check("failure" not in m, "Model failure")
        lines += ["## "+m["model"], "", "| Cache | Prefill s | Attention s | MLP s | Decode tok/s |",
                  "|---|---:|---:|---:|---:|"]
        traces = []
        for name in ("fp16","k8v4"):
            r = m[name]
            for phase in ("prefill","decode_32"):
                check_phase(r[phase])
            c = r["components"]["device_ms"]
            lines.append(f"| {name.upper()} | {r['prefill']['ms']/1000:.3f} | {c['self_attn']/1000:.3f} | "
                         f"{c['mlp']/1000:.3f} | {32000/r['decode_32']['ms']:.2f} |")
            for stage in ("prefill","decode"):
                t = r[stage+"_trace"]
                if not t.get("top"):
                    traces.append(f"| {name.upper()} | {stage} | trace unavailable | — |")
                    continue
                top = t["top"][0]
                check(0 < top["us"] <= t["cuda_us"], "Invalid kernel duration")
                label = top["kernel"].split("(")[0].split("<")[0].replace("|","/")
                traces.append(f"| {name.upper()} | {stage} | `{label}` | {100*top['us']/t['cuda_us']:.1f}% |")
        lines += ["", "| Cache | Phase | Leading device event | Share |","|---|---|---|---:|",*traces,""]
        if not comparison or key not in comparison["models"]:
            continue
        paired = comparison["models"][key]
        check(all(m[k]==paired[k] for k in ("revision","model_bytes","model")), "Changed checkpoint")
        lines += ["### Paired prompt comparison", "",
                  "| Cache | Chunk | Median s | Peak GiB | Max KL | Min top-1 | Check |",
                  "|---|---|---:|---:|---:|---:|---|"]
        for n in ("static","full","2048","4096"):
            samples = paired["static_control"] if n=="static" else paired["variants"][n]["samples"]
            check(len(samples)==2, "Expected two runs")
            for s in samples:
                check_phase(s)
            elapsed = median(x["ms"] for x in samples)/1000
            peak = max(x["peak_bytes"] for x in samples)/2**30
            if n=="static":
                lines.append(f"| FP16 | full | {elapsed:.3f} | {peak:.3f} | — | — | control |")
                continue
            kl = max(x["kl"] for x in samples)
            top1 = min(x["agreement"] for x in samples)
            passed = all(x["first_match"] for x in samples) and kl <= .005 and top1 >= .95
            check(passed == paired["variants"][n]["passed"], "Inconsistent quality flag")
            lines.append(f"| K8/V4 | {n} | {elapsed:.3f} | {peak:.3f} | {kl:.6g} | {top1:.1%} | "
                         f"{'pass' if passed else 'fail'} |")
        lines += ["", "Peaks cover prefill only and include resident model and cache allocations. "
                  "Quality uses 16 forced decode steps against full K8/V4 prefill. "
                  "Passing this check does not establish downstream accuracy.", ""]
    return "\n".join(lines).rstrip()+"\n"


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--comparison", type=Path)
    args = parser.parse_args()
    other = json.loads(args.comparison.read_bytes()) if args.comparison else None
    args.output.write_bytes(render(json.loads(args.profile.read_bytes()),other).encode())
