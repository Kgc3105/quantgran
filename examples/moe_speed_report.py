"""Validate and render a full-model Qwen3-30B-A3B speed and quality comparison."""
import argparse
from html import escape
import json
import math
from pathlib import Path
from statistics import median


def validate_quality(quality, speed):
    if (any(quality[k] != speed[k] for k in ("text_sha256", "kernel_sha256", "payload_bytes", "counts"))
            or quality["source_bytes"] != 61064245248 or quality["source_dtype"] != "bfloat16"
            or quality["packed_compute"] != "float16"
            or set(quality["results"]) != {"packed_eager", "packed_prefill"}):
        raise ValueError("Unexpected BF16 comparison")
    positions = quality["baseline"]["positions"]
    if type(positions) is not int or not 2 <= positions <= 2048:
        raise ValueError("Invalid prediction count")
    for row in [quality["baseline"], *quality["results"].values()]:
        sample, = row["samples"]
        if (row["positions"] != positions or sample["positions"] != positions
                or not 0 <= row["kl"] < math.inf or not 1 <= row["perplexity"] < math.inf
                or not 0 <= row["next_token_accuracy"] <= 1
                or not math.isclose(math.log(row["perplexity"]), sample["nll_sum"]/positions)
                or not math.isclose(row["kl"], sample["kl_sum"]/positions)
                or row["next_token_accuracy"] != sample["correct"]/positions):
            raise ValueError("Inconsistent quality aggregates")


def validate(data):
    from examples.moe_speed import PATHS

    if (sum(data["counts"].values()) != 18624 or data["payload_bytes"] <= 0
            or [x["prompt_tokens"] for x in data["rows"]] != [64, 512]
            or data["steps"] != 16 or data["repeats"] != 3):
        raise ValueError("Unexpected workload")
    if "session" in data:
        session = data["session"]
        errors = data["mixed_prompt_relative_l2"]
        measured = {key: median(value["raw_ms"]) for key, value in session["measurements"].items()
                    if "raw_ms" in value}
        if (set(errors) != {"512", "768"} or any(not 0 <= v <= .005 for v in errors.values())
                or session["stream_match"] is not True or session["prompt_tokens"] != 64
                or session["new_tokens"] != 5 or "eager" not in measured
                or any(not 0 < ms < math.inf for ms in measured.values())
                or session["backend"] != min(measured, key=measured.get)):
            raise ValueError("Invalid mixed-format or session results")
    for row in data["rows"]:
        methods = row["methods"]
        if set(methods) != set(PATHS) or "error" in methods["grouped08"]:
            raise ValueError("Incomplete comparison")
        accepted = []
        for name, m in methods.items():
            if "error" in m:
                continue
            for metric in ("prefill_ms", "decode_tokens_s", "request_ms"):
                raw = m["raw_" + metric]
                if len(raw) != 3 or not all(0 < n < math.inf for n in raw) or median(raw) != m[metric]:
                    raise ValueError("Inconsistent raw trial data")
            for ms, rate, latency in zip(m["raw_prefill_ms"], m["raw_decode_tokens_s"], m["raw_request_ms"]):
                if not math.isclose(ms + 16000/rate, latency):
                    raise ValueError("Request latency disagrees with decode timing")
            q = m["quality"]
            stats, before = m["dispatch"], m["setup_dispatch"]
            if (stats["layers"] != 48 or not 0 <= stats["max_relative_l2"] <= .005
                    or stats["prefill_calls"] - before["prefill_calls"] != (0 if name == "grouped08" else 240)
                    or stats["fallback_calls"] - before["fallback_calls"] != (240 if name == "grouped08" else 0)
                    or stats["grouped_calls"] - before["grouped_calls"] != (0 if name == "moe_graph" else 3840)
                    or not 0 < m["peak_allocated_bytes"] <= m["peak_reserved_bytes"] < math.inf
                    or not 0 <= m["setup_seconds"] < math.inf
                    or (name == "moe_graph" and (before["grouped_calls"] != 192 or before["fallback_calls"]))
                    or (stats["attention_cache_bytes"] > 0) != (name in ("moe_graph", "moe_cached"))
                    or q["positions"] != 16 or not 0 <= q["kl"] < math.inf or not 0 <= q["top1_agreement"] <= 1
                    or q["accepted"] != (q["prefill_match"] and q["top1_agreement"] >= .95 and q["kl"] <= .005)):
                raise ValueError("Invalid dispatch, memory or quality metrics")
            if q["accepted"]:
                accepted.append(name)
        if row["fastest_accepted"] != min(accepted, key=lambda k: methods[k]["request_ms"], default=None):
            raise ValueError("Unexpected fastest path")


def render(data, quality=None):
    validate(data)
    names = {"grouped08": "0.8 grouped", "moe": "Prompt kernel", "moe_cached": "+ Attention cache",
             "moe_graph": "+ CUDA Graph"}
    panels = []
    for row in data["rows"]:
        methods = row["methods"]
        best = row["fastest_accepted"]
        scale = max(m["decode_tokens_s"] for m in methods.values() if "error" not in m)
        detail = []
        for key, label in names.items():
            m = methods[key]
            if "error" in m:
                detail.append(f'<tr><th>{label}</th><td colspan="8">Unavailable</td></tr>')
                continue
            q = m["quality"]
            outcome = "Pass" if q["accepted"] else "Fail"
            rate = m["decode_tokens_s"]
            style = ' class="best"' if best == key else ''
            detail.append(f'<tr{style}><th>{label}</th><td>{m["setup_seconds"]:.2f}</td>'
                          f'<td>{m["prefill_ms"]:.1f}</td><td><meter min="0" max="{scale}" value="{rate}">'
                          f'</meter>{rate:.2f}</td><td>{m["request_ms"]:.1f}</td>'
                          f'<td>{m["peak_allocated_bytes"]/2**30:.2f}</td><td>{q["kl"]:.5f}</td>'
                          f'<td>{q["top1_agreement"]:.1%}</td><td>{outcome}</td></tr>')
        result = "No path passed the prediction check."
        if best:
            ratio = methods["grouped08"]["request_ms"] / methods[best]["request_ms"]
            result = f'{names[best].lstrip("+ ")} had the shortest passing request. Its speed ratio vs 0.8 was {ratio:.2f}×.'
        panels.append(f'<section><h2>{row["prompt_tokens"]} prompt tokens</h2><p>{result}</p>'
                      '<div><table><thead><tr><th>Path</th><th>Setup s</th><th>Prefill ms</th>'
                      '<th>Decode tok/s</th><th>Request ms</th><th>Peak GiB</th><th>KL</th>'
                      '<th>Top-1 match</th><th>Check</th></tr></thead><tbody>'
                      + ''.join(detail) + '</tbody></table></div></section>')
    if quality is not None:
        validate_quality(quality, data)
        ref = quality["baseline"]
        rows = [("Source BF16", ref), ("Packed eager", quality["results"]["packed_eager"]),
                ("Packed prompt kernel", quality["results"]["packed_prefill"])]
        detail = ''.join(f'<tr><th>{label}</th><td>{r["perplexity"]:.3f}</td><td>{r["kl"]:.5f}</td>'
                         f'<td>{r["next_token_accuracy"]:.2%}</td></tr>' for label, r in rows)
        panels.append(f'<section><h2>Quality against the original weights</h2>'
                      f'<p>One text sample, {ref["positions"]} next-token positions. The CPU reference uses BF16. '
                      'Packed inference uses FP16 compute on the GPU. These scores include differences in arithmetic '
                      'and provide a limited check on this sample.</p><div><table><thead><tr><th>Path</th>'
                      '<th>Perplexity</th><th>KL from BF16</th><th>Next-token accuracy</th></tr></thead>'
                      f'<tbody>{detail}</tbody></table></div></section>')
    version = escape(str(data["version"]))
    gpu = escape(str(data["environment"]["gpu"]))
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>QuantGran · Qwen3-30B-A3B</title>
<style>
body{{font:16px/1.5 system-ui,sans-serif;background:#f3f6fa;color:#132e45;max-width:1150px;padding:4vw;margin:auto}}
header{{font-size:.85rem;font-weight:700;color:#30617c}}h1,h2{{line-height:1.15;margin:.4em 0}}
h1{{font-size:clamp(1.7em,4vw,2.8em)}}h2{{font-size:1.3em}}p{{max-width:90ch;color:#405a70}}
section{{background:white;border:1px solid #ccdce5;border-radius:12px;padding:2vw;margin:22px 0}}
div{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}}
th,td{{border-top:1px solid #d4e0ea;padding:11px 7px;text-align:right}}th:first-child{{text-align:left}}
thead{{color:#47617a}}.best{{background:#e0f6ed;color:#005643;font-weight:650}}
meter{{width:75px;margin-right:10px;vertical-align:middle}}meter::-webkit-meter-optimum-value{{background:#19816f}}
</style><header>QUANTGRAN {version} &nbsp; / &nbsp; {gpu}</header>
<h1>Qwen3-30B-A3B inference</h1>
<p>One sequence · {data["payload_bytes"]/2**30:.2f} GiB packed weights · 16 cached steps · three measured trials per path</p>
<p>Each row adds one optimization. The fastest passing warm request is highlighted.
Request time includes prefill and decode. Setup is separate. Peak allocation tracks PyTorch CUDA tensors.</p>
{''.join(panels[:2])}
<p>The speed tables compare predictions with eager execution on the same packed weights. Passing requires the
same first prediction, mean forward KL at most 0.005 and at least 95% top-1 agreement on 16 fixed continuation steps.
Each timing is a separate median after one warmup.</p>{''.join(panels[2:])}</html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--quality", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = render(json.loads(args.input.read_bytes()), json.loads(args.quality.read_bytes()) if args.quality else None)
    with args.output.open("x", encoding="utf8") as out:
        out.write(report)


if __name__ == "__main__":
    main()
