"""Render an offline HTML report from an examples.moe_model JSON result."""
import argparse
from html import escape
import json
import math
from pathlib import Path
from statistics import median


def _check(row, name, repeats, steps):
    trial = row[name]
    if (trial["prompt_tokens"] != row["prompt_tokens"] or trial["decode_steps"] != steps
            or trial["repeats"] != repeats or trial["batch_size"] != 1):
        raise ValueError("Inconsistent benchmark dimensions")
    for metric in ("prefill_ms", "decode_tokens_s"):
        raw = trial["raw_" + metric]
        if (len(raw) != repeats or not all(0 < x < math.inf for x in raw)
                or trial[metric] != median(raw)):
            raise ValueError("Timings disagree with raw trials")
    q = trial["teacher_forced"]
    if (q["positions"] != steps or type(q["correct"]) is not int or not 0 <= q["correct"] <= steps
            or q["accuracy"] != q["correct"] / steps or not 0 <= q["mean_nll"] < math.inf):
        raise ValueError("Invalid next-token scores")
    if name != "eager" and (not 0 <= q["top1_agreement"] <= 1 or not 0 <= q["kl_from_packed_eager"] < math.inf):
        raise ValueError("Invalid comparison with eager predictions")
    if "peak_allocated_bytes" in trial and not 0 < trial["peak_allocated_bytes"] <= trial["peak_reserved_bytes"] < math.inf:
        raise ValueError("Invalid CUDA memory totals")


def render(data):
    report = data["benchmark"]
    steps, repeats = report["steps"], report["repeats"]
    paired = "dispatch" in report
    rows = report["rows"]
    names = [("eager", "Eager before" if paired else "Eager")]
    if paired:
        names += [("grouped", "Grouped"), ("eager_after", "Eager after")]
    if not rows or any(type(n) is not int or n < 1 for n in [steps, repeats]):
        raise ValueError("Expected measured prompts, steps and trials")
    if paired:
        stats = report["dispatch"]
        n = stats["layers"] * (repeats + 2) * len(rows)
        if (n < 1 or stats["fallback_calls"] != n or stats["grouped_calls"] != n * steps
                or not 0 <= stats["max_relative_l2"] <= .005):
            raise ValueError("Invalid grouped expert dispatch counts or startup error")
    sections = []
    for row in rows:
        if type(row["prompt_tokens"]) is not int or row["prompt_tokens"] < 2:
            raise ValueError("Expected a multi-token prompt")
        if paired != ("grouped" in row) or paired != ("eager_after" in row):
            raise ValueError("Incomplete comparison")
        for key, label in names:
            _check(row, key, repeats, steps)
        peak = max(row[k]["decode_tokens_s"] for k, _ in names)
        title = f'<h2>{row["prompt_tokens"]} prompt tokens</h2>'
        if paired:
            base = median(row["eager"]["raw_decode_tokens_s"] + row["eager_after"]["raw_decode_tokens_s"])
            speedup = row["grouped"]["decode_tokens_s"] / base
            if not math.isclose(speedup, row["decode_speedup"]):
                raise ValueError("Speedup disagrees with pooled baseline")
            title += f'<b>{speedup:.2f}×</b> grouped decode vs pooled eager median of {base:.2f} tokens/s'
            def durations(name):
                trial = row[name]
                return [ms / 1000 + steps / rate for ms, rate in
                        zip(trial["raw_prefill_ms"], trial["raw_decode_tokens_s"])]
            eager = median(durations("eager") + durations("eager_after"))
            grouped = median(durations("grouped"))
            title += (f'<p>Prefill plus {steps} cached steps took {eager:.2f} s with eager execution '
                      f'and {grouped:.2f} s with grouped experts ({eager/grouped:.2f}×).</p>')
        sections.append('<section>' + title + '<div class="chart">')
        details = []
        for key, label in names:
            t = row[key]
            speed = t["decode_tokens_s"]
            sections.append(f'<div class="bar {key}"><span>{label}</span><div><i style="width:{100*speed/peak:.2f}%"></i></div>'
                            f'<strong>{speed:.2f} tok/s</strong></div>')
            q = t["teacher_forced"]
            memory = f'{t["peak_allocated_bytes"]/2**30:.2f}' if "peak_allocated_bytes" in t else "—"
            kl = f'{q["kl_from_packed_eager"]:.6g}' if paired and key != "eager" else "—"
            agree = f'{q["top1_agreement"]:.1%}' if paired and key != "eager" else "—"
            low, high = min(t["raw_decode_tokens_s"]), max(t["raw_decode_tokens_s"])
            details.append(f'<tr><th>{label}</th><td>{low:.2f}–{high:.2f}</td><td>{t["prefill_ms"]:.2f}</td>'
                           f'<td>{memory}</td><td>{q["correct"]}/{steps}</td><td>{q["mean_nll"]:.3f}</td>'
                           f'<td>{kl}</td><td>{agree}</td></tr>')
        sections.append('</div><div class="scroll"><table><thead><tr><th>Path</th><th>Range, tok/s</th>'
                        '<th>Prefill, ms</th><th>Peak GiB</th><th>Correct</th><th>Mean NLL</th>'
                        '<th>KL</th><th>Top-1 match</th></tr></thead><tbody>'
                        + "".join(details) + '</tbody></table></div></section>')
    env = data["environment"]
    device = escape(str(env.get("gpu") if report["device"].startswith("cuda") else report["device"]))
    title = escape(data["scope"])
    version = escape(data["version"])
    note = ("KL and top-1 match compare predictions with the first eager pass on the same packed weights. "
            "A ratio above 1 means faster grouped decoding." if paired else "This run measured eager execution only.")
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>QuantGran · MoE benchmark</title>
<style>
body{{font:16px/1.5 system-ui,sans-serif;color:#152d40;background:#f4f7f9;margin:auto;max-width:1040px;padding:4vw}}
header{{color:#315573;font-size:14px;font-weight:650}}h1{{line-height:1.2;max-width:850px}}h2{{margin:0 0 8px;font-size:21px}}
section{{background:white;border:1px solid #d5e2ea;padding:24px;margin:24px 0;border-radius:12px}}
b{{font-size:22px;color:#08645d}}.chart{{margin:22px 0}}.bar{{display:grid;grid-template-columns:105px 1fr 110px;align-items:center;gap:12px;margin:9px 0;font-size:14px}}
.bar div,i{{display:block;background:#edf1f5;border-radius:3px;height:16px}}i{{background:#7194b2}}.grouped i{{background:#128279}}
.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}}
td,th{{border-top:1px solid #d9e2ea;padding:10px 7px;text-align:right;font-variant-numeric:tabular-nums}}
th:first-child{{text-align:left}}thead{{color:#496578}}p{{max-width:85ch;color:#456078}}
@media(max-width:540px){{section{{padding:12px}}.bar{{grid-template-columns:85px 1fr 93px;gap:6px;font-size:12px}}}}
</style><header>QUANTGRAN {version} &nbsp; / &nbsp; {device}</header><h1>{title}</h1>
<p>Batch size 1 · {steps} cached steps · {repeats} timed trials per path · one warmup</p>
{''.join(sections)}
<p>Bars show median greedy decode rates. Setup and prefill are excluded. Peak memory counts PyTorch CUDA allocations during timing.</p>
<p>Correct counts next-token predictions on a separate pass using the supplied continuation. Mean NLL is the average negative log likelihood. {note}</p></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = render(json.loads(args.input.read_bytes()))
    with args.output.open("x", encoding="utf8") as out:
        out.write(result)


if __name__ == "__main__":
    main()
