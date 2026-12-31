"""Make a standalone HTML report from a validated four-way GPU benchmark."""
from argparse import ArgumentParser
from html import escape
import json
from pathlib import Path

from .joint_report import PATHS, LABELS, render as validate


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f3f6f7;color:#193445;font:16px/1.5 system-ui,sans-serif}
main{max-width:1170px;margin:auto;padding:42px 3vw 74px}h1,h2,h3{letter-spacing:-.035em;line-height:1.12}
h1{font-size:clamp(34px,5vw,58px);margin:10px 0}h2{margin:38px 0 12px}h3{margin:24px 0 12px}
b,strong,a,summary{color:#026454}small,th{color:#526977}p{max-width:910px}
aside{background:#e0f2ed;border-left:4px solid #057968;padding:14px 20px;margin:20px 0}
section,pre{overflow:auto}table{border-collapse:collapse;font-variant-numeric:tabular-nums;
width:100%;font-size:14px;background:white}th,td{white-space:nowrap;text-align:right;
padding:10px 12px;border-bottom:1px solid #dce5ea}th:first-child,td:first-child{text-align:left}
i{background:#7896aa;display:block;height:6px;margin-top:5px;border-radius:2px}td.bar{min-width:130px}
tr.winner i{background:#087967}tr.combined{background:#eaf6f1}
summary{padding:12px 0;font-weight:650;cursor:pointer}details{border-bottom:1px solid #cbdbe0}
pre{max-height:58vh;background:#142e3e;color:#e5f6f4;padding:14px}small{overflow-wrap:anywhere}
.loss{color:#9d3a1b}
@media print{main{padding:0}table{font-size:10px}th,td{padding:4px}section{overflow:visible}}
"""


def table(headers, rows):
    return ("<section><table><thead><tr>" + "".join(f"<th>{escape(x)}</th>" for x in headers)
            + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></section>")


def delta(value):
    return f'<td class="{"loss" if value < 0 else ""}">{value:+.1f}%</td>'


def render(data):
    validate(data)
    if data["device"] == "cpu":
        raise ValueError("Expected GPU measurements")
    meta = " · ".join([data["device"], "PyTorch "+data["torch"], "Triton "+data["triton"],
                       "Transformers "+data["transformers"]])
    models = [m for m in data["models"].values() if "skipped" not in m]
    models.sort(key=lambda m: -max(map(int, m["paths"][PATHS[0]]["runs"])))
    page = [f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>QuantGran | GPU weight and cache benchmark</title><style>{STYLE}</style><body><main>
<b>QUANTGRAN &nbsp; / &nbsp; {escape(data['version'])} &nbsp; / &nbsp; GPU EXPERIMENT</b>
<h1>INT4 weights and K8/V4 cache</h1>
<small>{escape(meta)}</small>
<p>Each test pairs one pretrained model and one prompt with four configurations.
All paths use CUDA Graph replay. The baseline uses FP16 weights and cache.
K8/V4 reads older INT8 keys and INT4 values directly, keeping the latest 64 tokens in FP16.
INT4 applies to decoder linear projections.</p>
<h2>Combined compression vs FP16</h2>
<p>Rates measure warm decode. Time saved covers prefill and generation.
Peak savings use PyTorch allocations during the timed request. Negative savings mean a regression.
Select a model to inspect all four controls.</p>"""]
    overview, controls, quality = [], [], []
    for i, model in enumerate(models):
        name = escape(model["model"].split("/")[-1])
        paths = model["paths"]
        sizes = [paths[k]["model_bytes"]/2**30 for k in PATHS]
        controls.append(f'<h2 id="model{i}">{name}</h2><small>{escape(model["revision"])}</small>')
        controls.append(f"<p>{int(model['packed_layers'])} packed projections. Parameter and buffer storage "
                        f"changed from {sizes[0]:.3f} to {sizes[3]:.3f} GiB.</p>")
        base = paths[PATHS[0]]
        for n in sorted(base["runs"], key=int, reverse=True):
            group = [paths[k]["runs"][n] for k in PATHS]
            a, z = group[0], group[-1]
            end = str(a["generated"])
            start, finish = a["points"][end], z["points"][end]
            change = 100*(finish["tokens_s"]/start["tokens_s"]-1)
            overview.append(f'<tr><td><a href="#model{i}">{name}</a></td><td>{int(n):,}</td>'
                            f'<td>{int(end):,}</td><td>{start["tokens_s"]:.2f}</td><td><b>{finish["tokens_s"]:.2f}</b></td>'
                            + delta(change) + delta(100*(1-finish["total_ms"]/start["total_ms"]))
                            + delta(100*(1-z["peak_bytes"]/a["peak_bytes"])) + "</tr>")
            controls.append(f"<h3>{int(n):,} prompt tokens</h3>")
            rows = []
            for count in sorted(a["points"], key=int):
                top = max(r["points"][count]["tokens_s"] for r in group)
                for j, r in enumerate(group):
                    p = r["points"][count]
                    speed = p["tokens_s"]
                    cls = ("combined " if j == 3 else "") + ("winner" if speed == top else "")
                    rows.append(f"""<tr class="{cls}"><td>{LABELS[j]}</td><td>{int(count):,}</td>
<td class="bar">{speed:.2f}<i style="width:{100*speed/top:.2f}%"></i></td>
<td>{r['prefill_ms']:.1f}</td><td>{p['total_ms']/1000:.3f}</td>
<td>{r['peak_bytes']/2**30:.3f}</td><td>{r['kv_bytes']/2**20:.2f}</td>
<td>{r['setup_ms']/1000:.2f}</td></tr>""")
            controls.append(table(["Weights / KV", "Output", "Tokens/s", "Prefill ms", "Request s",
                                   "Peak GiB", "KV MiB", "Setup s"], rows))
        if not data["long_only"]:
            ref = base["quality"]
            for j,key in enumerate(PATHS):
                q = paths[key]["quality"]
                flips = [sum(a!=b for a,b in zip(q[t]["predictions"], ref[t]["predictions"])) for t in ("arc","boolq")]
                cls = "combined" if j == 3 else ""
                quality.append(f"""<tr class="{cls}"><td>{name}</td><td>{LABELS[j]}</td>
<td>{q['perplexity']:.3f}</td><td>{100*(q['perplexity']/ref['perplexity']-1):+.2f}%</td>
<td>{q['arc']['correct']}/64</td><td>{q['boolq']['correct']}/64</td>
<td>{flips[0]}</td><td>{flips[1]}</td></tr>""")
    page.append(table(["Model", "Prompt", "Output", "FP16 tok/s", "Combined tok/s", "Rate change",
                       "Time saved", "Peak saved"], overview))
    page.append("""<aside>Compare FP16 / K8V4 with INT4 / K8V4 to isolate the effect of
packing the weights. A smaller KV payload can still have a higher peak during prefill.</aside>""")
    if quality:
        page.append("""<h2>Quality on short prompts</h2><p>Lower perplexity (PPL) is better.
Each model scores 512 held-out WikiText-2 targets across eight windows after 256-token prefills.
Compare within each model. Tokenizers differ. The two-shot ARC-Easy and BoolQ samples include
64 questions each. Flips count predictions that differ from FP16, including changes between
incorrect choices. These tests cannot establish long-context accuracy.</p>""")
        page.append(table(["Model", "Weights / KV", "PPL", "PPL change", "ARC-Easy", "BoolQ", "ARC flips",
                           "BoolQ flips"], quality))
    page.append("""<h2>Timing details</h2><p>Batch size one. Each value uses two warm runs.
Prefill produces the first token. Decode speed covers the remaining tokens. Request time includes
prefill, excluding loading, tokenization, packing and setup. Milestones in a 1,024-token run
are cumulative. KV and peak memory include the full run capacity. KV counts full-attention
payload only. The green bar marks the fastest path for each output length.
Small differences may reflect timing variation.</p>""")
    page.extend(controls)
    page.append("<details><summary>Raw measurements and predictions</summary><pre>"+
                escape(json.dumps(data, indent=2, allow_nan=False))+"</pre></details>")
    return "\n".join([*page,"</main></body></html>",""])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_bytes(render(json.loads(args.input.read_bytes())).encode())
