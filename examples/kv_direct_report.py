"""Render a self-contained experiment report with the tested source code."""
from argparse import ArgumentParser
from html import escape
from importlib.resources import files
import json
from pathlib import Path
from statistics import median

from quantgran import __version__


LABELS = {"fp16": "FP16 eager", "reference": "K8/V4 eager (1.8)", "fp16_graph": "FP16 graph",
          "expanded_64": "Fused update + SDPA", "direct_64": "Direct attention",
          "graph_32": "Direct graph · 32", "graph_64": "Direct graph · 64",
          "graph_128": "Direct graph · 128", "masked_64": "Direct graph · 64 + mask"}


def render(data, prior=None):
    if data.get("failure") or data["version"] != __version__:
        raise ValueError("Use the matching QuantGran checkout and a completed report")
    model = "Qwen2.5-1.5B" if data["model"] == "qwen2" and data["pretrained"] else data["model"]
    page = ["""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>QuantGran · K8/V4 experiment</title><style>
*{box-sizing:border-box}body{font:16px/1.55 system-ui;margin:auto;max-width:1100px;padding:4vw 3vw;color:#182d39;background:#fafcfc}
h1,h2{line-height:1.12;letter-spacing:-.035em}h1{font-size:clamp(34px,5vw,58px);margin:.3em 0}
h2{margin-top:2em}small,th{color:#526d77}b,summary,a{color:#00655c}summary{cursor:pointer;padding:12px 0}
table{border-collapse:collapse;background:white;font-variant-numeric:tabular-nums;font-size:14px;width:100%}
th,td{text-align:right;padding:10px 12px;border-bottom:1px solid #dae4e6;white-space:nowrap}
th:first-child,td:first-child{text-align:left}td:nth-child(2){min-width:135px}
section,pre{overflow:auto}i{display:block;height:7px;border-radius:2px;margin-top:4px}
pre{font:13px/1.55 monospace;background:#102535;color:#daf7f1;padding:18px;max-height:65vh}
p{max-width:850px}article{background:#e3f4f0;border-left:4px solid #078876;padding:16px 20px}
</style><body>""",
            f"<b>QUANTGRAN &nbsp; / &nbsp; {escape(data['version'])}</b><h1>Direct K8/V4 attention</h1>",
            f"<p>{escape(model)} · {escape(data['device'])} · PyTorch {escape(data['torch'])} · "
            f"Triton {escape(data['triton'])}</p>",
            f"<p>Median warm decode speed over {data['repeats']} runs of {data['steps']} steps. "
            "Batch size one, FP16 weights, 64 recent tokens. Setup and prefill are timed separately. "
            "Quality compares logits along the same FP16 token history. "
            "Tile sizes are in tokens. <a href='#code'>Read the source</a></p>"]
    for length, trials in data["rows"].items():
        maximum = max(t["tokens_s"] for t in trials.values())
        winner = max((k for k in trials if k.startswith("graph_")), key=lambda k: trials[k]["tokens_s"])
        best = trials[winner]
        base = trials["reference"]
        ratio = best["tokens_s"] / base["tokens_s"]
        graph = best["tokens_s"] / trials["fp16_graph"]["tokens_s"]
        saved = 100*(1-best["kv_bytes"]/base["original_bytes"])
        page.append(f"<h2>{int(length):,} prompt tokens</h2><article><b>{LABELS[winner]}</b> "
                    f"ran at {ratio:.2f}× the K8/V4 eager rate and {graph:.2f}× the FP16 graph rate. "
                    f"KV storage fell {saved:.1f}% relative to FP16.</article>")
        if "masked_64" in trials:
            native, masked = trials["graph_64"], trials["masked_64"]
            page.append(f"<p>With 64-token tiles the explicit mask changed prefill from "
                        f"{native['prefill_ms']:.1f} to {masked['prefill_ms']:.1f} ms. "
                        f"Warm decode reached <b>{masked['tokens_s']:.2f} tokens/s</b> with the mask. "
                        f"Cache storage was {masked['kv_bytes']/2**20:.2f} MiB plus "
                        f"{masked['workspace_bytes']/2**20:.2f} MiB shared scratch.</p>")
        page.append("<section><table>"
                    "<tr><th>Path</th><th>Tokens/s</th><th>KV MiB</th><th>Peak MiB</th><th>Setup ms</th>"
                    "<th>Prefill ms</th><th>Request ms*</th><th>KL to FP16</th><th>Top-1</th></tr>")
        for key, row in trials.items():
            mib = row.get("kv_bytes", base["original_bytes"])/2**20
            color = "#147e75" if key.startswith("graph_") else "#6084a3"
            page.append(f"<tr><td>{LABELS[key]}</td><td>{row['tokens_s']:.2f}"
                        f"<i style='width:{100*row['tokens_s']/maximum:.2f}%;background:{color}'></i></td>"
                        f"<td>{mib:.2f}</td><td>{row['peak_bytes']/2**20:.1f}</td><td>{row['setup_ms']:.1f}</td>"
                        f"<td>{row['prefill_ms']:.1f}</td>"
                        f"<td>{row['prefill_ms'] + data['steps']*median(row['ms']):.1f}</td>"
                        f"<td>{row['kl']:.6f}</td><td>{100*row['top1']:.2f}%</td></tr>")
        page.append(f"</table></section><small>* Approximate warm request, median prefill plus {data['steps']} "
                    "median decode steps. Setup is excluded. Scroll horizontally for quality metrics.</small>"
                    "<details><summary>Raw measurements and profiler counts</summary>"
                    f"<pre>{escape(json.dumps(trials, indent=2))}</pre></details>")
        if prior:
            page.append("<details><summary>Repeatability · first run vs follow-up</summary>"
                        "<section><table><tr><th>Path</th><th>First tokens/s</th><th>Follow-up tokens/s</th>"
                        "<th>First prefill ms</th><th>Follow-up prefill ms</th></tr>")
            for key, first in prior["rows"][length].items():
                second = trials[key]
                page.append(f"<tr><td>{LABELS[key]}</td><td>{first['tokens_s']:.2f}</td>"
                            f"<td>{second['tokens_s']:.2f}</td><td>{first['prefill_ms']:.1f}</td>"
                            f"<td>{second['prefill_ms']:.1f}</td></tr>")
            page.append("</table></section></details>")
    sample = data["rows"]["512"]
    if all("profile" in sample[key] for key in ("fp16", "reference", "direct_64", "graph_64")):
        page.append("<h2>What changed per token?</h2><p>One profiled step at 512 tokens. "
                    "Graph replay submits many GPU operations in one CPU call.</p><section><table>"
                    "<tr><th>Path</th><th>Kernel launches</th><th>Graph launches</th><th>Concatenations</th>"
                    "<th>Copies</th></tr>")
        for key in ("fp16", "reference", "direct_64", "graph_64"):
            counts = sample[key]["profile"]
            page.append(f"<tr><td>{LABELS[key]}</td>" +
                        "".join(f"<td>{counts.get(op, {}).get('count', 0)}</td>" for op in
                                ("cudaLaunchKernel", "cudaGraphLaunch", "aten::cat", "aten::copy_")) + "</tr>")
        page.append("</table></section>")
    page.append("<p>KV MiB excludes shared reduction scratch and graph pools. Peak is the PyTorch "
                "allocated high-water mark. Model-wide performance includes non-attention work. "
                "The best tile above is selected after measurement. Close timings can change order. "
                "Two prompts cannot establish general language quality.</p>")
    page.append("<h2>Kernel checks and automatic selection</h2><pre>" +
                escape(json.dumps(dict(checks=data["kernels"], auto=data["auto"]), indent=2)) + "</pre>")
    page.append("<h2 id='code'>Source code</h2>")
    for name in ("_kv_direct.py", "fast_kv.py", "kv_direct.py", "kv_smoke.py"):
        src = (Path(__file__).with_name(name) if name in ("kv_direct.py", "kv_smoke.py")
               else files("quantgran").joinpath(name))
        page.append(f"<details><summary>{name}</summary><pre>{escape(src.read_text(encoding='utf-8'))}</pre></details>")
    return "".join(page) + "</body></html>"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = json.loads(args.prior.read_bytes()) if args.prior else None
    args.output.write_text(render(json.loads(args.data.read_bytes()), prior), encoding="utf-8", newline="\n")
