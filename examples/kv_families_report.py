"""Render an offline, self-contained cross-model KV benchmark from raw JSON."""
from argparse import ArgumentParser
from html import escape
from importlib.resources import files
import json
from pathlib import Path
from statistics import median

from quantgran import __version__


LABELS = {"fp16": "FP16 eager", "reference": "K8/V4 eager", "fp16_graph": "FP16 graph",
          "masked_64": "K8/V4 graph"}
STYLE = """
*{box-sizing:border-box}body{font:16px/1.55 system-ui;color:#1d3440;background:#f4f7f8;
max-width:1160px;margin:auto;padding:42px 3vw 84px}
h1,h2,h3{letter-spacing:-.035em;line-height:1.1}h1{font-size:clamp(32px,5vw,54px);margin:12px 0}
h2{margin-top:42px}h3{margin-top:32px}p{max-width:860px}small,th{color:#536978}
a,b,summary{color:#05675e}summary{cursor:pointer;padding:10px 0;font-weight:600}
section,pre{overflow:auto}table{background:white;width:100%;border-collapse:collapse;
font-size:14px;font-variant-numeric:tabular-nums}
td,th{white-space:nowrap;padding:12px;text-align:right;border-bottom:1px solid #e0e8ed}
td:first-child,th:first-child{text-align:left}i{display:block;height:6px;background:#527c9d;margin-top:4px}
.yes,.yes i{color:#00645a}.yes i{background:#088776}.no{color:#9d341c}
tr.direct{background:#e2f4f0}pre{padding:20px;color:#e8f7f7;background:#142e3e;
max-height:70vh;font:13px/1.5 monospace}details{border-bottom:1px solid #d3dfe3}
"""


def table(headings, rows):
    head = "".join(f"<th>{escape(value)}</th>" for value in headings)
    return f"<section><table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></section>"


def details(title, body):
    return f"<details><summary>{escape(title)}</summary><pre>{escape(body)}</pre></details>"


def render(data):
    if data["version"] != __version__ or not data["cuda"]:
        raise ValueError("Use the matching QuantGran checkout and a CUDA report")
    meta = " · ".join([data["device"], "PyTorch "+data["torch"], "Triton "+data["triton"],
                       "Transformers "+data["transformers"]])
    page = [f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>QuantGran | KV across models</title><style>{STYLE}</style><body>
<b>QUANTGRAN &nbsp; / &nbsp; {escape(__version__)} &nbsp; / &nbsp; GPU BENCHMARK</b>
<h1>Does a smaller KV cache speed up decoding?</h1>
<small>{escape(meta)}</small>
<p>Compare graphs with the same FP16 model weights, batch size one and prompt length.
K8/V4 uses INT8 keys, INT4 values and a recent window of 64 FP16 tokens.
The direct path reads packed history inside attention. <a href="#code">See the code</a></p>
<h2>Warm decode</h2>
<p>Median tokens per second across {int(data["repeats"])} runs of {int(data["steps"])} steps.
Rate and estimated request time changes are relative to the FP16 graph. A negative time
change means a faster request, including prefill. KV savings cover full-attention storage only.
The tiny Llama uses random weights.</p>"""]
    overview, sections = [], []
    for i, (label, model) in enumerate(data["models"].items()):
        name = escape(label)
        title = f'<h2 id="m{i}">{name}</h2>'
        if "failure" in model or "skipped" in model:
            reason = escape(model.get("failure", model.get("skipped", "")))
            overview.append(f'<tr><td>{name}</td><td colspan="7">Incomplete · {reason}</td></tr>')
            continue
        sections.append(title)
        sections.append(f"<small>{model['layers']} layers · head width {model['head_dim']} · "
                        f"{escape(model['revision'] or 'random weights, seed 107')}</small>")
        session = "matched" if model["stream_match"] else "differed"
        sections.append(f"<p>Streaming the first prompt again after a different request {session} "
                        "the original generation.</p>")
        for length, rows in model["rows"].items():
            d, base, ref = rows["masked_64"], rows["fp16_graph"], rows["reference"]
            speed = 100*(d["tokens_s"]/base["tokens_s"]-1)
            color = "yes" if speed >= 0 else "no"
            duration = {k: v["prefill_ms"] + data["steps"]*median(v["ms"]) for k, v in rows.items()}
            change = 100*(duration["masked_64"]/duration["fp16_graph"]-1)
            latency_color = "yes" if change <= 0 else "no"
            saved = 100*(1-d["kv_bytes"]/ref["original_bytes"])
            overview.append(f"""<tr><td><a href="#m{i}">{name}</a></td><td>{int(length):,}</td>
<td>{base['tokens_s']:.2f}</td><td><b>{d['tokens_s']:.2f}</b></td>
<td class="{color}">{speed:+.1f}%</td><td class="{latency_color}">{change:+.1f}%</td>
<td>{saved:.1f}%</td><td>{d['top1']:.1%}</td></tr>""")
            sections.append(f"<h3>{int(length):,} prompt tokens</h3>")
            lines = []
            best = max(r["tokens_s"] for r in rows.values())
            for key, label_text in LABELS.items():
                r = rows[key]
                request = duration[key]
                cls = "direct yes" if key == "masked_64" else ""
                lines.append(f"""<tr class="{cls}"><td>{label_text}</td>
<td>{r['tokens_s']:.2f}<i style="width:{100*r['tokens_s']/best:.1f}%"></i></td>
<td>{r['setup_ms']:.1f}</td><td>{r['prefill_ms']:.1f}</td><td>{request:.1f}</td>
<td>{r['peak_bytes']/2**20:,.1f}</td><td>{r['kl']:.6g}</td><td>{r['top1']:.1%}</td></tr>""")
            sections.append(table(["Path", "Tokens/s", "Setup ms", "Prefill ms", "Est. request ms",
                                   "Peak MiB", "KL vs FP16", "Top-1"], lines))
            sections.append(f"""<p>Direct KV uses <b>{d['kv_bytes']/2**20:.2f} MiB</b> for {ref['full_layers']}
full-attention layers, down from {ref['original_bytes']/2**20:.2f} MiB in FP16.
Add {d['workspace_bytes']/2**20:.2f} MiB of shared scratch and
{d['recurrent_bytes']/2**20:.2f} MiB of state for {ref['excluded']} other layers.</p>
<p>Against eager K8/V4 the direct graph ran at {d['tokens_s']/ref['tokens_s']:.2f}× the rate.
Top-1 agreement was {d['packed_top1']:.1%} and mean KL was {d['packed_kl']:.6g}.
First-token agreement with eager FP16 was {'yes' if d['prefill_match'] else 'no'}.</p>""")
    page.append(table(["Model", "Prompt", "FP16 graph", "K8/V4 graph", "Rate Δ", "Time Δ", "KV saved", "Top-1 vs FP16"],
                      overview))
    page.extend(sections)
    page.append("""<h2>How to read the results</h2>
<p>Logit comparisons use teacher forcing with the eager FP16 continuation of a synthetic prompt.
Top-1 measures agreement, not correctness on a task. Rows use the same prompt within a model.
The results describe one GPU and a short sample. Small differences may be timing noise.</p>
<p>Setup includes graph capture where applicable and can include compilation.
Estimated request time adds median prompt time to median warm decode time for the tested steps.
It excludes setup and tokenization. Peak memory is the PyTorch allocation high-water mark
during timing, including weights. The direct run explicitly selects a 64-token tile and causal mask.
The FP16 graph uses a static cache. Automatic selection is a separate mode.</p>
<h2>Ring buffer checks</h2>""")
    lines = []
    for k in data["kernels"]:
        cells = (f'<td colspan="3">{escape(k["failure"])}</td>' if "failure" in k else
                 f'<td>{k["steps"]}</td><td>{k["codes_exact"]}</td><td>{k["worst_relative_l2"]:.6g}</td>')
        lines.append(f'<tr><td>{k["width"]}</td><td>{k["block"]}</td>{cells}</tr>')
    page.append(table(["Head width", "Tile", "Updates", "Exact codes", "Worst relative L2"], lines))
    page.append('<h2 id="code">Source and data</h2>')
    for name in ("fast_kv.py", "_kv_direct.py", "decode_graph.py"):
        page.append(details("quantgran/"+name, files("quantgran").joinpath(name).read_text(encoding="utf-8")))
    for name in ("kv_families.py", "kv_direct.py", "kv_smoke.py"):
        page.append(details("examples/"+name, Path(__file__).with_name(name).read_text(encoding="utf-8")))
    page.append(details("Raw measurements", json.dumps(data, indent=2, allow_nan=False)))
    return "\n".join([*page, "</body></html>"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_bytes((render(json.loads(args.input.read_bytes())) + "\n").encode("utf-8"))
