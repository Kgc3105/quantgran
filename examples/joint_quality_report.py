"""Self-contained quality report with matched task predictions and window scores."""
from argparse import ArgumentParser
from collections import Counter
from html import escape
from importlib.resources import files
import json
import math
from pathlib import Path

from quantgran import __version__
from .joint_report import LABELS, PATHS, render as validate


STYLE = """
*{box-sizing:border-box}body{max-width:1120px;padding:3vw;margin:auto;background:#f6f8f9;color:#162f3d;
font:16px/1.55 system-ui}p{max-width:830px}h1,h2{line-height:1.15;letter-spacing:-.035em}
h1{font-size:clamp(32px,4.8vw,54px);margin:12px 0}h2{margin-top:40px}
section,pre{overflow:auto}table{border-collapse:collapse;background:white;width:100%;
font-variant-numeric:tabular-nums;font-size:14px}td,th{text-align:right;padding:10px 12px;
white-space:nowrap;border-bottom:1px solid #d6e2e4}td:first-child,th:first-child{text-align:left}
th,small{color:#486372}strong,b,summary{color:#006455}summary{cursor:pointer;padding:12px 0}
tr:last-child td{background:#e7f3f1}pre{background:#172e39;color:#e5f6f2;padding:18px;
max-height:60vh;font:13px/1.5 monospace}.grid{display:grid;grid-template-columns:repeat(64,1fr);
gap:2px;min-width:650px}.item{height:22px;border-radius:2px;background:#d7e2e8;color:#19384d;
font:11px/22px monospace;text-align:center}.hit{background:#137d70;color:white}
.flip{border-bottom:4px solid #e08a08}aside{background:#fff2d6;padding:15px 20px;margin:1.2em 0}
article{background:white;padding:16px;overflow:auto}article b{display:block;font-size:14px;margin:8px 0}
"""


def table(head, rows):
    return ("<section><table><thead><tr>"+"".join(f"<th>{escape(n)}</th>" for n in head)+
            "</tr></thead><tbody>"+"".join("<tr>"+"".join(f"<td>{escape(str(v))}</td>" for v in row)+
            "</tr>" for row in rows)+"</tbody></table></section>")


def render(data):
    validate(data)
    if data["version"] != __version__ or data["device"] != "cpu":
        raise ValueError("Use a matching checkout and the CPU quality results")
    paths = data["paths"]
    base = paths[PATHS[0]]
    page = [f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>QuantGran | Weights and cache quality</title><style>{STYLE}</style><body>
<b>QUANTGRAN &nbsp; / &nbsp; {escape(__version__)} &nbsp; / &nbsp; CPU QUALITY CHECK</b>
<h1>What changes when both weights and cache shrink?</h1>
<small>{escape(data['model'])} · PyTorch {escape(data['torch'])} · FP16 compute</small>
<p>The first row uses the source model. The next two rows change only the cache or only the
weights. The last row uses both. INT4 projection weights are expanded once for CPU evaluation.
K8/V4 packs older keys and values during generation and keeps the newest 64 tokens in FP16.</p>
<p>Perplexity (PPL) is lower when the model assigns more probability to the held-out tokens.
The percentage change uses the FP16 baseline. Task scores count correct choices.</p>"""]
    rows = []
    for label, key in zip(LABELS, PATHS):
        r = paths[key]
        rows.append([label, f"{r['perplexity']:.3f}", f"{100*(r['perplexity']/base['perplexity']-1):+.2f}%",
                     f"{sum(w['correct'] for w in r['windows'])}/512",
                     f"{r['arc']['correct']}/64", f"{r['boolq']['correct']}/64"])
    page.append(table(["Weights / KV", "PPL", "PPL change", "WikiText top-1", "ARC-Easy", "BoolQ"], rows))
    page.append("""<aside>These are small two-shot task samples. A strong answer-letter preference can
mask a change in model quality. The results do not measure GPU speed or memory savings.</aside>""")
    for key, name in (("arc", "ARC-Easy"), ("boolq", "BoolQ")):
        reference = base[key]
        letters = "ABCD" if key == "arc" else "AB"
        most, count = Counter(reference["predictions"]).most_common(1)[0]
        majority = max(Counter(reference["labels"]).values())
        page.append(f"""<h2>{name}</h2><p>Always picking the most common correct label on this subset
would give {majority}/64. The FP16 baseline chose {letters[most]} on {count}/64 items.</p>
<p>Each column is the same question across runs. Green means correct, gray means incorrect
and an orange underline marks a prediction that changed. Hover over a letter for the dataset index.</p>
<article>""")
        for label, key2 in zip(LABELS, PATHS):
            r = paths[key2][key]
            changed = sum(a != b for a,b in zip(reference["predictions"], r["predictions"]))
            page.append(f'<b>{label} · {r["correct"]}/64 correct · {changed} changed</b><div class="grid">')
            for idx, pred, target, old in zip(r["indices"], r["predictions"], r["labels"], reference["predictions"]):
                cls = "item"+(" hit" if pred == target else "")+(" flip" if pred != old else "")
                page.append(f'<span class="{cls}" title="Item {int(idx)} · correct {letters[target]}">{letters[pred]}</span>')
            page.append("</div>")
        page.append("</article>")
    page.append("""<h2>WikiText-2 windows</h2><p>Each window uses 256 prompt tokens and 64
teacher-forced predictions. Overall PPL uses the pooled log losses across all 512 targets.</p>""")
    page.append(table(["First token offset", *LABELS], [[w["start"], *[
        f"{math.exp(paths[k]['windows'][i]['nll']/64):.2f}" for k in PATHS]] for i,w in enumerate(base["windows"])]))
    page.append("<h2>Reproducibility</h2>")
    page.append(f"<p>Snapshot <code>{escape(data['revision'])}</code></p>")
    for name, content in [("Raw results", json.dumps(data, indent=2)),
                          ("Weight packer", files("quantgran").joinpath("int4_model.py").read_text("utf8")),
                          ("CPU experiment", Path(__file__).with_name("joint_cpu.py").read_text("utf8")),
                          ("Benchmark protocol", Path(__file__).with_name("joint_kv.py").read_text("utf8"))]:
        page.append(f"<details><summary>{name}</summary><pre>{escape(content)}</pre></details>")
    return "\n".join([*page, "</body></html>",""])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_bytes(render(json.loads(args.input.read_bytes())).encode())
