import argparse
from html import escape
import json
from pathlib import Path

import torch
from safetensors import SafetensorError

from . import DEFAULT_PATTERN, __version__, analyze, analyze_model, matrices, plan_model


def number(value):
    return "undefined" if value is None else f"{value:.2f}"


def codebook_section(scan):
    if "codebook" not in scan:
        return ""
    summary = scan["codebook"]
    storage = summary["storage"]
    rows = []
    labels = {True: "Reaches", False: "Falls short", None: "Unscored"}
    for row in sorted(scan["rows"], key=lambda r: r["codebook"]["peak_retained"]
                      if r["codebook"]["peak_retained"] is not None else float("inf")):
        fit = row["codebook"]
        predicted, observed = fit["predicted_reach"], fit["reaches_extremes"]
        mismatch = predicted is not None and predicted != observed
        reason = escape(fit["reason"] or labels[predicted])
        ratio = fit["peak_retained"]
        pct = "undefined" if ratio is None else f"{ratio:.1%}"
        rows.append(
            f'<tr class="{"miss" if mismatch else ""}"><th>{escape(row["name"])}</th>'
            f'<td>{pct}</td><td>{fit["relative_mse"]:.2%}</td><td>{reason}</td>'
            f'<td>{labels[observed]}</td><td>{"Miss" if mismatch else ""}</td></tr>'
        )
    return f"""<h2>Does the learned grid reach the extreme weights?</h2>
<section><div><strong>{summary["agreements"]} / {summary["eligible"]}</strong>predictions matched</div>
<div><strong>{summary["missed_extremes"]}</strong>eligible grids fell short</div>
<div><strong>{scan["matrices"] - summary["eligible"]}</strong>matrices unscored</div>
<div><strong>{storage["100"]["bpw"]:.5f}</strong>bits per weight with 100 ppm restored</div></section>
<p>Each grid minimizes squared error with up to 16 levels. A grid reaches the extremes
if its outer level on the peak's side reaches at least half the peak magnitude.
The peak column gives that level as a percentage of the original peak. Rows marked
<em>Miss</em> show where the prediction disagreed with the fit.</p>
<article><table><thead><tr><th>Matrix</th><th>Peak</th><th>Relative MSE</th>
<th>Prediction or exclusion</th><th>Fitted grid</th><th>Check</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></article>
<p>Restoring 10 or 100 weights per million would preserve {storage["10"]["exceptions"]:,}
or {storage["100"]["exceptions"]:,} values respectively, rounding up per matrix.
Storage estimates include centers and sparse indices. A forward pass is needed to
measure the effect on predictions.</p>"""


def storage_section(scan):
    if "storage" not in scan:
        return ""
    rows = []
    for option in scan["storage"]:
        status = {None: "No limit", True: "Fits", False: "Over budget"}[option["fits"]]
        rows.append(f'<tr><th>{option["bits"]} bits</th><td>{option["bytes"]/2**30:.3f}</td>'
                    f'<td>{status}</td></tr>')
    limit = scan["budget_bytes"]
    label = f"Budget of {limit:,} bytes" if limit is not None else "Budget"
    rev = escape(scan["revision"] or "local files")
    labels = {"experts": "routed expert", "shared_expert": "shared expert",
              "mlp": "MLP", "self_attn": "self-attention", "linear_attn": "linear attention"}
    components = " · ".join(f"{n:,} {escape(labels.get(k, k))}" for k, n in scan["components"].items())
    components = "Projection matrices by component<br>" + components
    if "moe" in scan:
        moe = scan["moe"]
        components += (f'</p><p>MoE routing selects {moe["experts_per_token"]} of '
                       f'{moe["experts_per_layer"]} experts in each of {moe["routed_layers"]} routed layers. '
                       f'All experts count toward storage. Router weights retain their original precision.')
    summary = ""
    if "width_summary" in scan:
        summary = (f'<p><b>Error check on {scan["matrices"]} of {scan["projection_count"]} matrices</b><br>'
                   f'{escape(scan["width_summary"])}</p>')
    return f"""<h2>{escape(scan["model"])} · Weight storage</h2>
<p>{rev}<br>{components}</p>
<p>Original tensors occupy {scan["checkpoint_bytes"]/2**30:.3f} GiB.
Estimates apply one width to all {scan["projection_count"]} text projections,
including one 16-bit scale per group of 64. Other tensors retain
{scan["retained_bytes"]/2**30:.3f} GiB at their original precision.
Runtime memory, caches, packing overhead and file headers are excluded.</p>
<article><table><thead><tr><th>Width</th><th>Estimated GiB</th><th>{label}</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></article>{summary}"""


def render(scan, title):
    """Make a self-contained HTML report from the JSON-compatible result."""
    header = _header(title) + storage_section(scan)
    if "rows" not in scan:
        return header + "<p>Header-only plan. No weight errors measured.</p></body></html>"
    return header + _details(scan)


def _details(scan):
    def drop(row):
        return row["tensor"]["relative_mse"] - row["g64"]["relative_mse"]

    def bar(value, color):
        return (f'<td><i style="width:{min(100, 100 * value):.3f}%;background:{color}"></i>'
                f'<span>{value:.2%}</span></td>')

    rows = []
    width_header = width_note = ""
    if "max_relative_mse" in scan:
        width_header = "<th>Min bits G64</th>"
        width_note = (f'<p>The minimum width is the first from 2 through 8 bits with grouped '
                      f'relative weight error at most {scan["max_relative_mse"]:.4%}. '
                      f'{scan["no_passing_width"]} matrices had no passing width.</p>')
    for row in sorted(scan["rows"], key=drop, reverse=True):
        left, right = row["tensor"], row["g64"]
        width = f'<td>{row["minimum_bits_g64"] or "None"}</td>' if width_header else ""
        rows.append(
            f'<tr><th>{escape(row["name"])}</th>'
            + bar(left["relative_mse"], "#fbd7c1")
            + bar(right["relative_mse"], "#99dace")
            + f'<td>{left["zero_fraction"]:.2%}</td>'
            + f'<td>{right["zero_fraction"]:.2%}</td>'
            + f'<td>{number(row["equivalent_bits"])}</td>{width}</tr>'
        )
    return f"""<section><div><strong>{scan["matrices"]:,}</strong>projection matrices</div>
<div><strong>{scan["weights"]:,}</strong>weights scanned</div>
<div><strong>{number(scan["equivalent_bits"])}</strong>estimated per-tensor bits</div>
<div><strong>4.25</strong>bits per weight for grouped INT4</div></section>
<p>The estimate matches typical-weight resolution against INT4 with one scale per
64 inputs. It does not predict task accuracy. The bits per weight above describe
scanned projections only.</p>
{codebook_section(scan)}
<h2>Where does grouping help most?</h2>
<p>Ranked by reduction in relative squared weight error at 4 bits. Bars show error
divided by original weight energy. Zero percentages include any existing zeros.
Estimated bits describe typical-weight resolution for each matrix.</p>{width_note}
<article><table><thead><tr><th>Matrix</th><th>Tensor error</th><th>G64 error</th>
<th>Tensor zeros</th><th>G64 zeros</th><th>Est. bits</th>{width_header}</tr></thead>
<tbody>{''.join(rows)}</tbody></table></article></body></html>"""


def _header(title):
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)} | QuantGran</title>
<style>
body{{font:16px/1.55 system-ui;color:#172b37;background:#f6f7f4;margin:4vw auto;
max-width:1140px;padding:0 4vw}}h1{{font-size:clamp(24px,4vw,46px);line-height:1.15;
letter-spacing:-.04em;margin:.35em 0}}h2{{margin-bottom:0}}b{{color:#11675e}}
p{{max-width:80ch}}section{{border-block:1px solid #b9c8ca;display:flex;gap:3vw;
padding:1em 0;flex-wrap:wrap}}strong{{font-size:27px;display:block}}article{{overflow:auto;
max-height:70vh}}table{{width:100%;border-spacing:0;white-space:nowrap;font:14px monospace;
background:white}}td,th{{padding:10px;text-align:right;border-bottom:1px solid #eee}}
th:first-child{{text-align:left}}thead th{{background:#163643;color:white;position:sticky;
top:0;z-index:1}}td{{position:relative}}i{{position:absolute;left:0;top:15%;height:70%}}
span{{position:relative}}.miss{{background:#ffeddc}}.miss td:last-child{{color:#953b12}}
</style><body><b>QUANTGRAN &nbsp; / &nbsp; SCALE GRANULARITY</b>
<h1>{escape(title)}</h1>"""


def main(argv=None):
    p = argparse.ArgumentParser(description="Compare tensor and 64-input INT4 scales on CPU")
    p.add_argument("--version", action="version", version=f"QuantGran {__version__}")
    p.add_argument("checkpoint", nargs="?", type=Path, help="One safetensors file or shard directory")
    p.add_argument("--demo", action="store_true", help="Scan two built-in matrices without downloading weights")
    p.add_argument("--max-relative-mse", type=float, help="Test grouped widths 2 through 8 against this error limit")
    p.add_argument("--pattern", help="Regex for 2-D weights in a generic local scan")
    p.add_argument("--model", help="Qwen, Llama, Mistral or Mixtral model ID or local directory. Reads weights unless --plan is set")
    p.add_argument("--revision", help="Hugging Face model revision")
    p.add_argument("--plan", action="store_true", help="Estimate checkpoint storage from metadata only")
    p.add_argument("--memory-budget", help="Weight storage limit, e.g. 4GB or 4GiB")
    p.add_argument("--layers", nargs="+", type=int, help="Zero-based decoder layer numbers")
    p.add_argument("--components", nargs="+", choices=["mlp", "linear_attn", "self_attn", "experts", "shared_expert"])
    p.add_argument("--experts", nargs="+", type=int, help="Scan only the specified zero-based routed expert IDs")
    p.add_argument("--device", choices=["cpu", "cuda"], help="Device for model weight diagnostics")
    p.add_argument("--codebook", action="store_true", help="Fit optimal 16-level grids and diagnose extremes")
    p.add_argument("--json", type=Path)
    p.add_argument("--html", type=Path)
    p.add_argument("--title", default="INT4 weight diagnostics")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args(argv)
    if sum(map(bool, (args.checkpoint, args.demo, args.model))) != 1:
        p.error("Choose one checkpoint, --model or --demo")
    if args.pattern is not None and not args.checkpoint:
        p.error("--pattern requires a generic local scan")
    if not args.model and (args.plan or any(x is not None for x in (
            args.layers, args.components, args.experts, args.device, args.memory_budget, args.revision))):
        p.error("Model options require --model")
    if args.plan and (args.layers or args.components or args.experts or args.device or args.codebook or args.max_relative_mse is not None):
        p.error("--plan estimates all text projections without scanning weights")
    if args.threads < 1:
        p.error("Expected a positive thread count")
    for target, suffix in ((args.json, ".json"), (args.html, ".html")):
        if target and target.suffix.lower() != suffix:
            p.error(f"Expected a {suffix} output path")
    torch.set_num_threads(args.threads)
    try:
        if args.model:
            options = dict(memory_budget=args.memory_budget, revision=args.revision)
            if args.plan:
                result = plan_model(args.model, **options)
            else:
                result = analyze_model(args.model, layers=args.layers, components=args.components, experts=args.experts,
                                       device=args.device or "cpu", max_relative_mse=args.max_relative_mse,
                                       codebook=args.codebook, **options)
        else:
            if args.demo:
                regular = torch.linspace(-1, 1, 256).view(2, 128)
                extreme = regular.clone()
                extreme[0, 0] = 70
                items = [("demo.regular", regular), ("demo.outlier", extreme)]
            else:
                items = matrices(args.checkpoint, args.pattern or DEFAULT_PATTERN)
            result = analyze(items, codebook=args.codebook, max_relative_mse=args.max_relative_mse)
        if args.json:
            args.json.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        if args.html:
            args.html.write_text(render(result, args.title), encoding="utf-8")
    except (ValueError, OSError, SafetensorError) as exc:
        p.error(str(exc))
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
