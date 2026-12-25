"""Screen completed CUDA runs separately and optionally write an offline report."""

import argparse
from html import escape
from importlib.resources import files
import json
from pathlib import Path

from .hardware import RULES, load_benchmark, recommend_hardware

MODEL_NAMES = {"qwen": "Qwen2.5-1.5B", "phi": "Phi-2", "pythia": "Pythia-1.4B"}


def analyze_runs(root, **options):
    """Discover completed runs recursively, preserving distinct trials and models."""
    root = Path(root)
    reports = []
    for path in sorted(root.rglob("benchmark.json")):
        run = load_benchmark(path.parent)
        report = recommend_hardware(run, **options)
        if "projection_check" in run:
            report["projection_check"] = run["projection_check"]
        reports.append(report)
    if not reports:
        raise ValueError(f"No benchmark.json under {root}")
    return reports


def _overview(reports):
    if len(reports) < 2:
        return ""
    rows = []
    for index, report in enumerate(reports, 1):
        name = report["manifest"]["model"]
        fp, nf = (report["metrics"][k] for k in ("fp16", "nf4"))
        memory = nf["allocated_gib"] / fp["allocated_gib"] - 1
        speed = nf["decode_tokens_s"] / fp["decode_tokens_s"] - 1
        pick = (report["selected"] or "No match").upper()
        rows.append(f'<tr><th><a href="#run-{index}">{escape(MODEL_NAMES.get(name, name))}</a></th>'
                    f'<td>{memory:+.1%}</td><td>{speed:+.1%}</td><td>{nf["forward_kl"]:.5f}</td>'
                    f'<td class="pick">{pick}</td></tr>')
    return f"""<section><h2>NF4 compared with FP16</h2>
    <p>Each percentage uses the same model’s FP16 result. Select a model to inspect its measurements.</p>
    <div class="scroll"><table><thead><tr><th>Model</th><th>Peak allocated</th>
    <th>Decode speed</th><th>Forward KL</th><th>Selection</th></tr></thead>
    <tbody>{"".join(rows)}</tbody></table></div></section>"""


def _projections(report):
    check = report.get("projection_check")
    if not check:
        return ""
    methods = check["methods"]
    columns = "".join(f"<th>{escape(k.upper())}</th>" for k in methods)
    kl = "".join(f'<td>{row["kl"]:.7f}</td>' for row in methods.values())
    bpw = "".join(f'<td>{row["bpw"]:.5f}</td>' for row in methods.values())
    layers = "<br>".join(escape(k) for k in check["layers"])
    return f"""<details><summary>Four methods on {len(check["layers"])} projections</summary>
    <p>Only these weights were reconstructed. This check is excluded from the hardware selection.</p>
    <small>{layers}</small><div class="scroll"><table>
    <thead><tr><th>Metric</th>{columns}</tr></thead>
    <tbody><tr><th>Forward KL</th>{kl}</tr><tr><th>Bits per weight</th>{bpw}</tr></tbody></table></div>
    <small>Group size {check["group"]} · NF4 backend {escape(check["nf4_backend"])}</small></details>"""


def _section(report, index):
    manifest = report["manifest"]
    gpu = manifest["environment"]["gpu"]
    model = MODEL_NAMES.get(manifest["model"], manifest["model"])
    rows = report["metrics"]
    ref = rows["fp16"]
    table = []
    for name in ("fp16", "nf4"):
        row = rows[name]
        cells = []
        for key in ("allocated_gib", "reserved_gib", "decode_tokens_s", "prefill_ms",
                    "forward_kl", "next_token_accuracy", "mean_nll"):
            value = row[key]
            digits = ".2%" if key == "next_token_accuracy" else ".4f" if key == "forward_kl" else ".3f"
            detail = ""
            if "raw_" + key in row:
                raw = row["raw_" + key]
                detail = f"<small>{min(raw):.2f}–{max(raw):.2f}</small>"
            if key in ("reserved_gib", "decode_tokens_s"):
                width = 100 * value / max(m[key] for m in rows.values())
                detail += f'<i style="width:{width:.2f}%"></i>'
            cells.append(f"<td>{value:{digits}}{detail}</td>")
        table.append(f'<tr class="{name}"><th>{name.upper()}</th>{"".join(cells)}</tr>')
    mem = rows["nf4"]["allocated_gib"] / ref["allocated_gib"] - 1
    speed = rows["nf4"]["decode_tokens_s"] / ref["decode_tokens_s"] - 1
    selected = (report["selected"] or "No match").upper()
    return f"""<article id="run-{index}">
    <header><div><small>RUN {index:02d} &nbsp; / &nbsp; {escape(gpu)}</small>
    <h2>{escape(model)}</h2></div><strong>{selected}</strong></header>
    <p>{ref["prompt_tokens"]} prompt tokens · {ref["decode_steps"]} cached steps ·
    {ref["warmup_runs"]} warmup · {ref["repeats"]} timed trials · {ref["positions"]} scored positions</p>
    <div class="scroll"><table>
    <thead><tr><th>Format</th><th>Allocated<br>GiB</th><th>Reserved<br>GiB</th>
    <th>Decode<br>tokens/s</th><th>Prefill<br>ms</th><th>Forward<br>KL</th>
    <th>Next-token<br>accuracy</th><th>Mean<br>NLL</th></tr></thead>
    <tbody>{"".join(table)}</tbody></table></div>
    <p class="delta">NF4 vs FP16 &nbsp; {mem:+.1%} peak allocated memory &nbsp; · &nbsp;
    {speed:+.1%} decode throughput</p>
    <div class="reasons"></div>
    {_projections(report)}
    <small>{escape(report["run_id"])} &nbsp; / &nbsp; snapshot {escape(manifest["snapshot"])}</small>
    </article>"""


def render_hardware(reports):
    """Generate a page for reports created using the same limits and objective."""
    template = files("quantgran").joinpath("hardware.html").read_text(encoding="utf-8")
    # Embedded JSON must never contain a literal closing script tag.
    data = json.dumps(dict(rules=RULES, reports=reports), allow_nan=False).replace("<", r"\u003c")
    sections = "".join(_section(rep, i) for i, rep in enumerate(reports, 1))
    before, after = template.split("<!--RUNS-->")
    return before + _overview(reports) + sections + after.replace("/*DATA*/", data, 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    from ._version import __version__
    parser.add_argument("--version", action="version", version=f"QuantGran {__version__}")
    parser.add_argument("root", type=Path, help="One run or a directory of downloaded runs")
    for key, (_, direction, label) in RULES.items():
        parser.add_argument("--" + key.replace("_", "-"), type=float, help=f"{direction} {label}")
    parser.add_argument("--objective", choices=["speed", "memory"], default="speed")
    parser.add_argument("--html", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    try:
        options = {key: getattr(args, key) for key in RULES}
        reports = analyze_runs(args.root, objective=args.objective, **options)
        if args.html and args.html.suffix.lower() != ".html":
            parser.error("Use an .html output file")
        if args.json and (args.json.suffix.lower() != ".json" or args.json.name.lower() in
                          {"manifest.json", "benchmark.json", "fp16.json", "nf4.json", "projections.json"}):
            parser.error("Choose a separate .json summary filename")
        if args.json:
            args.json.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if args.html:
            args.html.write_text(render_hardware(reports), encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for report in reports:
        manifest = report["manifest"]
        print(report["run_id"], manifest["model"], manifest["environment"]["gpu"],
              "->", report["selected"] or "no match")
        for name, reasons in report["excluded"].items():
            print("  ", name, "failed", ", ".join(reasons))


if __name__ == "__main__":
    main()
