"""Command-line comparison of four-bit projection weights on a local model."""

import argparse
from html import escape
from importlib.metadata import version
import json
from pathlib import Path

import torch

from .projections import compare_projections
from .selection import recommend


def render_comparison(result):
    title = escape(result["checkpoint_folder"])
    rows = []
    metrics = result["results"]
    max_kl = max(max(m["kl"] for m in metrics.values()), 1e-15)
    for name, m in sorted(metrics.items(), key=lambda item: item[1]["kl"]):
        rows.append(f'<tr><th>{escape(name.upper())}</th><td>{m["bpw"]:.5f}</td>'
                    f'<td>{m["payload_bytes"]:,}</td><td>{m["perplexity"]:.3f}</td>'
                    f'<td>{m["next_token_accuracy"]:.1%}</td><td>{m["kl"]:.6f}</td>'
                    f'<td><div style="width:{100*m["kl"]/max_kl:.4f}%"></div></td></tr>')
    detail = []
    for name, row in result["projections"].items():
        errors = ''.join(f'<td>{row["methods"][m]["mse"]:.3g}</td>' for m in metrics)
        detail.append(f'<tr><th>{escape(name)}</th><td>{row["calibration_positions"]}</td>'
                      f'{errors}</tr>')
    headings = ''.join(f'<th>{escape(m.upper())}</th>' for m in metrics)
    baseline = result["baseline"]
    selection = ""
    if "max_kl" in result:
        name = result["recommended"]
        outcome = (f"Smallest passing option · {escape(name.upper())}" if name
                   else "No measured option passes")
        selection = f'<p><b>{outcome}</b> at a mean KL limit of {result["max_kl"]:.6g}.</p>'
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Four-bit comparison | {title}</title>
<style>
body{{color:#15323a;background:#f5f7f4;font:16px/1.55 system-ui;margin:4vw auto;
max-width:1100px;padding:0 4vw}}h1{{font-size:clamp(24px,4vw,42px);line-height:1.2;
overflow-wrap:anywhere;letter-spacing:-.04em}}b{{color:#11675e}}p{{max-width:82ch}}
article{{overflow:auto}}table{{width:100%;border-collapse:collapse;background:white;
font:14px monospace;white-space:nowrap}}th,td{{padding:12px;text-align:right;
border-bottom:1px solid #e0e4e2}}th:first-child{{text-align:left}}
thead{{background:#15323a;color:white}}td div{{height:12px;background:#178478}}
.bar{{min-width:140px}}small{{font-size:14px;color:#425c5f}}
</style><body><b>QUANTGRAN &nbsp; / &nbsp; FOUR-BIT COMPARISON</b>
<h1>{title}</h1>
<p>{result["selected_weights"]:,} weights across {len(detail)} projections ·
{result["group"]} inputs per group · {baseline["positions"]:,} evaluation positions</p>
<h2>How much did predictions change?</h2>
<p>Each trial replaces the selected projections together. All remaining parameters
stay unchanged. Lower forward KL means closer predictions to the original model,
which had perplexity {baseline["perplexity"]:.3f} and next-token accuracy
{baseline["next_token_accuracy"]:.1%} on the same inputs.</p>{selection}
<article><table><thead><tr><th>Method</th><th>Bits / weight</th><th>Bytes</th>
<th>Perplexity</th><th>Accuracy</th><th>KL (nats)</th><th class="bar">Relative KL</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></article>
<p><small>Bytes include packed codes, FP32 group scales and AWQ input scales for the
selected weights. Inference uses reconstructed weights. The table excludes file headers,
other model weights, cache and runtime memory.</small></p>
<h2>Mean squared weight error</h2>
<article><table><thead><tr><th>Projection</th><th>Calibration positions</th>{headings}</tr></thead>
<tbody>{''.join(detail)}</tbody></table></article>
<p><small>NF4 backend · {escape(result["nf4_backend"] or "unused")}. Uniform and NF4 use no calibration.
GPTQ and AWQ are local per-projection implementations. This comparison is specific to
these samples and weights.</small></p></body></html>"""


def _lines(path):
    rows = [s.strip() for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    if not rows:
        raise ValueError(f"Empty sample file {path}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    from ._version import __version__
    parser.add_argument("--version", action="version", version=f"QuantGran {__version__}")
    parser.add_argument("checkpoint", type=Path, help="Local Transformers model directory")
    parser.add_argument("--weight", action="append", required=True, help="Full linear weight name, repeatable")
    parser.add_argument("--calibration", type=Path, required=True, help="UTF-8 text, one passage per line")
    parser.add_argument("--evaluation", type=Path, required=True, help="Separate UTF-8 evaluation file")
    parser.add_argument("--group", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=256, help="Calibration positions per projection")
    parser.add_argument("--nf4-backend", choices=["torch", "bitsandbytes"], default="torch")
    parser.add_argument("--max-kl", type=float, help="Suggest the cheapest passing method")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    if args.threads < 1 or args.max_tokens < 1 or args.group < 2 or args.group % 2:
        parser.error("Use positive thread and token limits and a positive even group size")
    for output, suffix in ((args.json, ".json"), (args.html, ".html")):
        if output and (output.suffix != suffix or output.exists()):
            parser.error(f"Choose a new {suffix} file")
    try:
        calibration, evaluation = _lines(args.calibration), _lines(args.evaluation)
        if set(calibration).intersection(evaluation):
            raise ValueError("Calibration and evaluation passages overlap")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(args.threads)
        tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.checkpoint, local_files_only=True, dtype=torch.float32).eval()

        def encode(rows):
            return [tokenizer(row, return_tensors="pt").input_ids for row in rows]

        result = compare_projections(model, args.weight, encode(calibration), encode(evaluation),
                                     group=args.group, max_tokens=args.max_tokens,
                                     nf4_backend=args.nf4_backend)
        result.update(checkpoint_folder=args.checkpoint.name, torch=torch.__version__,
                      transformers=version("transformers"), device="cpu", dtype="float32",
                      bitsandbytes=version("bitsandbytes") if args.nf4_backend == "bitsandbytes" else None)
        if args.max_kl is not None:
            result["max_kl"] = args.max_kl
            result["recommended"] = recommend(result["results"], max_kl=args.max_kl)
        data = json.dumps(result, indent=2, allow_nan=False)
        if args.json:
            with args.json.open("x", encoding="utf-8") as f:
                f.write(data)
        if args.html:
            with args.html.open("x", encoding="utf-8") as f:
                f.write(render_comparison(result))
        print(data)
    except ImportError as exc:
        parser.error(f'{exc}. Check optional dependencies with python -m pip install "quantgran[compare,nf4]"')
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
