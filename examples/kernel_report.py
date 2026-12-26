"""Verify and render one complete Qwen --optimize run without using a GPU."""
import argparse
import hashlib
from html import escape
from importlib.resources import files
import json
import math
from pathlib import Path
from statistics import median

from examples.kernel_bench import compare_paths, summarize
from examples.gpu import MODELS


LABELS = ("FP16", "Stock NF4", "NF4 + MLP", "NF4 + MLP + attention")
GRAPHS = ("fp16_graph", "stock_graph", "mlp_graph", "attention_graph")
QWEN35_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
QWEN14_REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"


def checked_rows(data, n):
    """Pool the two stock trials only for eager NF4. Keep all graph baselines separate."""
    base = data["fp16"][n]
    groups = [[base], [data["stock_before"][n], data["stock_after"][n]]]
    checks = [None, None]
    for name in ("gate_up_down", "mlp_attention"):
        candidate = data["candidates"][name]
        checks.append(candidate["quality" if n == "64" else "quality_512"])
        groups.append([candidate["timings"][n]])
    hybrid = data["model"] == "qwen35-4b"
    qwen14 = data["model"] == "qwen3-14b"
    layers = 40 if qwen14 else (32 if hybrid else 28)
    for name, counts in zip(GRAPHS, ([0, 0, 0], [0, 0, 0], [layers, 0, 0], [layers] * 3)):
        row = data["graphs"][name][n]
        if hybrid and row["quality"].get("reset_ok") is not True:
            raise ValueError(f"Missing or failed hybrid cache reset check for {name}")
        if qwen14:
            if any(row["quality"].get(key) is not True for key in ("prefill_top1", "reset_ok")):
                raise ValueError(f"Failed prefill or cache reset check for {name}")
            if name == "attention_graph" and (row.get("norm_calls") != 160 or
                                              not 0 <= row.get("probe_relative_l2", 1) <= .005):
                raise ValueError("Missing or failed Qwen3-14B kernel check")
        if row["captured_calls"] != counts:
            raise ValueError(f"Unexpected captured layer counts for {name}")
        groups.append([row])
        checks.append(row["quality"])
    result = []
    for index, (group, check) in enumerate(zip(groups, checks)):
        graph = index >= 4
        if check is not None and (check["accepted"] is not True or check["positions"] != 64
                                  or not 0 <= check["kl_from_stock"] <= .005
                                  or not .95 <= check["top1_agreement"] <= 1):
            raise ValueError("Failed the cached output check")
        for row in group:
            if (row["decode_steps"] != base["decode_steps"] or row["decode_steps"] <= 0
                    or row["peak_allocated_bytes"] <= 0):
                raise ValueError("Inconsistent workload or memory measurement")
            if graph:
                if not math.isfinite(row["setup_ms"]) or row["setup_ms"] <= 0:
                    raise ValueError("Invalid graph preparation time")
            elif row["prompt_tokens"] != int(n) or row["batch_size"] != 1:
                raise ValueError("Expected matching batch-one prompts")
            for field in ("prefill_ms", "decode_tokens_s"):
                raw = row["raw_" + field]
                if (len(raw) != base["repeats"] or not raw
                        or not all(math.isfinite(x) and x > 0 for x in raw)
                        or not math.isclose(median(raw), row[field])):
                    raise ValueError(f"Invalid raw samples or median for {field}")
        speeds = [x for r in group for x in r["raw_decode_tokens_s"]]
        label = LABELS[index % 4]
        if qwen14 and index % 4 == 3:
            label += " + RMSNorm"
        result.append(dict(label=label, tps=median(speeds), low=min(speeds), high=max(speeds),
                           prefill=median([x for r in group for x in r["raw_prefill_ms"]]),
                           gib=max(r["peak_allocated_bytes"] for r in group) / 2**30,
                           setup=group[0].get("setup_ms"), quality=check))
    return result


def _section(n, rows, scale):
    target = rows[7]["tps"]
    gains = [target / rows[i]["tps"] - 1 for i in (5, 4, 6)]
    parts = [f"""<section><h2>{n} prompt tokens</h2>
    <p>With replay, the combined NF4 kernels delivered <b>{target:.2f} tokens/s</b>.
    Throughput changed by {gains[0]:+.1%} vs stock NF4, {gains[1]:+.1%} vs FP16
    and {gains[2]:+.1%} vs the MLP kernels alone.</p>
    <div><table><thead><tr><th>Path</th><th>Decode tok/s</th><th>Trial range</th>
    <th>Prefill ms</th><th>Setup ms</th><th>Peak GiB</th><th>Top-1 match</th><th>Mean KL</th></tr></thead>"""]
    for title, group in (("CUDA graph replay", rows[4:]), ("Eager execution", rows[:4])):
        parts.append(f'<tbody><tr><th colspan="8">{title}</th></tr>')
        for r in group:
            q = r["quality"]
            quality = (f'<td>{q["top1_agreement"]:.1%}</td><td>{q["kl_from_stock"]:.7f}</td>'
                       if q else '<td colspan="2">Reference</td>')
            setup = f'{r["setup"]:.1f}' if r["setup"] else "—"
            parts.append(f"""<tr><td>{r['label']}</td><td><b>{r['tps']:.2f}</b>
            <i style="width:{100*r['tps']/scale:.3f}%"></i></td>
            <td>{r['low']:.2f}–{r['high']:.2f}</td><td>{r['prefill']:.2f}</td>
            <td>{setup}</td><td>{r['gib']:.3f}</td>{quality}</tr>""")
        parts.append("</tbody>")
    return "".join(parts) + "</table></div></section>"


def render(data):
    supported = {"qwen": ("Qwen2.5-1.5B", MODELS["qwen"][1]),
                 "qwen35-4b": ("Qwen3.5-4B", QWEN35_REVISION),
                 "qwen3-14b": ("Qwen3-14B", QWEN14_REVISION)}
    if data["model"] not in supported or data["snapshot"] != supported[data["model"]][1]:
        raise ValueError("Unexpected Qwen checkpoint")
    model_name = supported[data["model"]][0]
    source = files("quantgran").joinpath("qwen_nf4.cu").read_text(encoding="utf-8").encode()
    if data["model"] == "qwen3-14b":
        source += b"\n" + files("quantgran").joinpath("qwen14.cu").read_text(encoding="utf-8").encode()
        if hashlib.sha256(source).hexdigest() != data["cuda_source_sha256"]:
            raise ValueError("Use the matching Qwen3-14B CUDA source")
    if hashlib.sha256(source).hexdigest() != data["cuda_source_sha256"]:
        archived = Path(__file__).resolve().parents[1] / "benchmarks/kernels/20261225T054358_608511Z/qwen_nf4.cu"
        if not archived.is_file() or hashlib.sha256(archived.read_text(encoding="utf-8").encode()).hexdigest() != data["cuda_source_sha256"]:
            raise ValueError("Use the CUDA source revision that produced these results")
    groups = {n: checked_rows(data, n) for n in ("64", "512")}
    if data["comparison"] != summarize(data) or data["optimization"] != compare_paths(data):
        raise ValueError("Inconsistent saved comparisons")
    scale = max(row["tps"] for group in groups.values() for row in group)
    parts = "".join(_section(n, rows, scale) for n, rows in groups.items())
    env = data["environment"]
    description = " · ".join(f"{escape(key)} {escape(str(value))}" for key, value in env["packages"].items())
    return """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>QuantGran · Qwen decode measurements</title><style>
    body{font:16px/1.6 system-ui;color:#173441;background:#f1f6f5;margin:3% auto;padding:0 16px;max-width:1120px}
    section{background:white;padding:2%;margin:2em 0;border-radius:14px}div{overflow:auto}
    h1,h2{margin:0;line-height:1.25}table{width:100%;white-space:nowrap;border-collapse:collapse}
    th,td{text-align:right;padding:8px;border-bottom:1px solid #dde4eb;font-variant-numeric:tabular-nums}
    th,footer{font-size:14px}td:first-child,th:first-child{text-align:left}
    tbody th{background:#edf5f3}b{color:#00695c}i{display:block;height:5px;background:#008276;border-radius:4px}
    tbody+tbody i{background:#4a68bf}tr:hover{background:#f2f8fa}footer{overflow-wrap:anywhere}
    </style><main><b>QUANTGRAN &nbsp; / &nbsp; CUDA BENCHMARK</b>
    <h1>""" + f"""{model_name} · Single-request decode</h1>
    <p>{escape(env['gpu'])} · Batch size 1 · {data['fp16']['64']['decode_steps']} cached steps per trial.
    Rates are medians of {data['fp16']['64']['repeats']} timed trials per path and prompt, except eager stock NF4
    which pools two runs bracketing the custom kernels. All bars use the same scale.</p>
    {parts}<footer><p>Setup includes graph preparation and warmup. Decode rates exclude setup and prefill.
    Peak memory is the maximum allocation recorded by PyTorch. Graph and eager paths use different
    cache layouts and masks. Compare rows within each group to isolate the effect of custom kernels.</p>
    <p>Top-1 agreement and forward KL use 64 fixed cached positions per prompt against the corresponding
    eager reference at the same precision. These checks do not measure task accuracy or NF4 quality relative to FP16.</p>
    <p>{description}<br>Checkpoint {escape(data['snapshot'])}<br>CUDA source SHA-256 {escape(data['cuda_source_sha256'])}</p>
    </footer></main></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".html":
        parser.error("Choose an HTML output file")
    page = render(json.loads(args.run.read_bytes()))
    args.output.write_text(page, encoding="utf-8")
