"""Build a self-contained paired throughput report from a single GPU sweep."""
import argparse
import csv
from html import escape
import json
import math
from pathlib import Path
from statistics import median

from examples.throughput import BATCHES, LENGTHS, TEST_SHA256
from examples.gpu import MODELS


def pairs(data):
    """Pair like-for-like observations and preserve OOM outcomes."""
    if data["snapshot"] != MODELS[data["model"]][1] or data["parquet_sha256"] != TEST_SHA256:
        raise ValueError("Unrecognized checkpoint or dataset")
    formats = data["formats"]
    grid = {(b, n) for b in BATCHES for n in LENGTHS}
    tables = {}
    for label in ("fp16", "nf4"):
        result = formats[label]
        q = result["quality"]
        if (not q["starts"] or q["window_length"] <= 0 or
                q["positions"] != len(q["starts"]) * q["window_length"]
                or len(q["starts"]) != len(q["nll_sums"])
                or not math.isclose(math.exp(math.fsum(q["nll_sums"]) / q["positions"]), q["perplexity"])
                or q["starts"] != formats["fp16"]["quality"]["starts"]
                or q["window_length"] != formats["fp16"]["quality"]["window_length"]):
            raise ValueError("Inconsistent quality windows")
        table = {}
        for r in result["timings"]:
            key = (r["batch_size"], r["prompt_tokens"])
            if key in table:
                raise ValueError("Duplicate workload")
            table[key] = r
            if r.get("error") == "CUDA OOM":
                continue
            if r["decode_steps"] != data["decode_steps"] or r["repeats"] != data["repeats"]:
                raise ValueError("Mismatched timing protocol")
            for field in ("decode_tokens_s", "prefill_ms"):
                raw = r["raw_" + field]
                if (len(raw) != data["repeats"] or not all(math.isfinite(x) and x > 0 for x in raw)
                        or not math.isclose(median(raw), r[field])):
                    raise ValueError("Invalid timing samples")
        if set(table) != grid:
            raise ValueError("Incomplete workload grid")
        tables[label] = table
    rows = []
    for length in LENGTHS:
        for batch in BATCHES:
            row = dict(model=data["model"], prompt_tokens=length, batch_size=batch)
            modes = set()
            for label, table in tables.items():
                r = table[batch, length]
                row[label + "_status"] = r.get("error", "ok")
                ok = "error" not in r
                if ok:
                    modes.add(r["last_logits_only"])
                row[label + "_total_tps"] = r["decode_tokens_s"] if ok else None
                row[label + "_per_request_tps"] = r["decode_tokens_s"] / batch if ok else None
                row[label + "_prefill_ms"] = r["prefill_ms"] if ok else None
                row[label + "_allocated_gib"] = r["peak_allocated_bytes"] / 2**30 if ok else None
                row[label + "_reserved_gib"] = r["peak_reserved_bytes"] / 2**30 if ok else None
                row[label + "_ppl"] = formats[label]["quality"]["perplexity"]
            if len(modes) > 1:
                raise ValueError("Mismatched prefill logit modes")
            a, b = row["fp16_total_tps"], row["nf4_total_tps"]
            row["nf4_decode_change_pct"] = 100 * (b / a - 1) if a and b else None
            rows.append(row)
    return rows


def render(data, rows):
    def pair(row, field):
        def cell(label):
            val = row[label + "_" + field]
            return "OOM" if val is None else f"{val:.2f}"
        return f'<td>{cell("fp16")} / {cell("nf4")}</td>'

    lines = []
    for r in rows:
        change = r["nf4_decode_change_pct"]
        diff = "—" if change is None else f"{change:+.1f}%"
        style = "gain" if change is not None and change > 0 else ""
        cells = "".join(pair(r, f) for f in ("total_tps", "per_request_tps", "prefill_ms", "allocated_gib"))
        lines.append(f'<tr><td>{r["prompt_tokens"]}</td><td>{r["batch_size"]}</td>{cells}'
                     f'<td class="{style}">{diff}</td></tr>')
    q = data["formats"]["fp16"]["quality"]
    return f"""<section><h2>{escape(MODELS[data['model']][0])}</h2>
    <p>{escape(data['environment']['gpu'])} · {data['decode_steps']} cached steps ·
    {data['repeats']} timed trials · {q['positions']:,} quality targets</p>
    <b>Sample perplexity &nbsp; {rows[0]['fp16_ppl']:.3f} / {rows[0]['nf4_ppl']:.3f}</b>
    <div><table><thead><tr><th>Prompt</th><th>Batch</th><th>Total tok/s</th>
    <th>Per request tok/s</th><th>Prefill ms</th><th>Peak GiB</th><th>NF4 speed change</th>
    </tr></thead><tbody>{''.join(lines)}</tbody></table></div></section>"""


def report(folder):
    tables, records = [], []
    for key in MODELS:
        path = folder / f"{key}.json"
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["model"] != key:
            raise ValueError("Wrong model file")
        rows = pairs(data)
        records.extend(rows)
        tables.append(render(data, rows))
        valid = [r["nf4_decode_change_pct"] for r in rows if r["nf4_decode_change_pct"] is not None]
        print(key, "NF4 faster by median in", sum(v > 0 for v in valid), "of", len(valid), "matched workloads")
    if not records:
        raise ValueError("No completed model results")
    with (folder / "throughput.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>QuantGran · Throughput</title><style>
    body{font:16px/1.6 system-ui;color:#173441;background:#f1f6f5;margin:4% auto;padding:0 16px;max-width:1120px}
    section{background:white;padding:2%;margin:2em 0;border-radius:14px}div{overflow:auto}
    h2{margin:0}table{width:100%;white-space:nowrap;font-variant-numeric:tabular-nums;border-collapse:collapse}
    th,td{text-align:right;padding:10px;border-bottom:1px solid #dde4eb}th{font-size:14px}
    .gain,b{color:#00695c;font-weight:bold}tr:hover{background:#f2f8fa}</style>
    <main><b>QUANTGRAN &nbsp; / &nbsp; GPU BENCHMARKS</b><h1>Throughput by batch and context</h1>
    <p>Pairs show <b>FP16 / NF4</b>. Positive speed change means higher median NF4 decode throughput.
    Each request in a static batch advances one token at a time. Prefill is timed separately.
    Peak allocated memory includes warmup and excludes loading. OOM means the workload ran out of GPU memory.</p>
    <p>Lower perplexity on the WikiText-2 sample is better within each model. Compare formats at the same
    prompt length and batch size. Small differences may reflect timing noise.</p>"""
    out = folder / "throughput.html"
    out.write_text(page + "".join(tables) + "</main></html>", encoding="utf-8")
    print("Saved", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
