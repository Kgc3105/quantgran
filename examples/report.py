"""Render the bundled Qwen experiments together without loading model weights."""

from html import escape
import json
from pathlib import Path

from quantgran import recommend
from quantgran.__main__ import render


LABELS = {
    "g64": "INT4 · groups of 64",
    "channel": "INT4 · per channel",
    "learned": "Learned grid",
    "top10": "Learned + largest 0.001%",
    "top100": "Learned + largest 0.01%",
    "random100": "Learned + random 0.01%",
}


def summary(trial, sensitivity):
    results = trial["results"]
    rows = []
    for name, r in sorted(results.items(), key=lambda pair: pair[1]["kl"]):
        rows.append(f'<tr data-size="{r["bpw"]}" data-kl="{r["kl"]}">'
                    f'<th>{LABELS[name]}</th><td>{r["bpw"]:.6f}</td>'
                    f'<td>{r["relative_mse"]:.3%}</td><td>{r["perplexity"]:,.2f}</td>'
                    f'<td>{r["kl"]:.4f}</td></tr>')
    layers = {}
    for row in sensitivity["rows"]:
        layers.setdefault(row["name"], {})[row["trial"]] = row
    probes = []
    for name, data in sorted(layers.items(), key=lambda pair: -pair[1]["learned"]["kl"]):
        probes.append(f'<tr><th>{escape(name)}</th><td>{data["learned"]["fisher_score"]:.6f}</td>'
                      f'<td>{data["learned"]["kl"]:.6f}</td><td>{data["top100"]["kl"]:.6f}</td>'
                      f'<td>{data["g64"]["kl"]:.6f}</td></tr>')
    selected = recommend(results, max_kl=0.5, max_bpw=4.25)
    return f"""
<style>
fieldset{{border:none;margin:1em 0;padding:1em 1.4em;background:#e0f0ea;border-radius:8px}}
label{{display:inline-block;margin:4px 18px 4px 0}}
input{{width:6em;font:inherit;padding:4px;border:1px solid #98aaa0;border-radius:4px}}
output{{display:block;font-weight:650;color:#0e514c;margin-top:8px}}
tr.picked{{background:#c4e7dc}}
</style>
<h2>Which measured option fits your limits?</h2>
<p>WikiText-2 test subset · {len(trial["parquet_rows"])} articles × {trial["positions_per_article"]}
next-token positions. Lower KL means closer predictions to the FP32 baseline.
Baseline perplexity was {trial["baseline_perplexity"]:.2f}. Costs model the scanned weights only.</p>
<fieldset>
<label>Maximum mean KL <input type="number" min="0" step="any" id="quality" value="0.5"></label>
<label>Maximum bits per weight <input type="number" min="0" step="any" id="size" value="4.25"></label>
<output id="choice">Smallest passing option · {LABELS[selected] if selected else 'None'}</output>
</fieldset>
<article><table id="trials"><thead><tr><th>Trial</th><th>Bits / weight</th><th>Relative MSE</th>
<th>Perplexity</th><th>KL in nats</th></tr></thead><tbody>{''.join(rows)}</tbody></table></article>
<p>All learned trials share one fitted grid per matrix. Only the restored weights change.
This comparison screens the six measured trials on the same passages. Confirm the choice on
fresh samples before deployment.</p>
<h2>What changes when only one matrix is replaced?</h2>
<p>Six projections selected by peak retention. Each trial starts from the original model.
The empirical Fisher score uses two final-token gradients. The three KL columns use two separate
prompts. These small probes illustrate how to check a ranking.</p>
<article><table><thead><tr><th>Matrix</th><th>Fisher · learned</th><th>Learned KL</th>
<th>Top 0.01% KL</th><th>G64 KL</th></tr></thead><tbody>{''.join(probes)}</tbody></table></article>
<script>
const fields = ['quality', 'size'].map(id => document.getElementById(id));
function choose() {{
  const [kl, size] = fields.map(el => el.valueAsNumber);
  let best = null;
  for (const row of document.querySelectorAll('#trials tbody tr')) {{
    row.classList.remove('picked');
    if (+row.dataset.kl <= kl && +row.dataset.size <= size &&
        (!best || +row.dataset.size < +best.dataset.size)) best = row;
  }}
  if (best) best.classList.add('picked');
  document.getElementById('choice').textContent = best
    ? 'Smallest passing option · ' + best.cells[0].textContent
    : 'No measured option passes both limits.';
}}
fields.forEach(el => el.addEventListener('input', choose));
choose();
</script>"""


if __name__ == "__main__":
    folder = Path("benchmarks")
    scan, trial, sensitivity = [json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
                                for name in ("qwen-codebook", "rescue", "sensitivity")]
    if trial["checkpoint_folder"] != sensitivity["checkpoint_folder"]:
        raise ValueError("Trial checkpoints differ")
    page = render(scan, "Qwen2.5-0.5B-Instruct")
    start = page.index("<h2>")
    page = page[:start] + summary(trial, sensitivity) + page[start:]
    (folder / "qwen-report.html").write_text(page, encoding="utf-8")
