"""Compare the scale-resolution estimate against a small CPU forward-KL sweep."""

import argparse
import json
import math
from pathlib import Path
import platform

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from quantgran import matrices, simulate


PROBES = {
    "prose": "The tide had left a line of shells across the path. At sunrise, Mira walked along the shore and picked up a small piece of blue glass. She held it up to the light and saw",
    "code": "def moving_average(values, width):\n    if width <= 0:\n        raise ValueError('positive window required')\n    for i in range(len(values) - width + 1):\n        yield sum(values[i:i+width]) / width",
    "arithmetic": "A library has 24 shelves. Each shelf holds 15 books. After lending out 48 books, the library has 24 times 15 minus 48 books left. The calculation gives",
    "dialogue": "Can I take the train to the museum? Yes, take the green line to Central Station and then walk two blocks east. Is it open on Mondays? The museum closes on",
}


@torch.inference_mode()
def run(path, scan):
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.float32
    ).eval()
    params = dict(model.named_parameters())
    ids = {k: tokenizer(v, return_tensors="pt").input_ids for k, v in PROBES.items()}
    counts = {k: v.shape[1] - 1 for k, v in ids.items()}

    def logp(tokens):
        logits = model(input_ids=tokens, use_cache=False).logits[0, :-1]
        return logits.log_softmax(dim=-1)

    ref = {k: logp(v) for k, v in ids.items()}
    rows = {r["name"]: r for r in scan["rows"]}
    scores = {}
    for label, bits, group in [("g64", 4, 64)] + [(str(b), b, None) for b in range(4, 9)]:
        seen = set()
        # Each trial uses original checkpoint weights. Never round a rounded matrix.
        for name, x in matrices(path):
            if name not in rows or list(x.shape) != rows[name]["shape"]:
                raise ValueError("Use the scan from this checkpoint with the default pattern")
            params[name].copy_(simulate(x, bits, group))
            seen.add(name)
        if seen != set(rows):
            raise ValueError("Checkpoint and scan disagree")
        means = {}
        for key, tokens in ids.items():
            p = ref[key]
            means[key] = (p.exp() * (p - logp(tokens))).sum(-1).mean().item()
        means["pooled"] = sum(counts[k] * means[k] for k in counts) / sum(counts.values())
        scores[label] = means
        print(label, means, flush=True)

    def crossing(key):
        threshold = 2 * scores["g64"][key]
        for bit in range(4, 9):
            value = scores[str(bit)][key]
            if value <= threshold:
                estimate = None
                if bit > 4 and value > 0:
                    prev = scores[str(bit - 1)][key]
                    estimate = bit - 1 + math.log(prev / threshold) / math.log(prev / value)
                return dict(first_pass=bit, interpolated=estimate)
        return dict(first_pass=None, interpolated=None)

    return dict(checkpoint_folder=path.name, torch=torch.__version__,
                transformers=transformers.__version__, python=platform.python_version(),
                device="cpu", dtype="float32", positions=counts,
                predicted_bits=scan["equivalent_bits"], kl_nats=scores,
                crossings={k: crossing(k) for k in [*counts, "pooled"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("scan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.suffix != ".json" or args.output.resolve() == args.scan.resolve():
        parser.error("Supply a separate JSON output file")
    result = run(args.checkpoint, json.loads(args.scan.read_text(encoding="utf-8")))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
