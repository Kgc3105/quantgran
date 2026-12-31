"""Offline cross-family checks for direct K8/V4 text decoding."""
import argparse
import gc
import json
from pathlib import Path
from time import perf_counter
import traceback

import torch
import transformers as hf
import triton

import quantgran as qg
from quantgran.evaluation import _scores
from quantgran.fast_kv import _DirectState, _layout, _probe
if __package__:
    from .kv_direct import check_kernel, measure, make
    from .kv_smoke import load
else:
    from kv_direct import check_kernel, measure, make
    from kv_smoke import load


SNAPSHOTS = {
    "Qwen3.5-4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "Qwen2.5-1.5B": "8faed761d45a263340a0528343f099c05c9a4323",
    "Qwen3-14B": "40c069824f4251a91eefaf281ebe4c544efd3e18",
}


def find(hubs, name):
    for hub in hubs:
        path = hub / ("models--Qwen--"+name) / "snapshots" / SNAPSHOTS[name]
        if ((path/"config.json").is_file() and (path/"tokenizer.json").is_file()
                and any(path.glob("*.safetensors"))):
            return path
    return None


def compare(model, ids, steps, repeats):
    rows = {}
    for name in ("fp16", "reference", "fp16_graph", "masked_64"):
        torch.cuda.synchronize()
        start = perf_counter()
        with make(model, ids, steps, name) as decoder:
            torch.cuda.synchronize()
            setup_ms = (perf_counter()-start)*1000
            if name == "fp16":
                forced, baseline = _probe(decoder, ids, steps)
                tokens, logits = forced, baseline
            else:
                tokens, logits = _probe(decoder, ids, steps, forced)
            if name == "reference":
                packed = logits
            scores = _scores(logits, baseline.argmax(-1), baseline)
            row = measure(decoder, ids, steps, repeats)
            row.update(kl=scores["kl_sum"]/steps, top1=scores["correct"]/steps,
                       prefill_match=torch.equal(forced[0], tokens[0]), setup_ms=setup_ms)
            if name == "reference":
                kv = decoder.measurements["kv"]
                row.update(kv_bytes=kv["stored_bytes"], original_bytes=kv["original_bytes"],
                           full_layers=len(kv["layers"]), excluded=kv["excluded_layers"])
            if isinstance(decoder, _DirectState):
                checks = _scores(logits, packed.argmax(-1), packed)
                row.update(kv_bytes=decoder.storage_bytes, recurrent_bytes=decoder.recurrent_bytes,
                           workspace_bytes=decoder.workspace_bytes, packed_kl=checks["kl_sum"]/steps,
                           packed_top1=checks["correct"]/steps)
            rows[name] = row
            print(ids.size(1), name, round(row["tokens_s"], 2), "tokens/s",
                  "KL", round(row["kl"], 7), "top1", row["top1"], flush=True)
        del decoder
    return rows


def trial(path, out, lengths, steps, repeats):
    torch.manual_seed(107)
    model, ids = load(path, "cuda")
    model.half()
    out.update(model_type=model.config.model_type, head_dim=_layout(model)[1],
               layers=model.config.num_hidden_layers, attention=model.config._attn_implementation, rows={})
    print(out["model_type"], "layers", out["layers"], "head width", out["head_dim"], flush=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for length in lengths:
            out["rows"][str(length)] = compare(model, ids(length, 0), steps, repeats)
    stream.synchronize()
    # Use the public API separately and check replay against fresh decoding
    # after reusing the same buffers on a different prompt.
    first, second = ids(512, 0), ids(512, 131)
    with qg.fast_kv_session(model, first, new_tokens=9, causal_mask=True, backend="graph", block=64) as run:
        original = run.generate(first)
        other = run.generate(second)
        reset = torch.cat(list(run.stream(first)), dim=1)
        out.update(stream_match=torch.equal(original, reset), distinct_prompts=not torch.equal(first, second),
                   changed_generation=not torch.equal(original, other), session=run.measurements)
        if not out["stream_match"]:
            raise RuntimeError("Cache replay drifted across requests")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", required=True)
    parser.add_argument("--hub", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.steps, args.repeats) < 1:
        parser.error("Use positive steps and repeats")
    torch.manual_seed(107)
    data = dict(cuda=True, version=qg.__version__, torch=str(torch.__version__), triton=triton.__version__,
                transformers=hf.__version__, device=torch.cuda.get_device_name(), steps=args.steps,
                repeats=args.repeats, models={}, kernels=[])
    for width, block in ((256, 32), (256, 64), (128, 64), (32, 64)):
        try:
            data["kernels"].append(check_kernel(block, width))
        except Exception as error:
            traceback.print_exc()
            data["kernels"].append(dict(width=width, block=block, failure=str(error)[-500:]))
    for name in (*SNAPSHOTS, "Llama-tiny"):
        gc.collect()
        torch.cuda.empty_cache()
        path = find(args.hub, name) if name in SNAPSHOTS else None
        out = data["models"][name] = dict(pretrained=path is not None)
        if name in SNAPSHOTS and not path:
            out["skipped"] = "Pinned checkpoint missing"
        elif name == "Qwen3-14B" and torch.cuda.mem_get_info()[0] < 34*2**30:
            out["skipped"] = "Insufficient free GPU memory for 14B FP16 test"
        else:
            try:
                print("Testing", name, flush=True)
                out["revision"] = path.name if path else None
                lengths = (512, 4096) if name == "Qwen3.5-4B" else (512,)
                trial(path, out, lengths, args.steps, args.repeats)
            except Exception as error:
                traceback.print_exc()
                out["failure"] = f"{type(error).__name__}: {str(error)[-700:]}"
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
