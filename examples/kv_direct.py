"""Offline Qwen2 or Llama K8/V4 ablation, including two matched FP16 controls."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch
import transformers
import triton

import quantgran as qg
from quantgran.decode_graph import _DecodeState
from quantgran.evaluation import _scores
from quantgran.fast_kv import _DirectState, _Store, _probe
from quantgran.inference import _Eager
from quantgran.kv import _History, _KVDecoder, _pack
from quantgran._kv_direct import _advance, attend
from quantgran._kv_triton import expand
if __package__:
    from .kv_smoke import load
else:
    from kv_smoke import load


def check_kernel(block, d=128):
    # Include partial tiles, unused capacity, boundary crossings and a complete ring wrap.
    heads, groups, recent, start, steps = 2, 6, 64, 83, 70
    cap = start + steps
    shape = (1, heads, cap, d)
    keys = torch.randn(shape, device="cuda", dtype=torch.float16)
    values = torch.randn_like(keys)
    keys[:, :, start-recent] = 0
    values[:, :, start-recent] = 0
    cfg = qg.KVConfig(8, 4, recent)
    kh, vh = (_History(n, cfg, cap) for n in (8, 4))
    store = _Store(keys.device, heads, d, cap, recent)
    store.prefill(keys[:, :, :start], values[:, :, :start])
    kh.append(keys[:, :, :start])
    vh.append(values[:, :, :start])
    parts = triton.cdiv(cap-recent, block) + triton.cdiv(recent+1, block)
    scratch = [torch.empty((heads*groups, parts, *dims), device="cuda") for dims in ((d,), (), ())]
    position = torch.tensor([[start]], device="cuda")
    errors = []
    for i in range(start, cap):
        q = torch.randn((1, heads*groups, 1, d), device="cuda", dtype=torch.float16)
        k, v = keys[:, :, i:i+1].contiguous(), values[:, :, i:i+1].contiguous()
        out = attend(store, q, k, v, position, scratch, block, d**-.5)
        kk = kh.append(k).repeat_interleave(groups, dim=1).float()
        vv = vh.append(v).repeat_interleave(groups, dim=1).float()
        target = ((q.float() @ kk.transpose(-1, -2)) * d**-.5).softmax(-1) @ vv
        errors.append((out.float()-target).norm()/target.norm())
        position.add_(1)
    for src, bits, codes, scales in ((keys, 8, store.keys, store.ks), (values, 4, store.values, store.vs)):
        expected, scale = _pack(src[0, :, :-recent], bits)
        torch.testing.assert_close(codes, expected, rtol=0, atol=0)
        torch.testing.assert_close(scales, scale.squeeze(-1), rtol=2e-7, atol=0)
    worst = torch.stack(errors).max().item()
    if not worst < .001:
        raise RuntimeError(f"Attention relative error {worst}")
    return dict(block=block, steps=steps, width=d, worst_relative_l2=worst, codes_exact=True)


def expanded(store, q, k, v, position, scratch, block, scale, prefix):
    # Ablation: same ring update, then materialize K/V and call PyTorch SDPA.
    h, cap, d = store.keys.shape
    ring = store.recent_keys.size(1)
    _advance[(h,)](k, v, position, store.keys, store.values, store.ks, store.vs,
                   store.recent_keys, store.recent_values, cap, ring, d, num_warps=1)
    keys = expand(store.keys[None], store.ks[None], store.recent_keys[None], prefix, 8)
    vals = expand(store.values[None], store.vs[None], store.recent_values[None], prefix, 4)
    return torch.nn.functional.scaled_dot_product_attention(q, keys, vals, scale=scale, enable_gqa=True)


def profile(decoder, ids):
    decoder.prefill(ids)
    torch.cuda.synchronize()
    original = _History.append

    def instrumented(*a):
        with torch.profiler.record_function("kv_append"):
            return original(*a)

    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.profiler.ProfilerActivity.CUDA in torch.profiler.supported_activities():
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with patch.object(_History, "append", instrumented), torch.profiler.profile(activities=activities) as prof:
        decoder.step()
        torch.cuda.synchronize()
    events = prof.key_averages()
    keep = {"kv_append", "cudaLaunchKernel", "cudaGraphLaunch", "aten::cat", "aten::copy_",
            "aten::round", "aten::amax", "aten::stack", "aten::clone"}
    return {e.key: dict(count=e.count, cpu_total_us=e.cpu_time_total,
                        device_total_us=getattr(e, "device_time_total", 0.))
            for e in events if e.key in keep or "cudaLaunchKernel" in e.key}


@contextmanager
def make(model, ids, steps, name):
    if name == "fp16":
        state = _Eager(model)
    elif name == "reference":
        state = _KVDecoder(model, qg.KVConfig(8, 4, 64), ids.shape[1]+steps, {})
    elif name == "fp16_graph":
        state = _DecodeState(model, ids, steps)
        state.capture(ids)
    else:
        block = int(name.split("_")[-1])
        state = _DirectState(model, ids, steps, 64, block, causal_mask=name == "masked_64")
        if name.startswith("expanded"):
            state.attend = lambda *a: expanded(*a, prefix=ids.size(1)-64+state.steps)
        if name.startswith(("graph", "masked")):
            state.capture(ids)
    try:
        yield state
    finally:
        if isinstance(state, _DecodeState):
            state.closed = True
            state.graph = None
            state.attend = None
        state.cache = None
        torch.cuda.synchronize()


def measure(state, ids, steps, repeats):
    samples, prefill = [], []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(repeats):
        start = perf_counter()
        state.prefill(ids)
        torch.cuda.synchronize()
        mid = perf_counter()
        for _ in range(steps):
            state.step()
        torch.cuda.synchronize()
        samples.append(1000*(perf_counter()-mid)/steps)
        prefill.append(1000*(mid-start))
    return dict(ms=samples, tokens_s=1000/median(samples), prefill_ms=median(prefill),
                peak_bytes=torch.cuda.max_memory_allocated())


def run(model, ids, steps, repeats):
    trials = {}
    for name in ("fp16", "reference", "fp16_graph", "expanded_64", "direct_64",
                 "graph_32", "graph_64", "graph_128", "masked_64"):
        torch.cuda.synchronize()
        start = perf_counter()
        with make(model, ids, steps, name) as state:
            torch.cuda.synchronize()
            setup = 1000*(perf_counter()-start)
            if name == "fp16":
                forced, baseline = _probe(state, ids, steps)
                labels = baseline.argmax(-1)
                logits = baseline
            else:
                predictions, logits = _probe(state, ids, steps, forced)
            if name == "reference":
                packed = logits
            result = _scores(logits, labels, baseline)
            quality = _scores(logits, packed.argmax(-1), packed) if name != "fp16" else None
            row = measure(state, ids, steps, repeats)
            row.update(setup_ms=setup, kl=result["kl_sum"]/steps, top1=result["correct"]/steps)
            row["prefill_match"] = name == "fp16" or torch.equal(predictions[0], forced[0])
            if quality:
                row.update(packed_kl=quality["kl_sum"]/steps, packed_top1=quality["correct"]/steps)
            if name == "reference":
                row["kv_bytes"] = state.measurements["kv"]["stored_bytes"]
                row["original_bytes"] = state.measurements["kv"]["original_bytes"]
            if isinstance(state, _DirectState):
                row.update(kv_bytes=state.storage_bytes, workspace_bytes=state.workspace_bytes)
            if name in ("fp16", "reference", "direct_64", "graph_64") and ids.size(1) == 512:
                try:
                    row["profile"] = profile(state, ids)
                except RuntimeError as exc:
                    row["profile_error"] = str(exc)[:120]
            trials[name] = row
            print(ids.size(1), name, round(row["tokens_s"], 2), "tokens/s", "KL", row["kl"], flush=True)
        del state
    return trials


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--cuda", action="store_true", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    torch.manual_seed(71)
    data = dict(cuda=True, device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                triton=triton.__version__, transformers=transformers.__version__, version=qg.__version__,
                pretrained=bool(args.checkpoint), steps=args.steps, repeats=args.repeats, rows={})
    try:
        data["kernels"] = [check_kernel(b) for b in (32, 64, 128)]
        print("Kernel checks", data["kernels"], flush=True)
        model, ids = load(args.checkpoint, "cuda")
        model.half()
        data["model"] = model.config.model_type
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for length in (512, 4096):
                data["rows"][str(length)] = run(model, ids(length, 0), args.steps, args.repeats)
        stream.synchronize()
        prompt = ids(512, 0)
        with qg.fast_kv_session(model, prompt, new_tokens=9, repeats=2) as session:
            first = session.generate(prompt)
            session.generate(ids(512, 99))
            second = torch.cat(list(session.stream(prompt)), dim=1)
            data["auto"] = dict(selected=session.backend, trials=session.measurements,
                                stream_match=torch.equal(first, second))
            print("Auto", data["auto"], flush=True)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        data["failure"] = f"{type(exc).__name__}: {str(exc)[-1500:]}"
    args.output.write_text(json.dumps(data, allow_nan=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
