"""Separate prefill and decode timing, live allocation peaks and kernel traces."""
import argparse
from collections import Counter
from contextlib import ExitStack
import gc
import gzip
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
import traceback

import torch
import transformers as hf
import quantgran as qg
if __package__:
    from .joint_kv import PINS, locate, captured, prefill, size
else:
    from joint_kv import PINS, locate, captured, prefill, size


def phase(call):
    torch.cuda.synchronize()
    start = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    begin = perf_counter()
    call()
    torch.cuda.synchronize()
    return dict(ms=1000*(perf_counter()-begin), start_bytes=start,
                peak_bytes=torch.cuda.max_memory_allocated(), end_bytes=torch.cuda.memory_allocated())


def kernels(call):
    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.profiler.ProfilerActivity.CUDA in torch.profiler.supported_activities():
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities) as prof:
        call()
        torch.cuda.synchronize()
    times, counts = Counter(), Counter()
    for event in prof.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            times[event.name] += event.time_range.elapsed_us()
            counts[event.name] += 1
    return dict(cuda_us=sum(times.values()), cuda_events=sum(counts.values()),
                top=[dict(kernel=k[:200], us=v, calls=counts[k]) for k,v in times.most_common(15)])


def components(model, call):
    # Record events on the model stream, without synchronizing each layer.
    events = []
    def start(name):
        def hook(module, args):
            a = torch.cuda.Event(enable_timing=True)
            a.record()
            events.append([name, a, None, torch.cuda.max_memory_allocated()])
        return hook
    def stop(module, args, output):
        b = torch.cuda.Event(enable_timing=True)
        b.record()
        events[-1][2] = b
        events[-1].append(torch.cuda.max_memory_allocated())
    with ExitStack() as stack:
        for i,layer in enumerate(model.model.layers):
            for name in ("self_attn", "mlp"):
                module = getattr(layer, name)
                stack.callback(module.register_forward_pre_hook(start(f"{i}.{name}")).remove)
                stack.callback(module.register_forward_hook(stop).remove)
        stat = phase(call)
    totals = Counter()
    peaks = []
    for name, a, b, before, after in events:
        totals[name.split(".")[1]] += a.elapsed_time(b)
        if after > before:
            peaks.append(dict(module=name, peak_bytes=after))
    return dict(phase=stat, device_ms=dict(totals), peak_increases=peaks)


def profile_case(model, ids, compressed, out, save):
    gc.collect()
    torch.cuda.empty_cache()
    out["before_capture_bytes"] = torch.cuda.memory_allocated()
    with captured(model, ids, 255, compressed) as state:
        def prompt():
            prefill(state, ids)
        def decode():
            for _ in range(32):
                state.step()
        out["prefill"] = phase(prompt)
        out["decode_32"] = phase(decode)
        out["kv_bytes"] = getattr(state, "storage_bytes", sum(
            (l.keys.numel()+l.values.numel())*2 for l in state.cache.layers if hasattr(l, "keys") and l.keys is not None))
        save()
        out["components"] = components(model, prompt)
        save()
        for name, call in (("decode", decode), ("prefill", prompt)):
            try:
                out[name+"_trace"] = kernels(call)
            except Exception as exc:
                out[name+"_trace"] = {"unavailable":str(exc)[-300:]}
            save()


def run(model, ids, out, save):
    for compressed in (False, True):
        name = "k8v4" if compressed else "fp16"
        row = out[name] = {}
        try:
            profile_case(model, ids, compressed, row, save)
            print(name, row["prefill"], row["decode_32"], row["components"]["device_ms"], file=sys.stderr)
        except Exception as exc:
            traceback.print_exc()
            row["failure"] = str(exc)[-500:]
        save()


@torch.inference_mode()
def main(compare=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hub", action="append", type=Path, required=True)
    p.add_argument("--models", nargs="+", choices=("qwen2","qwen3"), default=["qwen2","qwen3"])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--progress", action="store_true")
    p.add_argument("--length", type=int, default=32768)
    args = p.parse_args()
    raw = gzip.decompress(args.data.read_bytes())
    data = dict(version=qg.__version__, torch=str(torch.__version__), transformers=hf.__version__,
                device=torch.cuda.get_device_name(), data_sha256=hashlib.sha256(raw).hexdigest(),
                weights="int4", prompt=args.length, records_sdpa_arguments=False, models={})
    def save():
        text = json.dumps(data, allow_nan=False)
        tmp = args.output.with_suffix(".part")
        tmp.write_bytes(text.encode())
        tmp.replace(args.output)
        if args.progress:
            print("QGJSON "+text, flush=True)
    def trial(key, out):
        folder = locate(args.hub,key)
        tokenizer = hf.AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        ids = tokenizer.encode(json.loads(raw)["wiki"], add_special_tokens=False)[:args.length]
        if len(ids) != args.length:
            raise ValueError("Insufficient prompt")
        source = hf.AutoModelForCausalLM.from_pretrained(folder, local_files_only=True, use_safetensors=True,
            trust_remote_code=False, dtype=torch.float16, attn_implementation="sdpa").eval().half().cuda()
        model = qg.pack_int4_model(source)
        del source
        gc.collect()
        torch.cuda.empty_cache()
        out["model_bytes"] = size(model)
        save()
        prompt = torch.tensor([ids], device="cuda")
        if compare:
            if __package__:
                from .chunk_compare import compare_chunks
            else:
                from chunk_compare import compare_chunks
            compare_chunks(model, prompt, out, save)
        else:
            run(model, prompt, out, save)
    for key in args.models:
        gc.collect()
        torch.cuda.empty_cache()
        out = data["models"][key] = dict(model=PINS[key][0], revision=PINS[key][1])
        print("Loading", key, file=sys.stderr, flush=True)
        save()
        try:
            if key == "qwen3" and torch.cuda.mem_get_info()[0]<40*2**30:
                raise RuntimeError("Need 40 GiB free to pack the 14B model")
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                trial(key, out)
            stream.synchronize()
        except Exception as exc:
            traceback.print_exc()
            out["failure"] = str(exc)[-500:]
        save()
    data["finished"] = True
    save()


if __name__ == "__main__":
    main()
