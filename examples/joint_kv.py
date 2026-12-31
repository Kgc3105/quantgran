"""Joint INT4 and K8/V4 benchmark on pinned offline text models, batch size one."""
import argparse
from contextlib import contextmanager
import gc
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
import traceback
from unittest.mock import patch

import torch
import transformers as hf

import quantgran as qg
from quantgran.decode_graph import _DecodeState
from quantgran.fast_kv import _DirectState, _layout
from quantgran.int4_model import _Int4Linear
from quantgran.packing import _decode4


PINS = {
    "qwen2": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "qwen3": ("Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18"),
    "qwen35": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
    "smol": ("HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"),
    "tiny": ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "fe8a4ea1ffedaf415f4da2f062534de366a451e6"),
}
DEMO = """Choose the single best answer. Respond with just its letter.

Question: Which object is commonly used to measure temperature?
A. Ruler
B. Thermometer
C. Compass
D. Clock
Answer: B

Question: Do plants usually require water to grow?
A. Yes
B. No
Answer: A

"""


def locate(hubs, key):
    name, revision = PINS[key]
    for hub in hubs:
        folder = hub / ("models--"+name.replace("/", "--")) / "snapshots" / revision
        if all((folder/n).is_file() for n in ("config.json", "tokenizer.json")) and any(folder.glob("*.safetensors")):
            return folder
    raise FileNotFoundError("No pinned snapshot for " + name)


def prepare(tokenizer, data):
    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False)
    wiki = torch.tensor(encode(data["wiki"]), dtype=torch.long)
    tasks = {}
    for name, letters in (("arc", "ABCD"), ("boolq", "AB")):
        tasks[name] = []
        for row in data[name]:
            query = DEMO + row["query"] + "\nAnswer:"
            full = encode(query)
            # Consume the final prompt token during decode. A prefill-only
            # score would never read from the quantized cache.
            options = [encode(query+" "+c) for c in letters]
            if not all(option[:-1] == full for option in options):
                raise ValueError("Expected a single next token for each choice")
            if len(full)-1 <= 64 or len({option[-1] for option in options}) != len(letters):
                raise ValueError("Invalid choice tokens or prompt length")
            tasks[name].append((row["index"], torch.tensor(full), [o[-1] for o in options], row["answer"]))
    return wiki, tasks


def plan(key, limit):
    # Each tuple is (actual prompt length, generated tokens, repetitions).
    runs = [(512, 1024 if key in ("qwen2", "smol", "tiny") else 256, 2)]
    if key == "qwen2":
        runs.extend((min(n, limit-256), 256, 2) for n in (8192, 16384, 32768))
    if key == "qwen3":
        runs.append((32768, 256, 2))
    if any(n+k-1 > limit for n, k, _ in runs) or len(set(runs)) != len(runs):
        raise ValueError("Invalid context schedule")
    return runs


class FPGraph(_DecodeState):
    def _forward(self, token, pos):
        if token.size(1) == 1 or self.indices.numel() <= 4096:
            return super()._forward(token, pos)
        # Avoid the quadratic static prefill mask. Transformers SDPA crops
        # unused static capacity to the length of this causal prompt.
        if self.hybrid or self.tensor_mask or not self.sdpa:
            raise ValueError("Long FP16 prefill is for full-attention Qwen SDPA only")
        result = self.model(input_ids=token, use_cache=True, past_key_values=self.cache,
                            position_ids=pos, attention_mask={"full_attention": None}, logits_to_keep=1)
        logits = result.logits[:, -1]
        self.token.copy_(logits.argmax(-1, keepdim=True))
        return logits


def prefill(state, ids):
    if state.device.type == "cpu":
        return state.prefill(ids)
    # The one-token graph captures a position tensor, never a Python prompt
    # length. Shorter prefills can reuse this benchmark's fixed capacity.
    if ids.size(1) <= 64 or ids.size(1) > state.indices.numel()-state.max_steps:
        raise ValueError("Prompt outside the planned capacity")
    state.length = ids.size(1)
    if state.indices.numel() <= 4096:
        return state.prefill(ids)
    from torch.nn.attention import sdpa_kernel, SDPBackend
    # Turing lacks FlashAttention. Explicit head expansion avoids the GQA
    # math fallback and its very large attention matrix for both controls.
    # A recording Mock keeps every layer's uncompressed key/value arguments alive.
    with (patch("transformers.integrations.sdpa_attention.use_gqa_in_sdpa", new=_expand_heads),
          sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION])):
        return state.prefill(ids)


def _expand_heads(*args, **kwargs):
    return False


@contextmanager
def captured(model, ids, steps, compressed):
    if ids.size(1)+steps > model.config.max_position_embeddings:
        raise ValueError("Context overflow")
    if compressed:
        state = _DirectState(model, ids, steps, 64, 64, causal_mask=ids.size(1) <= 4096)
    else:
        state = FPGraph(model, ids, steps)
    try:
        # A short warm prompt leaves the allocated KV capacity and attention
        # launch dimensions unchanged. Reset after capturing before timing.
        prefill(state, ids[:, :512])
        for _ in range(3):
            state.step()
        state.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(state.graph, stream=state.stream):
            state.logits = state._decode()
        yield state
    finally:
        torch.cuda.synchronize()
        state.graph = None
        state.cache = None
        state.closed = True


def score(state, wiki, tasks):
    windows = []
    last = len(wiki)-321
    if last < 321*7:
        raise ValueError("Need disjoint perplexity windows")
    for i in range(8):
        start = i*last//7
        block = wiki[start:start+321].to(state.device)
        prefill(state, block[None, :256])
        nll, correct = [], []
        for j in range(256, 320):
            state.step(block[None, j:j+1])
            logits = state.logits[0].float()
            nll.append(-logits.log_softmax(0).gather(0, block[j+1:j+2]))
            correct.append(logits.argmax() == block[j+1])
        windows.append(dict(start=start, nll=torch.cat(nll).double().sum().item(),
                            correct=torch.stack(correct).sum().item()))
    ppl = math.exp(math.fsum(w["nll"] for w in windows)/512)
    if not math.isfinite(ppl):
        raise ValueError("Invalid perplexity")
    results = dict(perplexity=ppl, windows=windows, positions=512)
    for task, items in tasks.items():
        predictions, labels, indices = [], [], []
        for index, tokens, choices, label in items:
            ids = tokens[None].to(state.device)
            prefill(state, ids[:, :-1])
            state.step(ids[:, -1:])
            scores = state.logits[0, choices]
            if not torch.isfinite(scores).all():
                raise ValueError("Nonfinite choice scores")
            predictions.append(scores.argmax().item())
            indices.append(index)
            labels.append(label)
        hits = sum(a == b for a, b in zip(predictions, labels))
        results[task] = dict(indices=indices, predictions=predictions, labels=labels, correct=hits,
                             accuracy=hits/len(items))
    return results


def timed(state, ids, count, repeats):
    samples, initial = [], None
    checkpoints = [n for n in (256, 512, 1024) if n <= count]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(repeats):
        start = perf_counter()
        first = prefill(state, ids).clone()
        torch.cuda.synchronize()
        mid = perf_counter()
        row = {"prefill_ms": (mid-start)*1000}
        previous = 1
        for end in checkpoints:
            for _ in range(end-previous):
                state.step()
            torch.cuda.synchronize()
            row[str(end)] = (perf_counter()-mid)*1000
            previous = end
        if not torch.isfinite(state.logits).all():
            raise ValueError("Nonfinite generation logits")
        pair = [first.item(), state.token.item()]
        if initial is None:
            initial = pair
        elif pair != initial:
            raise ValueError("Replay changed the first or final token")
        samples.append(row)
    peak = torch.cuda.max_memory_allocated()
    pre = median(r["prefill_ms"] for r in samples)
    points = {}
    for n in checkpoints:
        ms = median(r[str(n)] for r in samples)
        points[str(n)] = dict(tokens_s=(n-1)*1000/ms, decode_ms=ms,
                              total_ms=median(r[str(n)]+r["prefill_ms"] for r in samples))
    kinds, d = _layout(state.model)
    dense = kinds.count("full_attention")*state.model.config.num_key_value_heads*d*4*state.indices.numel()
    return dict(prompt=ids.size(1), generated=count, repeats=repeats, prefill_ms=pre, samples=samples,
                points=points, peak_bytes=peak, fp16_kv_bytes=dense, kv_bytes=getattr(state, "storage_bytes", dense),
                workspace_bytes=getattr(state, "workspace_bytes", 0), endpoint_ids=initial)


def check_projections(model):
    """Test both prefill and single-token kernels against the stored codes."""
    checks = {}
    for layer in model.modules():
        if not isinstance(layer, _Int4Linear):
            continue
        key = f"{layer.in_features}x{layer.out_features}-bias{int(layer.bias is not None)}"
        if key in checks:
            continue
        x = torch.randn(1, 3, layer.in_features, dtype=layer.dtype, device=layer.codes.device)
        w = _decode4(layer.codes, layer.scales, None).to(layer.dtype)
        expected = torch.nn.functional.linear(x, w, layer.bias)
        pre = layer(x)
        one = layer(x[:, :1])
        def loss(a, b):
            return ((a.float()-b.float()).norm()/b.float().norm().clamp(min=1e-8)).item()
        errors = dict(prefill=loss(pre, expected), decode=loss(one, expected[:, :1]))
        if not all(v < .005 for v in errors.values()):
            raise RuntimeError(f"INT4 projection failed {key}: {errors}")
        checks[key] = errors
    if not checks:
        raise RuntimeError("No packed projections")
    return checks


def size(model):
    return sum(t.numel()*t.element_size() for t in (*model.parameters(), *model.buffers()))


def trial(key, folder, data, out, save, *, long_only=False):
    tokenizer = hf.AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    wiki, tasks = prepare(tokenizer, data)
    model = hf.AutoModelForCausalLM.from_pretrained(folder, local_files_only=True, use_safetensors=True,
            trust_remote_code=False, dtype=torch.float16, attn_implementation="sdpa").eval().half().cuda()
    runs = plan(key, model.config.max_position_embeddings)
    if long_only:
        runs = runs[1:]
    max_prompt = max(256, max(row[1].numel()-1 for rows in tasks.values() for row in rows))
    out.update(model_type=model.config.model_type, context=model.config.max_position_embeddings,
               wiki_tokens=len(wiki), task_prompt_limit=max_prompt, paths={}, projections={})
    save()
    for weight in ("fp16", "int4"):
        if weight == "int4":
            gc.collect()
            torch.cuda.empty_cache()
            model = qg.pack_int4_model(model)
            gc.collect()
            torch.cuda.empty_cache()
            out["projections"] = check_projections(model)
            out["packed_layers"] = sum(isinstance(l, _Int4Linear) for l in model.modules())
        for compressed in (False, True):
            path = weight + ("_k8v4" if compressed else "_fp16")
            print(key, path, flush=True, file=sys.stderr)
            record = out["paths"][path] = dict(model_bytes=size(model), runs={})
            for length, count, repeats in runs:
                ids = wiki[None, :length].cuda()
                torch.cuda.empty_cache()
                try:
                    start = perf_counter()
                    with captured(model, ids, count-1, compressed) as state:
                        torch.cuda.synchronize()
                        setup = 1000*(perf_counter()-start)
                        result = timed(state, ids, count, repeats)
                        result["setup_ms"] = setup
                        record["runs"][str(length)] = result
                        print(" ", length, count, round(result["points"][str(count)]["tokens_s"], 2),
                              "tok/s", flush=True, file=sys.stderr)
                    del state
                except Exception as exc:
                    traceback.print_exc()
                    record["runs"][str(length)] = {"failure": str(exc)[-500:]}
                save()
            if not long_only:
                try:
                    if max_prompt+64 > model.config.max_position_embeddings:
                        raise ValueError("Task prompt exceeds context")
                    with captured(model, wiki[None, :max_prompt].cuda(), 64, compressed) as state:
                        quality = score(state, wiki, tasks)
                        record["quality"] = quality
                        print("  PPL", round(quality["perplexity"], 3), "ARC", quality["arc"]["correct"],
                              "BoolQ", quality["boolq"]["correct"], file=sys.stderr, flush=True)
                    del state
                except Exception as exc:
                    traceback.print_exc()
                    record["quality"] = {"failure": str(exc)[-500:]}
                save()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hub", action="append", type=Path, default=[])
    parser.add_argument("--models", nargs="+", choices=tuple(PINS), default=list(PINS))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--long-only", action="store_true")
    args = parser.parse_args()
    if args.long_only:
        args.models = [name for name in args.models if name in ("qwen2", "qwen3")]
        if not args.models:
            parser.error("The long-context plan requires qwen2 or qwen3")
    import triton
    raw = gzip.decompress(args.data.read_bytes())
    data = json.loads(raw)
    torch.manual_seed(1110)
    results = dict(version=qg.__version__, device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                   triton=triton.__version__, transformers=hf.__version__, long_only=args.long_only,
                   data_sha256=hashlib.sha256(raw).hexdigest(), sources=data["sources"], models={})

    def save():
        text = json.dumps(results, allow_nan=False)
        path = args.output.with_suffix(".part")
        path.write_bytes(text.encode())
        path.replace(args.output)
        if args.progress:
            print("QGJSON "+text, flush=True)

    for key in args.models:
        gc.collect()
        torch.cuda.empty_cache()
        name, rev = PINS[key]
        out = results["models"][key] = dict(model=name, revision=rev)
        try:
            folder = locate(args.hub, key)
            if key == "qwen3" and torch.cuda.mem_get_info()[0] < 40*2**30:
                raise RuntimeError("Qwen3-14B needs 40 GiB free for joint experiments")
            print("Loading", name, flush=True, file=sys.stderr)
            save()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                trial(key, folder, data, out, save, long_only=args.long_only)
            stream.synchronize()
        except FileNotFoundError as exc:
            out["skipped"] = str(exc)
        except Exception as exc:
            traceback.print_exc()
            out["failure"] = f"{type(exc).__name__}: {str(exc)[-500:]}"
        save()
    results["finished"] = True
    save()


if __name__ == "__main__":
    main()
