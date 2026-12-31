"""Profile full-attention KV storage, greedy decoding and forced-token quality offline."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import transformers
import quantgran as qg
from quantgran.inference import _Eager
from quantgran.kv import _KVDecoder
from quantgran.evaluation import _scores


def load(path, device):
    if path:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            dtype=torch.float16 if device == "cuda" else torch.float32)
        tokenizer = transformers.AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        def ids(n, offset):
            text = "".join(f"Record {i+offset} lists a train from Delhi to Kanpur. "
                           f"It carries {(i*23+offset)%937} passengers. The next departure is at "
                           f"{(i+offset)%24:02d}:{(i*7)%60:02d}.\n" for i in range(n//12 + 10))
            tokens = tokenizer.encode(text, add_special_tokens=False)
            if len(tokens) < n:
                raise ValueError("Insufficient prompt tokens")
            return torch.tensor([tokens[:n]], device=device)
    else:
        cfg = transformers.LlamaConfig(hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                                       num_attention_heads=4, num_key_value_heads=2, head_dim=32,
                                       vocab_size=512, max_position_embeddings=8192)
        model = transformers.LlamaForCausalLM(cfg)
        def ids(n, offset):
            return ((torch.arange(n, device=device)[None, :] * 37 + offset) % 512).long()
    return model.eval().to(device), ids


def trace(decoder, prompt, steps, forced=None):
    token = decoder.prefill(prompt)
    predictions, logits = [], []
    for i in range(steps):
        predictions.append(token)
        token = decoder.step(token if forced is None else forced[i])
        logits.append(decoder.logits[0].float().cpu().clone())
    return predictions, torch.stack(logits)


def timed(decoder, prompt, steps, repeats):
    prefill, decode = [], []
    def sync():
        if prompt.is_cuda:
            torch.cuda.synchronize(prompt.device)
    sync()
    if prompt.is_cuda:
        torch.cuda.reset_peak_memory_stats(prompt.device)
    for _ in range(repeats):
        start = perf_counter()
        decoder.prefill(prompt)
        sync()
        mid = perf_counter()
        for _ in range(steps):
            decoder.step()
        sync()
        decode.append(perf_counter()-mid)
        prefill.append(mid-start)
    peak = torch.cuda.max_memory_allocated(prompt.device) if prompt.is_cuda else None
    return dict(prefill_ms=1000*median(prefill), decode_tokens_s=steps/median(decode),
                peak_allocated_bytes=peak)


def benchmark(model, prompt, calibration, steps, repeats, keep):
    triton = prompt.is_cuda and not torch.version.hip
    adaptive = qg.plan_kv_cache(model, calibration, recent_tokens=keep,
                                backend="triton" if triton else "torch")
    configs = {"stock": None, "int8": qg.KVConfig(8, 8, keep),
               "k8_v4": qg.KVConfig(8, 4, keep), "int4": qg.KVConfig(4, 4, keep),
               "adaptive": adaptive.config}
    if triton:
        configs["int4_triton"] = qg.KVConfig(4, 4, keep, "triton")
    rows = {}
    capacity = prompt.shape[1] + steps
    for name, cfg in configs.items():
        stats = {}
        decoder = _Eager(model) if cfg is None else _KVDecoder(model, cfg, capacity, stats)
        if cfg is None:
            forced, reference = trace(decoder, prompt, steps)
            targets = reference.argmax(-1)
            actual = reference
        else:
            _, actual = trace(decoder, prompt, steps, forced)
        metrics = _scores(actual, targets, reference)
        if name == "int4":
            int4 = actual
        if name == "int4_triton":
            torch.testing.assert_close(actual, int4, rtol=1e-4, atol=1e-5)
        decoder.cache = None
        row = timed(decoder, prompt, steps, repeats)
        if cfg is not None:
            info = stats["kv"]
            row.update(stored_bytes=info["stored_bytes"], original_bytes=info["original_bytes"],
                       triton_launches=info["triton_launches"], excluded_layers=info["excluded_layers"])
            decoder.cache = None
        row.update(kl=metrics["kl_sum"]/steps, top1=metrics["correct"]/steps)
        rows[name] = row
        print(prompt.size(1), name, row, flush=True)
        del decoder
    with qg.kv_session(model, prompt, config=adaptive.config, new_tokens=4) as run:
        output = run.generate(prompt)
        streamed = torch.cat(list(run.stream(prompt)), 1)
        if not torch.equal(streamed, output):
            raise RuntimeError("Streaming and generation disagree")
    return dict(prompt_tokens=prompt.shape[1], stream_match=True, plan=asdict(adaptive), trials=rows)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--lengths", nargs="+", type=int)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--recent", type=int, default=64)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    lengths = args.lengths or ([512, 4096] if args.checkpoint or args.cuda else [128, 512])
    if min(lengths) <= args.recent or min(args.steps, args.repeats) < 1 or args.recent < 0:
        parser.error("Lengths must exceed the recent window and counts must be positive")
    torch.manual_seed(71)
    model, ids = load(args.checkpoint, "cuda" if args.cuda else "cpu")
    report = dict(version=qg.__version__, torch=str(torch.__version__), transformers=transformers.__version__,
                  device=torch.cuda.get_device_name() if args.cuda else "cpu", cuda=args.cuda,
                  model=model.config.model_type, pretrained=bool(args.checkpoint),
                  dtype=str(model.get_input_embeddings().weight.dtype), recent=args.recent,
                  steps=args.steps, repeats=args.repeats, rows=[])
    for n in lengths:
        if n + args.steps > model.config.max_position_embeddings:
            parser.error("Requested benchmark exceeds the model context")
        report["rows"].append(benchmark(model, ids(n, 0), ids(n, 5000), args.steps, args.repeats, args.recent))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
