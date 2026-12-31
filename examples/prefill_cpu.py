"""Isolate CPU operator time and largest single allocation on a synthetic Qwen3."""
import argparse
import json
from pathlib import Path

import torch
import transformers as hf
import quantgran as qg
from quantgran.kv import _KVDecoder


@torch.inference_mode()
def run(chunk=None):
    torch.manual_seed(1729)
    torch.set_num_threads(2)
    cfg = hf.Qwen3Config(hidden_size=256, intermediate_size=1024, num_attention_heads=4,
                         head_dim=64, num_key_value_heads=2, num_hidden_layers=2, vocab_size=512,
                         max_position_embeddings=8192, attn_implementation="sdpa")
    model = qg.pack_int4_model(hf.Qwen3ForCausalLM(cfg).eval().float())
    ids = torch.randint(0, 512, (1,4096))
    state = _KVDecoder(model, qg.KVConfig(8,4,64), 4104, {})
    state.prefill_chunk_size = chunk
    state.prefill(ids)
    data = dict(torch=str(torch.__version__), transformers=hf.__version__, prompt=4096,
                model="synthetic Qwen3", pretrained=False, chunk=chunk)
    for name,call in (("prefill",lambda: state.prefill(ids)), ("decode",lambda: state.step())):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as prof:
            call()
        rows = prof.key_averages()
        events = [e for e in prof.events() if e.name.startswith("aten::")]
        largest = max(events,key=lambda e:e.self_cpu_memory_usage)
        data[name] = dict(top=[dict(op=e.key, self_us=e.self_cpu_time_total, calls=e.count)
                               for e in sorted(rows,key=lambda e:-e.self_cpu_time_total)[:8]],
                          largest_op=largest.name, largest_self_bytes=largest.self_cpu_memory_usage)
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--chunk",type=int)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    result=run(args.chunk)
    args.output.write_bytes((json.dumps(result,indent=2)+"\n").encode())
    print(result)
