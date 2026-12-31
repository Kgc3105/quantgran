"""CPU quality-only cross-check on pinned SmolLM2. No checkpoint is written."""
import argparse
import gc
import gzip
import hashlib
import json
from pathlib import Path
import ssl
from urllib.request import urlopen

from safetensors.torch import load
import torch
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
from tokenizers import Tokenizer

import quantgran as qg
from quantgran.int4_model import _Int4Linear
from quantgran.inference import _Eager
from quantgran.kv import _KVDecoder
from quantgran.packing import _decode4
from .joint_kv import PINS, prepare, score

CHECKS = {
    "config.json": "1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "model.safetensors": "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1",
}


def read(filename, folder):
    if folder:
        data = (folder/filename).read_bytes()
    else:
        import certifi
        name, rev = PINS["smol"]
        ctx = ssl.create_default_context()
        ctx.load_verify_locations(cafile=certifi.where())
        with urlopen(f"https://huggingface.co/{name}/resolve/{rev}/{filename}", context=ctx, timeout=120) as stream:
            data = stream.read()
    if hashlib.sha256(data).hexdigest() != CHECKS[filename]:
        raise ValueError("Unexpected SmolLM2 file digest")
    return data


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--stream-smol", action="store_true")
    inputs.add_argument("--checkpoint", type=Path)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cfg = LlamaConfig.from_dict(json.loads(read("config.json", args.checkpoint)))
    cfg._attn_implementation = "sdpa"
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(
        read("tokenizer.json", args.checkpoint).decode()))
    raw = gzip.decompress(args.data.read_bytes())
    wiki, tasks = prepare(tokenizer, json.loads(raw))
    capacity = max(321, max(len(row[1]) for rows in tasks.values() for row in rows))
    print("Loading pretrained SmolLM2", capacity, flush=True)
    state = load(read("model.safetensors", args.checkpoint))
    model = LlamaForCausalLM(cfg).eval().half()
    info = model.load_state_dict(state, strict=False)
    if info.unexpected_keys or set(info.missing_keys) - {"lm_head.weight"} or not cfg.tie_word_embeddings:
        raise RuntimeError(str(info))
    model.tie_weights()
    del state
    gc.collect()
    out = dict(device="cpu", version=qg.__version__, torch=str(torch.__version__), model=PINS["smol"][0],
               revision=PINS["smol"][1], data_sha256=hashlib.sha256(raw).hexdigest(), paths={},
               mode="FP16 CPU arithmetic with INT4 projections expanded once for quality evaluation")
    for precision in ("fp16", "int4"):
        if precision == "int4":
            packed = qg.pack_int4_model(model)
            count = 0
            for name, layer in packed.named_modules():
                if isinstance(layer, _Int4Linear):
                    w = _decode4(layer.codes, layer.scales, None).half()
                    model.get_submodule(name).weight.copy_(w)
                    count += 1
            if count != 7*cfg.num_hidden_layers:
                raise RuntimeError("Unexpected packed projection count")
            out["packed_layers"] = count
            del packed
            gc.collect()
        for compressed in (False, True):
            key = precision + ("_k8v4" if compressed else "_fp16")
            decoder = _KVDecoder(model, qg.KVConfig(8, 4, 64), capacity, {}) if compressed else _Eager(model)
            decoder.device = torch.device("cpu")
            print("Checking", key, flush=True)
            result = score(decoder, wiki, tasks)
            out["paths"][key] = result
            print(key, "PPL", result["perplexity"], "ARC", result["arc"]["correct"],
                  "BoolQ", result["boolq"]["correct"], flush=True)
            args.output.write_bytes((json.dumps(out, indent=2, allow_nan=False)+"\n").encode())
            del decoder


if __name__ == "__main__":
    main()
