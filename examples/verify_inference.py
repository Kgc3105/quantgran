"""Run offline text inference checks on one device. Pass a local checkpoint for a real workload."""
import argparse
import json
from pathlib import Path
import tempfile

import torch
import transformers as hf
import quantgran as qg


def tiny(folder):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    torch.manual_seed(42)
    cfg = hf.LlamaConfig(vocab_size=256, hidden_size=128, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=64,
        intermediate_size=256, max_position_embeddings=1024)
    hf.LlamaForCausalLM(cfg).eval().save_pretrained(folder)
    base = Tokenizer(WordLevel({"<unk>": 0, **{str(i): i for i in range(1,256)}}, unk_token="<unk>"))
    base.pre_tokenizer = Whitespace()
    hf.PreTrainedTokenizerFast(tokenizer_object=base, unk_token="<unk>").save_pretrained(folder)


def check(folder, device, profiles):
    rows = []
    prompt = " ".join(str(i) for i in range(1, 97))
    for opts in (dict(weights="original", kv_cache="original"),
                 dict(weights="int4", kv_cache="k8v4", prefill=64),
                 dict(objective="memory"),
                 dict(objective="throughput", tune_prompt=torch.arange(96)[None])):
        if str(device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        with qg.load(folder, device=device, local_files_only=True, profile_dir=profiles,
                     max_context=512, recent_tokens=16, **opts) as engine:
            ids = engine.tokenizer(prompt, return_tensors="pt").input_ids
            tokens = engine.generate(ids, max_new_tokens=8, stop_on_eos=False)
            report = engine.summary()
            text = engine.generate(prompt, max_new_tokens=8, stop_on_eos=False)
            streamed = torch.cat(list(engine.stream(ids, max_new_tokens=8, stop_on_eos=False)), 1)
            if (tokens.shape != (1, 8) or not torch.equal(tokens, streamed)
                    or text != engine.tokenizer.decode(tokens[0].tolist(), skip_special_tokens=True)):
                raise RuntimeError("Generation, streaming and text disagree")
            if not engine.summary()["profile_reused"]:
                raise RuntimeError("Backend decision was not reused")
            rows.append(report)
            print(device, report["model_type"], report["plan"]["weights"],
                  report["plan"]["kv_cache"], report["backend"], flush=True)
    with qg.load(folder, device=device, local_files_only=True, profile_dir=profiles,
                 max_context=512, recent_tokens=16, objective="throughput",
                 tune_prompt=torch.arange(96)[None]) as reopened:
        if not reopened.summary()["plan_reused"] or reopened.summary()["plan"] != rows[-1]["plan"]:
            raise RuntimeError("Joint selection did not survive a new load")
        repeated = reopened.generate(ids, max_new_tokens=8, stop_on_eos=False)
        if not torch.equal(repeated, tokens):
            raise RuntimeError("Reloaded plan changed token output")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("inference.json"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        folder = args.checkpoint or root / "tiny"
        if not args.checkpoint:
            tiny(folder)
        report = dict(version=qg.__version__, torch=str(torch.__version__), transformers=hf.__version__,
                      synthetic=not bool(args.checkpoint), rows=check(folder, args.device, root/"profiles"))
        args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
