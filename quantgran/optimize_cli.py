"""Plan generation memory, select mixed precision and run an optimized decoder."""
import argparse
import json
from pathlib import Path
import sys

import torch

from .optimizer import optimize
from .runtime import _folder, plan_runtime


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="Local source, cached Hugging Face ID, or QuantGran export")
    parser.add_argument("--revision")
    parser.add_argument("--memory-budget", required=True, help="Total generation target, e.g. 24GiB")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--prompt-tokens", type=int, default=512)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--headroom", help="Override default allocator allowance, e.g. 2GiB")
    parser.add_argument("--plan", action="store_true", help="Only read headers and report the estimated fit")
    parser.add_argument("--batch-size", type=int, default=1, help="Maximum prompts per forward pass")
    parser.add_argument("--prompt", action="append", help="Repeat for ordered batch generation")
    parser.add_argument("--eos-token-id", action="append", type=int, help="Stop each row on this ID. Repeatable.")
    parser.add_argument("--destination", type=Path, help="Keep a new mixed export")
    parser.add_argument("--objective", choices=("throughput","memory"), default="throughput")
    parser.add_argument("--max-relative-mse", type=float)
    parser.add_argument("--max-accuracy-loss", type=float)
    parser.add_argument("--validation-text", type=Path, help="UTF-8 evaluation corpus separate from the prompt")
    parser.add_argument("--reference", type=Path, help="Source checkpoint for validating an existing export")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--json", type=Path, help="Write metrics to a new file, excluding prompt and generated text")
    args = parser.parse_args(argv)
    if args.json and (args.json.exists() or not args.json.parent.is_dir() or args.json == args.destination):
        parser.error("Choose a fresh JSON file in an existing directory")
    if args.threads <= 0 or args.batch_size <= 0:
        parser.error("Expected positive threads and batch size")
    if args.eos_token_id and any(token < 0 for token in args.eos_token_id):
        parser.error("Expected nonnegative EOS token IDs")
    if not args.plan and not args.prompt:
        parser.error("Supply --prompt or --plan")
    if not args.plan and args.max_accuracy_loss is not None and not args.validation_text:
        parser.error("--max-accuracy-loss requires --validation-text")
    if args.validation_text and args.prompt_tokens < 2:
        parser.error("Validation requires prompt capacity of at least two tokens")
    opts = dict(memory_budget=args.memory_budget, prompt_tokens=args.prompt_tokens, new_tokens=args.new_tokens,
                headroom=args.headroom, device=args.device, batch_size=args.batch_size)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(args.threads)
        folder = _folder(args.checkpoint, args.revision)
        if args.plan:
            report = plan_runtime(folder, **opts)
        else:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
            def ids(text):
                return tok(text, return_tensors="pt", add_special_tokens=False, verbose=False).input_ids
            prompts = [ids(text) for text in args.prompt]
            if any(not 1 <= p.size(1) <= args.prompt_tokens for p in prompts):
                parser.error("Prompt is empty or longer than --prompt-tokens")
            samples = None
            if args.validation_text:
                data = ids(args.validation_text.read_text(encoding="utf8"))
                size = args.prompt_tokens
                samples = [data[:, i:i+size+1] for i in range(0, data.size(1)-1, size)]

            def progress(stage, done, total):
                if done in (1, total) or done % 500 == 0:
                    print(stage, done, "/", total, file=sys.stderr, flush=True)

            with optimize(folder, **opts, objective=args.objective, max_relative_mse=args.max_relative_mse,
                          destination=args.destination, validation=samples, max_accuracy_loss=args.max_accuracy_loss,
                          reference=args.reference, repeats=args.repeats, progress=progress) as handle:
                if len(prompts) == 1 and args.eos_token_id is None:
                    outputs = [handle.generate(prompts[0])]
                else:
                    outputs = handle.generate_batch(prompts, eos_token_id=args.eos_token_id)
                texts = [tok.decode(row[0], skip_special_tokens=True) for row in outputs]
                print(texts[0] if len(texts) == 1 else json.dumps(texts, ensure_ascii=False))
                report = handle.report
        result = json.dumps(report, indent=2, allow_nan=False)
        if args.json:
            with args.json.open("x", encoding="utf8") as dest:
                dest.write(result+"\n")
        print(result, file=sys.stdout if args.plan else sys.stderr)
    except (OSError, ValueError, MemoryError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))
    finally:
        torch.set_num_threads(previous)


if __name__ == "__main__":
    main()
