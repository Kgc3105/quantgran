"""Plan, pack or restore a local mixed-precision checkpoint."""
import argparse
import json
from pathlib import Path

import torch

from .mixed import export_mixed, plan_mixed, restore_mixed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("plan", "export", "restore"):
        command = sub.add_parser(action)
        command.add_argument("checkpoint", type=Path)
        command.add_argument("--threads", type=int, default=4, help="CPU threads for packing or decoding")
        if action != "plan":
            command.add_argument("destination", type=Path)
        if action != "restore":
            command.add_argument("--memory-budget", help="Tensor payload budget, e.g. 6GiB")
            command.add_argument("--routing-profile", type=Path, help="JSON from profile_routing on this MoE model")
            command.add_argument("--max-relative-mse", type=float, help="Maximum per-projection relative weight MSE")
            command.add_argument("--json", type=Path, help="Write the measured plan to a new file")
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("Expected a positive thread count")
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(args.threads)
        if args.action == "restore":
            count = restore_mixed(args.checkpoint, args.destination)
            print(f"Restored {count:,} dense tensor bytes in {args.destination}")
            return
        if args.json and (args.json.exists() or not args.json.parent.is_dir()):
            parser.error("Use a fresh JSON path in an existing directory")
        if args.json and args.action == "export" and args.json.resolve() == args.destination.resolve():
            parser.error("Choose distinct report and checkpoint paths")
        opts = dict(memory_budget=args.memory_budget, max_relative_mse=args.max_relative_mse)
        if args.routing_profile:
            profile = json.loads(args.routing_profile.read_bytes())
            if not isinstance(profile, dict):
                parser.error("Expected a routing profile object")
            opts["routing_profile"] = profile
        if args.action == "plan":
            report = plan_mixed(args.checkpoint, **opts)
        else:
            report = export_mixed(args.checkpoint, args.destination, **opts)
            print(f"Packed checkpoint written to {args.destination}")
        print(f"Tensor bytes {report['checkpoint_bytes']:,} -> {report['payload_bytes']:,}")
        print("Projections", report["counts"])
        if args.json:
            with args.json.open("x", encoding="utf8") as f:
                json.dump(report, f, indent=2, allow_nan=False)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    finally:
        torch.set_num_threads(previous)


if __name__ == "__main__":
    main()
