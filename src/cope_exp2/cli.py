from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .experiment import run_experiment, verify_run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cope-exp2")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="run the complete synthetic reference experiment")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    verify = subparsers.add_parser("verify", help="verify artifacts and checksums")
    verify.add_argument("output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        try:
            result = run_experiment(args.config, args.output)
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            raise
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    result = verify_run(args.output)
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["valid"]:
        raise SystemExit(1)

