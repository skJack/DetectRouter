"""Command line interface for the clean DetectRouter release."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import EvalConfig, TrainConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DetectRouter")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train-router", help="Train the two-stage prototype router.")
    train.add_argument("--config", type=Path, required=True)

    evaluate = subparsers.add_parser("evaluate-router", help="Evaluate routed zero-shot detection.")
    evaluate.add_argument("--config", type=Path, required=True)

    validate = subparsers.add_parser("validate-config", help="Parse a config without loading models.")
    validate.add_argument("--config", type=Path, required=True)
    validate.add_argument("--kind", choices=["train", "eval"], required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "validate-config":
        cfg = TrainConfig.from_yaml(args.config) if args.kind == "train" else EvalConfig.from_yaml(args.config)
        print(f"ok: {args.kind} config parsed for experiment '{cfg.experiment.name}'")
        return
    if args.command == "train-router":
        from .training import RouterTrainer

        results = RouterTrainer(TrainConfig.from_yaml(args.config)).train()
        print(results)
        return
    if args.command == "evaluate-router":
        from .evaluate import run_evaluation

        output = run_evaluation(EvalConfig.from_yaml(args.config))
        print(f"wrote {output}")
        return
    parser.error(f"unknown command: {args.command}")


if __name__ == "__main__":
    main()
