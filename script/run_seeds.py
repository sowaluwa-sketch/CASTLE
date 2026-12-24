from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run configured seeds sequentially")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("runs/seeds"))
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from preprocessing.config import load_experiment_config

    config = load_experiment_config(args.config)
    runs = []
    for seed in config.train.seeds:
        output = args.output_root / f"seed_{seed}"
        seeded = replace(
            config,
            data=replace(config.data, seed=seed),
            train=replace(config.train, seed=seed, output_dir=str(output)),
        )
        runs.append({"seed": seed, "output_dir": str(output)})
        if not args.dry_run:
            from model.train import run_training

            run_training(seeded)
    print(json.dumps({"runs": runs, "dry_run": args.dry_run}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
