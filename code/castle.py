from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="castle",
        description="CASTLE traffic preprocessing, training, and inference",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate-config", help="validate configuration constants")
    _config_argument(validate)
    prepare = subparsers.add_parser("prepare", help="prepare session-split traffic windows")
    _config_argument(prepare)
    prepare.add_argument("--force", action="store_true")
    train = subparsers.add_parser("train", help="train source-supervised CASTLE")
    _config_argument(train)
    score = subparsers.add_parser("score", help="run source or zero-shot session scoring")
    _config_argument(score)
    score.add_argument("--checkpoint")
    score.add_argument("--split", default="test", choices=("train", "val", "test"))
    score.add_argument("--data", help="optional target NPZ")
    score.add_argument("--output")
    probe = subparsers.add_parser("probe", help="fit a frozen-encoder target-session probe")
    _config_argument(probe)
    probe.add_argument("--checkpoint")
    probe.add_argument("--calibration", required=True)
    probe.add_argument("--test", required=True)
    probe.add_argument("--output-dir")
    probe.add_argument("--shots-per-class", type=int, default=8)
    probe.add_argument("--epochs", type=int, default=80)
    probe.add_argument("--lr", type=float, default=1e-3)
    profile = subparsers.add_parser("profile", help="profile encoder and prediction heads at batch one")
    _config_argument(profile)
    profile.add_argument("--checkpoint")
    profile.add_argument("--split", default="test", choices=("train", "val", "test"))
    profile.add_argument("--data", help="optional target NPZ")
    profile.add_argument("--output")
    return parser


def _config_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", required=True, type=Path)


def validate_config(config) -> dict[str, object]:
    from model.gct import GCT_LAGS
    from model.scm import SCM_DEPTH, SCM_HISTORY, SCM_TREES
    from model.te import TE_HISTORY, TE_NEIGHBORS, TE_SURROGATES

    checks = {
        "window_seconds": config.data.window_seconds == 30,
        "stride_seconds": config.data.stride_seconds == 10,
        "causal_context_seconds": config.data.causal_context_seconds == 60,
        "split_ratio": (
            config.data.train_ratio,
            config.data.val_ratio,
            config.data.test_ratio,
        ) == (0.7, 0.1, 0.2),
        "gct_lags": GCT_LAGS == (1, 2, 5, 10),
        "scm": (
            config.data.scm_folds,
            config.data.scm_trees,
            config.data.scm_depth,
            SCM_HISTORY,
            SCM_TREES,
            SCM_DEPTH,
        ) == (5, 100, 3, 3, 100, 3),
        "te": (TE_HISTORY, TE_NEIGHBORS, TE_SURROGATES) == (3, 5, 20),
        "training": (
            config.model.lambda_causal,
            config.train.batch_size,
            config.train.epochs,
            config.train.early_stopping_patience,
        ) == (0.5, 128, 80, 10),
        "seeds": tuple(config.train.seeds) == (13, 29, 47, 71, 101),
    }
    return {"valid": all(checks.values()), "checks": checks}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from preprocessing.config import load_experiment_config

    config = load_experiment_config(args.config)
    report = validate_config(config)
    if not report["valid"]:
        raise SystemExit(json.dumps(report, indent=2))
    if args.command == "validate-config":
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "prepare":
        from model.train import ensure_processed

        processed, artifacts = ensure_processed(config, force=args.force)
        print(json.dumps({"processed": str(processed), "artifacts": artifacts}, indent=2))
        return 0
    if args.command == "train":
        from model.train import run_training

        run_training(config)
        return 0
    if args.command == "score":
        from model.inference import run_score

        run_score(
            config,
            checkpoint=args.checkpoint,
            split=args.split,
            data_path=args.data,
            output=args.output,
        )
        return 0
    if args.command == "probe":
        from model.inference import run_probe

        run_probe(
            config,
            checkpoint=args.checkpoint,
            calibration_path=args.calibration,
            test_path=args.test,
            output_dir=args.output_dir,
            shots_per_class=args.shots_per_class,
            epochs=args.epochs,
            lr=args.lr,
        )
        return 0
    if args.command == "profile":
        from model.inference import run_profile

        run_profile(
            config,
            checkpoint=args.checkpoint,
            split=args.split,
            data_path=args.data,
            output=args.output,
        )
        return 0
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
