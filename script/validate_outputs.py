from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


REQUIRED_FILES = (
    "best_model.pt",
    "history.json",
    "metrics.json",
    "summary.json",
    "efficiency.json",
    "test_predictions.csv",
    "efficiency.csv",
)


def validate_output_dir(path: str | Path) -> dict[str, object]:
    output = Path(path)
    missing = [name for name in REQUIRED_FILES if not (output / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing training outputs: {missing}")
    for name in ("history.json", "metrics.json", "summary.json", "efficiency.json"):
        json.loads((output / name).read_text(encoding="utf-8"))
    with (output / "test_predictions.csv").open(newline="", encoding="utf-8") as handle:
        fields = set(csv.DictReader(handle).fieldnames or ())
    required_prediction_fields = {"session_id", "label", "probability", "prediction"}
    if not required_prediction_fields.issubset(fields):
        raise ValueError("test_predictions.csv has an incompatible schema")
    return {"valid": True, "output_dir": str(output), "files": len(REQUIRED_FILES)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate CASTLE training output files")
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(validate_output_dir(args.output_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
