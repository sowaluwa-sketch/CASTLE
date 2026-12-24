from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Mapping, Sequence

from .datasets import SessionSource, validate_disjoint_splits


class FixedSplitError(ValueError):
    pass


def load_fixed_session_splits(
    path: str | Path,
    sessions: Sequence[SessionSource],
    grouping: Mapping[str, Mapping[str, str]],
) -> tuple[dict[str, list[str]], dict[str, object]]:
    manifest_path = Path(path)
    try:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise FixedSplitError(f"Fixed split manifest is empty: {manifest_path}")
            required = {"session_id", "split"}
            missing_columns = sorted(required - set(reader.fieldnames))
            if missing_columns:
                raise FixedSplitError(
                    "Fixed split manifest missing columns: " + ", ".join(missing_columns)
                )
            rows = [
                {"session_id": str(row.get("session_id", "")).strip(), "split": str(row.get("split", "")).strip()}
                for row in reader
            ]
    except OSError as exc:
        raise FixedSplitError(f"Cannot read fixed split manifest {manifest_path}: {exc}") from exc

    if not rows:
        raise FixedSplitError(f"Fixed split manifest has no assignments: {manifest_path}")
    allowed_splits = {"train", "val", "test"}
    assignments: dict[str, str] = {}
    for row in rows:
        session_id, split = row["session_id"], row["split"]
        if not session_id or split not in allowed_splits:
            raise FixedSplitError("Each fixed split row needs session_id and split=train|val|test")
        if session_id in assignments:
            raise FixedSplitError(f"Fixed split manifest duplicates session_id: {session_id}")
        assignments[session_id] = split

    expected = {str(session.session_id) for session in sessions}
    unknown = sorted(set(assignments) - expected)
    missing = sorted(expected - set(assignments))
    if unknown:
        raise FixedSplitError(f"Fixed split manifest has unknown sessions: {unknown[:3]}")
    if missing:
        raise FixedSplitError(f"Fixed split manifest is missing {len(missing)} sessions")

    groups: dict[str, str] = {}
    for session in sessions:
        session_id = str(session.session_id)
        try:
            group_id = str(grouping[session_id]["group_id"])
        except KeyError as exc:
            raise FixedSplitError(f"Grouping metadata missing session {session_id}") from exc
        split = assignments[session_id]
        previous = groups.get(group_id)
        if previous is not None and previous != split:
            raise FixedSplitError(f"Group {group_id!r} is assigned to multiple splits")
        groups[group_id] = split

    splits = {
        split: sorted(session_id for session_id, value in assignments.items() if value == split)
        for split in ("train", "val", "test")
    }
    if any(not values for values in splits.values()):
        raise FixedSplitError("Fixed split manifest must keep train, val, and test non-empty")
    validate_disjoint_splits(splits)
    return splits, {
        "mode": "fixed_manifest",
        "manifest": str(manifest_path.resolve()),
        "fingerprint": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "counts": {name: len(values) for name, values in splits.items()},
        "groups": len(groups),
    }
