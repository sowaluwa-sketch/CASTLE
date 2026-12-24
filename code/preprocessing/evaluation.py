from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path
from typing import Mapping

import numpy as np


def required_online_paths(
    evaluation_config: Mapping[str, object],
    *,
    require_checkpoint: bool = True,
    model: str = "castle",
    seed: int | None = None,
) -> tuple[Path, Path | None]:
    online_csv = evaluation_config.get("online_csv")
    checkpoint = evaluation_config.get(f"online_checkpoint_{model}") or (
        evaluation_config.get("online_checkpoint") if model == "castle" else None
    )
    if not online_csv:
        raise FileNotFoundError("missing_online_verified: set [evaluation].online_csv")
    if require_checkpoint and not checkpoint:
        raise FileNotFoundError(
            f"missing_online_checkpoint: set [evaluation].online_checkpoint_{model}"
        )
    csv_path = Path(str(online_csv).format(seed=seed))
    checkpoint_value = str(checkpoint).format(seed=seed) if checkpoint else None
    checkpoint_path = Path(checkpoint_value) if checkpoint_value else None
    if not csv_path.exists():
        raise FileNotFoundError(f"missing_online_verified: {csv_path}")
    if checkpoint_path is not None and not checkpoint_path.exists():
        raise FileNotFoundError(f"missing_online_checkpoint: {checkpoint_path}")
    return csv_path, checkpoint_path


def validate_online_dataset(
    online: Mapping[str, object],
    source_splits,
    *,
    expected_sessions: int = 1279,
    expected_bot_sessions: int = 400,
    expected_benign_sessions: int = 879,
    expected_span_days: int = 14,
    expected_encoding: Mapping[str, object] | None = None,
) -> dict[str, int]:
    source_splits = tuple(source_splits)
    required = {"terminal_ids", "labels", "collection_days"}
    missing = sorted(required - set(online))
    if missing:
        raise ValueError(f"Online dataset requires {', '.join(missing)}")

    terminal_ids = [str(value) for value in online["terminal_ids"]]
    labels = list(online["labels"])
    collection_days = list(online["collection_days"])
    if not (len(terminal_ids) == len(labels) == len(collection_days)):
        raise ValueError("Online dataset terminal_ids, labels, and collection_days must align")
    online_ids = set(terminal_ids)
    if len(online_ids) != expected_sessions:
        raise ValueError(
            f"Online dataset requires exactly {expected_sessions} verified sessions; "
            f"found {len(online_ids)}"
        )

    labels_by_session: dict[str, int] = {}
    parsed_days: list[date] = []
    for terminal_id, label, raw_day in zip(terminal_ids, labels, collection_days):
        try:
            numeric_label = float(label)
        except (TypeError, ValueError) as error:
            raise ValueError("Online dataset labels must be bot (1) or benign (0)") from error
        if numeric_label not in (0.0, 1.0):
            raise ValueError("Online dataset labels must be bot (1) or benign (0)")
        normalized_label = int(numeric_label)
        parsed_day = _parse_collection_day(raw_day)
        parsed_days.append(parsed_day)
        prior_label = labels_by_session.get(terminal_id)
        if prior_label is not None and prior_label != normalized_label:
            raise ValueError(f"Online dataset has inconsistent labels for session {terminal_id}")
        labels_by_session[terminal_id] = normalized_label

    bot_sessions = sum(label == 1 for label in labels_by_session.values())
    benign_sessions = sum(label == 0 for label in labels_by_session.values())
    if bot_sessions != expected_bot_sessions:
        raise ValueError(f"Online dataset requires exactly {expected_bot_sessions} bot sessions; found {bot_sessions}")
    if benign_sessions != expected_benign_sessions:
        raise ValueError(
            f"Online dataset requires exactly {expected_benign_sessions} benign sessions; found {benign_sessions}"
        )
    earliest_online = min(parsed_days)
    latest_online = max(parsed_days)
    span_days = (latest_online - earliest_online).days + 1
    if span_days != expected_span_days:
        raise ValueError(f"Online dataset requires an exact {expected_span_days}-day span; found {span_days}")
    distinct_days = len(set(parsed_days))
    if distinct_days != expected_span_days:
        raise ValueError(
            f"Online dataset requires {expected_span_days} distinct collection days; "
            f"found {distinct_days}"
        )

    source_ids = {
        str(value)
        for split in source_splits
        for value in split.get("terminal_ids", [])
    }
    overlap = online_ids & source_ids
    if overlap:
        raise ValueError(
            f"Online dataset overlaps {len(overlap)} offline source sessions"
        )
    source_days = [
        _parse_collection_day(raw_day)
        for split in source_splits
        for raw_day in split.get("collection_days", [])
    ]
    if not source_days:
        raise ValueError("Offline source splits require collection_days for chronological validation")
    if earliest_online <= max(source_days):
        raise ValueError("Online dataset is not chronologically disjoint from offline source sessions")
    if expected_encoding is not None:
        for key, expected in expected_encoding.items():
            if key not in online:
                raise ValueError(f"Online dataset is missing source encoding audit field: {key}")
            actual = _scalar_value(online[key])
            if str(actual) != str(expected):
                raise ValueError(
                    f"Online dataset {key} mismatch: expected {expected!r}, found {actual!r}"
                )
        encoded_required = {
            "numeric", "domain_ids", "domain_types", "time_deltas", "byte_features",
            "event_offsets",
            "causal_domain_ids", "causal_domain_types", "causal_time_deltas",
            "causal_byte_features", "causal_raw_byte_features", "causal_valid_mask",
            "scm_features", "content_fingerprint",
        }
        encoded_missing = sorted(encoded_required - set(online))
        if encoded_missing:
            raise ValueError(
                "Online dataset is missing source-frozen encoded arrays: "
                + ", ".join(encoded_missing)
            )
        recorded_content = str(_scalar_value(online["content_fingerprint"]))
        actual_content = online_content_fingerprint(online)
        if recorded_content != actual_content:
            raise ValueError(
                "Online dataset content_fingerprint mismatch; encoded arrays were changed "
                "after source-frozen preparation"
            )
    return {
        "sessions": len(online_ids),
        "bot_sessions": bot_sessions,
        "benign_sessions": benign_sessions,
        "span_days": span_days,
        "collection_days": distinct_days,
        "source_overlap": len(overlap),
    }


def _parse_collection_day(value: object) -> date:
    try:
        return date.fromisoformat(str(value))
    except ValueError as error:
        raise ValueError(f"Invalid collection_days value: {value!r}") from error


def _scalar_value(value: object) -> object:
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError("Online source encoding audit fields must be scalar")
    return array.reshape(-1)[0].item()


def online_content_fingerprint(online: Mapping[str, object]) -> str:
    digest = hashlib.sha256()
    for key in sorted(name for name in online if name != "content_fingerprint"):
        array = np.asarray(online[key])
        digest.update(key.encode("utf-8"))
        digest.update(str(array.dtype).encode("ascii", errors="replace"))
        digest.update(str(tuple(array.shape)).encode("ascii"))
        if array.dtype.kind in {"O", "U", "S"}:
            values = [str(value) for value in array.reshape(-1).tolist()]
            for value in values:
                encoded = value.encode("utf-8")
                digest.update(len(encoded).to_bytes(8, "little"))
                digest.update(encoded)
        else:
            digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def required_subgroup_manifest(evaluation_config: Mapping[str, object]) -> Path:
    value = evaluation_config.get("subgroup_manifest")
    if not value:
        raise FileNotFoundError("missing_h2_subgroup_manifest: set [evaluation].subgroup_manifest")
    path = Path(str(value))
    if not path.exists():
        raise FileNotFoundError(f"missing_h2_subgroup_manifest: {path}")
    return path
