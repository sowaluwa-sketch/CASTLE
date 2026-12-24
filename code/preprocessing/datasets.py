from __future__ import annotations

import json
import hashlib
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from model.scm import service_group_id


@dataclass(frozen=True)
class SourceSpec:
    path: str
    label: int
    recursive: bool = False
    glob: str = "*.csv"
    session_strategy: str = "file"
    id_column: str | None = None
    source_name: str | None = None
    subgroup: str | None = None
    inactivity_gap_seconds: float | None = None
    maximum_duration_seconds: float | None = None
    independent_episodes: bool = False


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    sources: tuple[SourceSpec, ...]
    target_bot_windows: int | None = None
    target_human_windows: int | None = None


@dataclass(frozen=True)
class SessionSource:
    session_id: str
    label: int
    path: Path
    raw_id: str | None = None
    source_name: str | None = None
    subgroup: str | None = None
    parent_session_id: str | None = None
    episode_index: int | None = None
    episode_start_time: float | None = None
    episode_end_time: float | None = None


@dataclass(frozen=True)
class TimeWindow:
    session_id: str
    label: int
    start_time: float
    frame: pd.DataFrame
    causal_frame: pd.DataFrame
    causal_valid: bool


class InsufficientGroupsError(ValueError):
    pass


_CONTENT_HASH_CACHE: dict[tuple[str, int, int, int, int], str] = {}
_MAX_SUPPORTED_TIME_SECONDS = float(np.iinfo(np.int64).max) / 1_000_000_000.0
_MAX_BIN_INDEX = int(np.iinfo(np.int64).max)


def _round_ratio_to_even(numerator: int, denominator: int) -> int:
    quotient, remainder = divmod(numerator, denominator)
    doubled = remainder * 2
    if doubled > denominator or (doubled == denominator and quotient % 2):
        return quotient + 1
    return quotient


DEFAULT_DATASETS: dict[str, DatasetSpec] = {
    "d1": DatasetSpec(
        "d1",
        (
            SourceSpec("B1", 1, session_strategy="file_column_episode", id_column="id", inactivity_gap_seconds=60, maximum_duration_seconds=300),
            SourceSpec("H1", 0, session_strategy="file_column_episode", id_column="id", inactivity_gap_seconds=60, maximum_duration_seconds=300),
        ),
        target_bot_windows=12_800,
        target_human_windows=13_100,
    ),
    "d2": DatasetSpec(
        "d2",
        (
            SourceSpec(
                "B2",
                1,
                session_strategy="file_column_episode",
                id_column="id",
                inactivity_gap_seconds=60,
                maximum_duration_seconds=300,
            ),
            SourceSpec(
                "H2", 0, recursive=True, session_strategy="file_column_episode", id_column="id",
                inactivity_gap_seconds=60, maximum_duration_seconds=300,
            ),
        ),
        target_bot_windows=12_600,
        target_human_windows=12_400,
    ),
    "d3": DatasetSpec(
        "d3",
        (
            SourceSpec(
                "B3",
                1,
                session_strategy="file_column_episode",
                id_column="id",
                inactivity_gap_seconds=60,
                maximum_duration_seconds=300,
            ),
            SourceSpec("H1", 0, session_strategy="file_column_episode", id_column="id", inactivity_gap_seconds=60, maximum_duration_seconds=300),
        ),
        target_bot_windows=8_700,
        target_human_windows=13_100,
    ),
    "dext": DatasetSpec(
        "dext",
        (
            SourceSpec("B1", 1, session_strategy="file_column_episode", id_column="id", inactivity_gap_seconds=60, maximum_duration_seconds=300),
            SourceSpec("B2", 1, session_strategy="file_column_episode", id_column="id", inactivity_gap_seconds=60, maximum_duration_seconds=300),
            SourceSpec(
                "Hext",
                0,
                recursive=True,
                session_strategy="file_column_episode",
                id_column="id",
                inactivity_gap_seconds=60,
                maximum_duration_seconds=300,
            ),
        ),
        target_bot_windows=25_400,
        target_human_windows=28_700,
    ),
    "dext_source": DatasetSpec(
        "dext_source",
        (
            SourceSpec("B1", 1, session_strategy="file_column_episode", id_column="id", inactivity_gap_seconds=60, maximum_duration_seconds=300),
            SourceSpec("B2", 1, session_strategy="file_column_episode", id_column="id", inactivity_gap_seconds=60, maximum_duration_seconds=300),
            SourceSpec("H1", 0, session_strategy="file_column_episode", id_column="id", inactivity_gap_seconds=60, maximum_duration_seconds=300),
            SourceSpec(
                "H2", 0, recursive=True, session_strategy="file_column_episode", id_column="id",
                inactivity_gap_seconds=60, maximum_duration_seconds=300,
            ),
        ),
    ),
    "hext": DatasetSpec(
        "hext",
        (
            SourceSpec(
                "Hext",
                0,
                recursive=True,
                session_strategy="file_column_episode",
                id_column="id",
                inactivity_gap_seconds=60,
                maximum_duration_seconds=300,
            ),
        ),
    ),
}


def discover_sessions(
    spec: DatasetSpec,
    data_root: str | Path,
    *,
    domain_col: str | None = None,
    domain_classifier: Callable[[str], int] | None = None,
) -> list[SessionSource]:
    if (domain_col is None) != (domain_classifier is None):
        raise ValueError("domain_col and domain_classifier must be provided together")
    root = Path(data_root)
    sessions: list[SessionSource] = []
    for source in spec.sources:
        source_root = root / source.path
        if not source_root.is_dir():
            raise FileNotFoundError(f"Dataset source not found: {source_root}")
        iterator = source_root.rglob(source.glob) if source.recursive else source_root.glob(source.glob)
        paths = sorted(path for path in iterator if path.is_file())
        if not paths:
            raise FileNotFoundError(f"No CSV files matched {source.glob!r} under {source_root}")
        for path in paths:
            relative = path.relative_to(root).as_posix()
            prefix = "bot" if int(source.label) == 1 else "human"
            if source.session_strategy == "file":
                sessions.append(_session_source(prefix, relative, path, source))
            elif source.session_strategy == "file_column":
                if not source.id_column:
                    raise ValueError(f"Source {source.path!r} requires id_column for file_column sessions")
                for raw_id in _read_unique_ids(path, source.id_column):
                    sessions.append(_session_source(prefix, relative, path, source, raw_id=raw_id))
            elif source.session_strategy == "file_column_episode":
                if not source.id_column:
                    raise ValueError(
                        f"Source {source.path!r} requires id_column for file_column_episode sessions"
                    )
                gap = source.inactivity_gap_seconds
                if gap is None or gap <= 0:
                    raise ValueError(
                        f"Source {source.path!r} requires a positive inactivity_gap_seconds"
                    )
                for raw_id, episode_index, start_time, end_time in _read_inactivity_episodes(
                    path,
                    source.id_column,
                    gap,
                    source.maximum_duration_seconds,
                    domain_col=domain_col,
                    domain_classifier=domain_classifier,
                ):
                    sessions.append(
                        _session_source(
                            prefix,
                            relative,
                            path,
                            source,
                            raw_id=raw_id,
                            episode_index=episode_index,
                            episode_start_time=start_time,
                            episode_end_time=end_time,
                        )
                    )
            else:
                raise ValueError(f"Unknown session strategy: {source.session_strategy}")
    _ensure_unique_session_ids(sessions)
    return sessions


def stratified_group_split(
    session_ids: Sequence[str],
    labels: Sequence[int],
    *,
    group_ids: Sequence[str] | None = None,
    balance_attributes: Mapping[str, Sequence[object]] | None = None,
    seed: int,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
) -> dict[str, list[str]]:
    if len(session_ids) != len(labels):
        raise ValueError("session_ids and labels must have the same length")
    if group_ids is not None and len(session_ids) != len(group_ids):
        raise ValueError("session_ids and group_ids must have the same length")
    resolved_attributes = dict(balance_attributes or {})
    for name, values in resolved_attributes.items():
        if len(values) != len(session_ids):
            raise ValueError(f"Balance attribute {name!r} must align with session_ids")
    if not math.isclose(train_ratio + val_ratio + test_ratio, 1.0, abs_tol=1e-9):
        raise ValueError("train_ratio, val_ratio and test_ratio must sum to 1")

    resolved_group_ids = session_ids if group_ids is None else group_ids
    grouped: dict[int, dict[str, set[str]]] = {}
    group_labels: dict[str, int] = {}
    session_groups: dict[str, str] = {}
    group_features: dict[str, dict[tuple[str, str], int]] = {}
    for index, (session_id, label, group_id) in enumerate(
        zip(session_ids, labels, resolved_group_ids)
    ):
        normalized_session_id = str(session_id)
        normalized_label = int(label)
        normalized_group_id = str(group_id)
        previous_label = group_labels.get(normalized_group_id)
        if previous_label is not None and previous_label != normalized_label:
            raise ValueError(f"Group {normalized_group_id!r} has conflicting labels")
        previous_group = session_groups.get(normalized_session_id)
        if previous_group is not None and previous_group != normalized_group_id:
            raise ValueError(f"Session {normalized_session_id!r} belongs to multiple groups")
        group_labels[normalized_group_id] = normalized_label
        session_groups[normalized_session_id] = normalized_group_id
        grouped.setdefault(normalized_label, {}).setdefault(normalized_group_id, set()).add(normalized_session_id)
        features = group_features.setdefault(normalized_group_id, {})
        features[("class", str(normalized_label))] = (
            features.get(("class", str(normalized_label)), 0) + 1
        )
        for name, values in resolved_attributes.items():
            key = (str(name), str(values[index]))
            features[key] = features.get(key, 0) + 1

    splits = {"train": [], "val": [], "test": []}
    for label in sorted(grouped):
        class_groups = sorted(grouped[label])
        if len(class_groups) < 3:
            raise InsufficientGroupsError(
                f"Label {label} has {len(class_groups)} groups; at least 3 are required for disjoint train/val/test splits"
            )
        random.Random(seed + label * 1009).shuffle(class_groups)
        class_groups.sort(key=lambda group_id: len(grouped[label][group_id]), reverse=True)
        split_groups = (
            _balanced_group_assignment(
                class_groups,
                group_features,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
            )
            if resolved_attributes
            else _weighted_group_assignment(
                class_groups,
                {group_id: len(grouped[label][group_id]) for group_id in class_groups},
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
            )
        )
        for split, selected_groups in split_groups.items():
            for group_id in selected_groups:
                splits[split].extend(grouped[label][group_id])

    for values in splits.values():
        values.sort()
    validate_disjoint_splits(splits)
    return splits


def canonical_group_id(terminal_id: object, run_id: object, session_id: object, day: object) -> str:
    return "|".join(str(value) for value in (terminal_id, run_id, session_id, day))


def validate_disjoint_splits(splits: Mapping[str, Iterable[str]]) -> None:
    required = ("train", "val", "test")
    missing = [name for name in required if name not in splits]
    if missing:
        raise ValueError(f"Missing split(s): {', '.join(missing)}")
    sets = {name: set(splits[name]) for name in required}
    overlaps = {
        "train_val": sets["train"] & sets["val"],
        "train_test": sets["train"] & sets["test"],
        "val_test": sets["val"] & sets["test"],
    }
    leaking = {name: sorted(values) for name, values in overlaps.items() if values}
    if leaking:
        raise ValueError(f"Session leakage detected between splits: {leaking}")


def write_split_manifest(
    path: str | Path,
    splits: Mapping[str, Iterable[str]],
    *,
    seed: int,
    dataset: str,
) -> dict[str, object]:
    materialized = {name: sorted(set(values)) for name, values in splits.items()}
    validate_disjoint_splits(materialized)
    payload: dict[str, object] = {
        "dataset": dataset,
        "seed": seed,
        "splits": materialized,
        "counts": {name: len(materialized[name]) for name in ("train", "val", "test")},
        "overlap": {
            "train_val": len(set(materialized["train"]) & set(materialized["val"])),
            "train_test": len(set(materialized["train"]) & set(materialized["test"])),
            "val_test": len(set(materialized["val"]) & set(materialized["test"])),
        },
    }
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def dataset_manifest(
    spec: DatasetSpec,
    sessions: Sequence[SessionSource],
    data_root: str | Path,
    *,
    include_content_hash: bool = False,
) -> dict[str, object]:
    root = Path(data_root)
    source_rows = []
    for session in sessions:
        stat = session.path.stat()
        row = {
            "session_id": session.session_id,
            "label": session.label,
            "path": session.path.relative_to(root).as_posix(),
            "raw_id": session.raw_id,
            "parent_session_id": session.parent_session_id,
            "episode_index": session.episode_index,
            "episode_start_time": session.episode_start_time,
            "episode_end_time": session.episode_end_time,
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
        if include_content_hash:
            row["content_sha256"] = file_content_sha256(session.path)
        source_rows.append(row)
    fingerprint = _fingerprint(source_rows)
    return {"dataset": spec.name, "fingerprint": fingerprint, "sessions": source_rows, "session_count": len(source_rows)}


def file_content_sha256(path: str | Path) -> str:
    value = Path(path)
    stat = value.stat()
    key = (
        str(value.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
        int(getattr(stat, "st_ino", 0)),
    )
    cached = _CONTENT_HASH_CACHE.get(key)
    if cached is not None:
        return cached
    digest = hashlib.sha256()
    with value.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    result = digest.hexdigest()
    _CONTENT_HASH_CACHE[key] = result
    return result


def split_fingerprint(splits: Mapping[str, Iterable[str]], *, seed: int, dataset: str) -> str:
    payload = {"dataset": dataset, "seed": seed, "splits": {key: sorted(values) for key, values in splits.items()}}
    return _fingerprint(payload)


def validate_catalog(config_path: str | Path, *, dataset: str | None = None) -> dict[str, object]:
    from .config import load_experiment_config, load_mapping
    from .data import _classify_domain
    from .preprocessing import resolve_grouping_metadata

    raw = load_mapping(config_path)
    data = raw.get("data", {})
    root = resolve_config_data_root(config_path, data.get("data_root") or ".")
    names = (dataset,) if dataset else ("d1", "d2", "d3", "dext")
    report: dict[str, object] = {"data_root": str(root.resolve()), "datasets": {}}
    for name in names:
        if name not in DEFAULT_DATASETS:
            raise ValueError(f"Unknown dataset: {name}")
        try:
            experiment_config = load_experiment_config(config_path)
            discovered_sessions = discover_sessions(
                DEFAULT_DATASETS[name],
                root,
                domain_col=experiment_config.data.domain_col,
                domain_classifier=lambda value: _classify_domain(
                    value, experiment_config.data
                ),
            )
            required_span = max(
                0.0,
                float(
                    experiment_config.data.window_seconds
                    - experiment_config.data.micro_interval_seconds
                ),
            )
            sessions = [
                item
                for item in discovered_sessions
                if item.episode_start_time is None
                or item.episode_end_time is None
                or item.episode_end_time - item.episode_start_time >= required_span
            ]
            excluded_short_episodes = len(discovered_sessions) - len(sessions)
            if (
                experiment_config.data.minimum_sessions
                and len(sessions) < experiment_config.data.minimum_sessions
            ):
                raise ValueError(
                    "Configuration requires at least "
                    f"{experiment_config.data.minimum_sessions} execution sessions; "
                    f"discovered {len(sessions)}"
                )
            grouping, grouping_audit = resolve_grouping_metadata(
                sessions, root, experiment_config.data
            )
            splits = stratified_group_split(
                [item.session_id for item in sessions],
                [item.label for item in sessions],
                group_ids=[grouping[item.session_id]["group_id"] for item in sessions],
                balance_attributes={
                    "terminal": [
                        grouping[item.session_id]["terminal"] for item in sessions
                    ],
                    "operator": [
                        grouping[item.session_id]["operator"] for item in sessions
                    ],
                    "collection_day": [
                        grouping[item.session_id]["collection_day"] for item in sessions
                    ],
                },
                seed=experiment_config.data.seed,
                train_ratio=experiment_config.data.train_ratio,
                val_ratio=experiment_config.data.val_ratio,
                test_ratio=experiment_config.data.test_ratio,
            )
            report["datasets"][name] = {
                "status": "ready",
                "discovered_sessions": len(discovered_sessions),
                "sessions": len(sessions),
                "positive": sum(item.label == 1 for item in sessions),
                "negative": sum(item.label == 0 for item in sessions),
                "excluded_short_episodes": excluded_short_episodes,
                "grouping": grouping_audit,
                "split_sessions": {key: len(value) for key, value in splits.items()},
                "window_budget": {
                    "mode": experiment_config.data.window_budget_mode,
                    "requested_bot_windows": DEFAULT_DATASETS[name].target_bot_windows,
                    "requested_human_windows": DEFAULT_DATASETS[name].target_human_windows,
                    "capacity_checked_during_preprocessing": False,
                },
            }
        except (FileNotFoundError, InsufficientGroupsError, ValueError) as exc:
            report["datasets"][name] = {"status": "blocked", "reason": str(exc)}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def resolve_config_data_root(config_path: str | Path, configured_root: str | Path) -> Path:
    root = Path(configured_root).expanduser()
    if root.is_absolute():
        return root.resolve()
    path = Path(config_path).expanduser().resolve()
    project_root = path.parent
    for candidate in path.parents:
        if candidate.name == "configs":
            project_root = candidate.parent
            break
    return (project_root / root).resolve()


def build_time_windows(
    frame: pd.DataFrame,
    *,
    terminal_col: str,
    time_col: str,
    domain_col: str,
    numeric_cols: Sequence[str],
    label_col: str,
    window_seconds: int,
    stride_seconds: int,
    micro_interval_seconds: int = 1,
    causal_context_seconds: int | None = None,
    max_windows: int | None = None,
    domain_classifier: Callable[[str], int] | None = None,
    service_rules: Mapping[str, Sequence[str]] | None = None,
) -> list[TimeWindow]:
    if min(window_seconds, stride_seconds, micro_interval_seconds) <= 0:
        raise ValueError("Window, stride and micro interval must be positive")
    if window_seconds % micro_interval_seconds:
        raise ValueError("window_seconds must be divisible by micro_interval_seconds")
    causal_context_seconds = (
        window_seconds
        if causal_context_seconds is None
        else int(causal_context_seconds)
    )
    if (
        causal_context_seconds <= 0
        or causal_context_seconds % micro_interval_seconds
    ):
        raise ValueError(
            "causal_context_seconds must be positive and divisible by micro_interval_seconds"
        )

    required = [terminal_col, time_col, domain_col, label_col, *numeric_cols]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Traffic frame missing columns: {missing}")

    windows: list[TimeWindow] = []
    for session_id, raw_session in frame.groupby(terminal_col, sort=True):
        session = raw_session.copy()
        seconds = _time_as_seconds(session[time_col])
        relative_seconds = seconds - seconds.min()
        scaled_bins = relative_seconds / micro_interval_seconds
        scaled_values = scaled_bins.to_numpy(dtype=float)
        max_bin = (
            math.floor(float(np.max(scaled_values)))
            if scaled_values.size and np.isfinite(scaled_values).all()
            else _MAX_BIN_INDEX + 1
        )
        if (
            not np.isfinite(scaled_values).all()
            or scaled_values.size == 0
            or max_bin > _MAX_BIN_INDEX
        ):
            raise ValueError(
                f"Session {session_id!r} time values exceed the supported range "
                "for integer window bins"
            )
        session["_bin"] = np.floor(scaled_values).astype(np.int64)
        session["_relative_time"] = relative_seconds.to_numpy(dtype=float)
        if domain_classifier is None:
            session["_domain_type"] = 1
        else:
            session["_domain_type"] = (
                session[domain_col]
                .fillna("<UNK>")
                .astype(str)
                .map(domain_classifier)
                .astype(int)
            )
        session_label = int(round(float(session[label_col].mode().iloc[0])))
        last_bin = int(session["_bin"].max())
        bins_per_window = window_seconds // micro_interval_seconds
        causal_bins = causal_context_seconds // micro_interval_seconds
        last_start_bin = last_bin - bins_per_window + 1
        if last_start_bin < 0:
            continue

        stride_bins = max(1, stride_seconds // micro_interval_seconds)
        start_count = last_start_bin // stride_bins + 1
        if max_windows is not None:
            if max_windows < 1:
                raise ValueError("max_windows must be positive when provided")
            if start_count > max_windows:
                if max_windows == 1:
                    selected_indices = [start_count // 2]
                else:
                    selected_indices = [
                        _round_ratio_to_even(
                            index * (start_count - 1),
                            max_windows - 1,
                        )
                        for index in range(max_windows)
                    ]
                start_bins = [index * stride_bins for index in selected_indices]
            else:
                start_bins = [index * stride_bins for index in range(start_count)]
            selected_bins = _selected_window_bins(
                start_bins,
                encoder_bins=bins_per_window,
                causal_bins=causal_bins,
            )
        else:
            start_bins = list(range(0, last_start_bin + 1, stride_bins))
            selected_bins = (
                None
                if causal_bins == bins_per_window
                else _selected_window_bins(
                    start_bins,
                    encoder_bins=bins_per_window,
                    causal_bins=causal_bins,
                )
            )

        aggregated = _aggregate_micro_intervals(
            session,
            terminal_col=terminal_col,
            time_col=time_col,
            domain_col=domain_col,
            numeric_cols=numeric_cols,
            label_col=label_col,
            session_id=str(session_id),
            session_label=session_label,
            last_bin=last_bin,
            bin_index=selected_bins,
            micro_interval_seconds=micro_interval_seconds,
            domain_classifier=domain_classifier,
            service_rules=service_rules,
        )
        for start_bin in start_bins:
            encoder_end_bin = start_bin + bins_per_window
            encoder_mask = (
                (session["_bin"] >= start_bin)
                & (session["_bin"] < encoder_end_bin)
                & session["_domain_type"].isin((1, 2))
            )
            window_frame = session.loc[encoder_mask].copy()
            window_frame[time_col] = (
                window_frame["_relative_time"]
                - float(start_bin * micro_interval_seconds)
            )
            window_frame = (
                window_frame.sort_values(time_col, kind="mergesort")
                .drop(columns=["_bin", "_relative_time", "_domain_type"])
                .reset_index(drop=True)
            )

            causal_end_bin = encoder_end_bin
            causal_start_bin = causal_end_bin - causal_bins
            if selected_bins is None:
                causal_frame = aggregated.iloc[
                    causal_start_bin:causal_end_bin
                ].reset_index(drop=True)
            else:
                causal_frame = aggregated.reindex(
                    pd.RangeIndex(
                        causal_start_bin,
                        causal_end_bin,
                        name="_bin",
                    )
                ).reset_index(drop=True)
            windows.append(
                TimeWindow(
                    session_id=str(session_id),
                    label=session_label,
                    start_time=float(start_bin * micro_interval_seconds),
                    frame=window_frame,
                    causal_frame=causal_frame,
                    causal_valid=causal_start_bin >= 0,
                )
            )
    return windows


def _selected_window_bins(
    start_bins: Sequence[int],
    *,
    encoder_bins: int,
    causal_bins: int,
) -> np.ndarray:
    ranges = []
    for start in start_bins:
        ranges.append(np.arange(start, start + encoder_bins, dtype=np.int64))
        causal_end = start + encoder_bins
        ranges.append(
            np.arange(causal_end - causal_bins, causal_end, dtype=np.int64)
        )
    return np.unique(np.concatenate(ranges))


def _session_source(
    prefix: str,
    relative: str,
    path: Path,
    source: SourceSpec,
    *,
    raw_id: str | None = None,
    episode_index: int | None = None,
    episode_start_time: float | None = None,
    episode_end_time: float | None = None,
) -> SessionSource:
    raw_suffix = "" if raw_id is None else f"__id_{raw_id}"
    parent_session_id = f"{prefix}__{relative}{raw_suffix}"
    episode_suffix = "" if episode_index is None else f"__episode_{episode_index:04d}"
    return SessionSource(
        session_id=f"{parent_session_id}{episode_suffix}",
        label=int(source.label),
        path=path,
        raw_id=raw_id,
        source_name=source.source_name or source.path,
        subgroup=source.subgroup,
        parent_session_id=(
            parent_session_id
            if episode_index is not None and not source.independent_episodes
            else None
        ),
        episode_index=episode_index,
        episode_start_time=episode_start_time,
        episode_end_time=episode_end_time,
    )


def _read_unique_ids(path: Path, id_column: str) -> list[str]:
    values: set[str] = set()
    try:
        chunks = pd.read_csv(
            path,
            usecols=[id_column, "time"],
            dtype={id_column: "string", "time": "string"},
            chunksize=250_000,
        )
        for chunk in chunks:
            valid = _valid_session_id_mask(chunk[id_column]) & _valid_time_mask(chunk["time"])
            values.update(
                _normalize_id(value) for value in chunk.loc[valid, id_column].unique()
            )
    except ValueError as exc:
        raise ValueError(
            f"CSV {path} does not contain usable {id_column!r} and 'time' columns"
        ) from exc
    if not values:
        raise ValueError(f"CSV {path} contains no usable values in {id_column!r}")
    return sorted(values)


def _read_inactivity_episodes(
    path: Path,
    id_column: str,
    inactivity_gap_seconds: float,
    maximum_duration_seconds: float | None,
    *,
    domain_col: str | None = None,
    domain_classifier: Callable[[str], int] | None = None,
) -> list[tuple[str, int, float, float]]:
    times_by_id: dict[str, list[np.ndarray]] = {}
    usecols = [id_column, "time"]
    dtypes = {id_column: "string", "time": "string"}
    if domain_col is not None:
        usecols.append(domain_col)
        dtypes[domain_col] = "string"
    try:
        chunks = pd.read_csv(
            path,
            usecols=usecols,
            dtype=dtypes,
            chunksize=250_000,
        )
        for chunk in chunks:
            valid = _valid_session_id_mask(chunk[id_column]) & _valid_time_mask(chunk["time"])
            if domain_col is not None and domain_classifier is not None:
                domain_types = (
                    chunk[domain_col]
                    .fillna("")
                    .astype(str)
                    .map(domain_classifier)
                )
                valid &= domain_types.isin((1, 2))
            if not valid.any():
                continue
            selected = chunk.loc[valid, [id_column, "time"]].copy()
            selected["_normalized_id"] = selected[id_column].map(_normalize_id)
            selected["_seconds"] = _time_as_seconds(selected["time"])
            for raw_id, group in selected.groupby("_normalized_id", sort=False):
                times_by_id.setdefault(str(raw_id), []).append(
                    group["_seconds"].to_numpy(dtype=float)
                )
    except ValueError as exc:
        raise ValueError(
            f"CSV {path} must contain usable {id_column!r} and 'time' columns for episode sessions"
        ) from exc

    episodes: list[tuple[str, int, float, float]] = []
    for raw_id in sorted(times_by_id):
        times = np.sort(np.concatenate(times_by_id[raw_id]))
        source = SourceSpec(
            path="",
            label=0,
            inactivity_gap_seconds=inactivity_gap_seconds,
            maximum_duration_seconds=maximum_duration_seconds,
        )
        for episode_index, bounds in enumerate(split_inactivity_episodes(times, source), start=1):
            values = np.asarray(bounds, dtype=float)
            if values.size:
                episodes.append(
                    (raw_id, episode_index, float(values[0]), float(values[-1]))
                )
    if not episodes:
        raise ValueError(f"CSV {path} contains no usable inactivity episodes")
    return episodes


def split_inactivity_episodes(
    times: Sequence[float],
    source: SourceSpec,
) -> list[tuple[float, float]]:
    values = np.sort(np.asarray(times, dtype=float))
    if values.size == 0:
        return []
    idle = source.inactivity_gap_seconds
    maximum = source.maximum_duration_seconds
    if idle is None or idle <= 0:
        raise ValueError("inactivity_gap_seconds must be positive")
    if maximum is not None and maximum <= 0:
        raise ValueError("maximum_duration_seconds must be positive")
    episodes: list[tuple[float, float]] = []
    start = previous = float(values[0])
    for raw in values[1:]:
        current = float(raw)
        exceeds_idle = current - previous >= float(idle)
        exceeds_maximum = maximum is not None and current - start >= float(maximum)
        if exceeds_idle or exceeds_maximum:
            episodes.append((start, previous))
            start = current
        previous = current
    episodes.append((start, previous))
    return episodes


def _normalize_id(value: object) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _ensure_unique_session_ids(sessions: Sequence[SessionSource]) -> None:
    ids = [session.session_id for session in sessions]
    if len(ids) != len(set(ids)):
        raise ValueError("Dataset discovery produced duplicate session IDs")


def _split_counts(total: int, train_ratio: float, val_ratio: float) -> tuple[int, int]:
    train_count = min(total - 2, max(1, int(total * train_ratio)))
    remaining = total - train_count
    val_count = min(remaining - 1, max(1, int(total * val_ratio)))
    return train_count, val_count


def _weighted_group_assignment(
    groups: Sequence[str],
    weights: Mapping[str, int],
    *,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> dict[str, list[str]]:
    names = ("train", "val", "test")
    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    total_weight = float(sum(weights[group_id] for group_id in groups))
    targets = {name: total_weight * ratios[name] for name in names}
    assigned = {name: [] for name in names}
    assigned_weight = {name: 0.0 for name in names}

    for index, group_id in enumerate(groups):
        empty = [name for name in names if not assigned[name]]
        remaining = len(groups) - index
        candidates = empty if len(empty) == remaining else list(names)
        destination = max(
            candidates,
            key=lambda name: (targets[name] - assigned_weight[name], ratios[name]),
        )
        assigned[destination].append(group_id)
        assigned_weight[destination] += float(weights[group_id])
    return assigned


def _balanced_group_assignment(
    groups: Sequence[str],
    group_features: Mapping[str, Mapping[tuple[str, str], int]],
    *,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> dict[str, list[str]]:
    names = ("train", "val", "test")
    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    totals: dict[tuple[str, str], float] = {}
    for group_id in groups:
        for feature, count in group_features[group_id].items():
            totals[feature] = totals.get(feature, 0.0) + float(count)
    family_totals: dict[str, float] = {}
    for (family, _), total in totals.items():
        family_totals[family] = family_totals.get(family, 0.0) + total
    class_feature = next(feature for feature in totals if feature[0] == "class")
    class_total = int(round(totals[class_feature]))
    train_target, val_target = _split_counts(
        class_total, train_ratio, val_ratio
    )
    class_targets = {
        "train": float(train_target),
        "val": float(val_target),
        "test": float(class_total - train_target - val_target),
    }
    assigned = {name: [] for name in names}
    counts = {name: {feature: 0.0 for feature in totals} for name in names}

    def score(destination: str, group_id: str) -> float:
        error = 0.0
        additions = group_features[group_id]
        for name in names:
            for feature, total in totals.items():
                value = counts[name][feature]
                if name == destination:
                    value += float(additions.get(feature, 0))
                target = total * ratios[name]
                denominator = max(family_totals[feature[0]] * total, 1.0)
                error += (value - target) ** 2 / denominator
        return error

    for index, group_id in enumerate(groups):
        empty = [name for name in names if not assigned[name]]
        remaining = len(groups) - index
        candidates = empty if len(empty) == remaining else list(names)
        class_weight = float(group_features[group_id].get(class_feature, 0))
        within_target = [
            name
            for name in candidates
            if counts[name][class_feature] + class_weight <= class_targets[name]
        ]
        if within_target:
            candidates = within_target
        destination = min(
            candidates,
            key=lambda name: (
                score(name, group_id),
                -ratios[name],
                names.index(name),
            ),
        )
        assigned[destination].append(group_id)
        for feature, count in group_features[group_id].items():
            counts[destination][feature] += float(count)
    return assigned


def _time_as_seconds(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.notna().all():
        return numeric.astype(float)
    datetimes = pd.to_datetime(values, errors="coerce", utc=True)
    if datetimes.isna().any():
        raise ValueError("Time column contains values that are neither numeric nor datetimes")
    return datetimes.astype("int64").astype(float) / 1_000_000_000.0


def _valid_time_mask(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.notna().any():
        numeric_values = numeric.to_numpy(dtype=float)
        valid = np.isfinite(numeric_values) & (
            np.abs(numeric_values) <= _MAX_SUPPORTED_TIME_SECONDS
        )
        return pd.Series(valid, index=values.index)
    return pd.to_datetime(values, errors="coerce", utc=True).notna()


def _valid_session_id_mask(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    return pd.Series(np.isfinite(numeric.to_numpy(dtype=float)), index=values.index)


def _aggregate_micro_intervals(
    session: pd.DataFrame,
    *,
    terminal_col: str,
    time_col: str,
    domain_col: str,
    numeric_cols: Sequence[str],
    label_col: str,
    session_id: str,
    session_label: int,
    last_bin: int,
    bin_index: Sequence[int] | np.ndarray | pd.Index | None = None,
    micro_interval_seconds: int,
    domain_classifier: Callable[[str], int] | None = None,
    service_rules: Mapping[str, Sequence[str]] | None = None,
) -> pd.DataFrame:
    if bin_index is None:
        index = pd.RangeIndex(last_bin + 1, name="_bin")
    else:
        index = pd.Index(bin_index, dtype=np.int64, name="_bin").drop_duplicates().sort_values()
    numeric = session.groupby("_bin")[list(numeric_cols)].sum().reindex(index, fill_value=0)
    domains = (
        session.assign(**{domain_col: session[domain_col].fillna("<UNK>").astype(str)})
        .groupby("_bin")[domain_col]
        .first()
        .reindex(index, fill_value="<UNK>")
    )
    classified = session[domain_col].fillna("<UNK>").astype(str)
    domain_types = classified.map(domain_classifier or (lambda value: 0)).astype(int)
    service_ids = classified.map(lambda value: service_group_id(value, service_rules)).astype(int)
    up_col = next((column for column in numeric_cols if "up" in column.lower()), numeric_cols[0])
    down_col = next((column for column in numeric_cols if "down" in column.lower()), numeric_cols[min(1, len(numeric_cols) - 1)])
    up_values = pd.to_numeric(session[up_col], errors="coerce").fillna(0.0).clip(lower=0.0)
    down_values = pd.to_numeric(session[down_col], errors="coerce").fillna(0.0).clip(lower=0.0)
    sufficient = pd.DataFrame(
        {
            "_bin": session["_bin"].to_numpy(),
            "causal_q": np.where(domain_types == 1, up_values + down_values, 0.0),
            "causal_p": np.where(domain_types == 2, up_values + down_values, 0.0),
            "scm_q_down": np.where(domain_types == 1, down_values, 0.0),
            "scm_p_up": np.where(domain_types == 2, up_values, 0.0),
            "scm_q_count": np.where(domain_types == 1, 1.0, 0.0),
            "scm_p_count": np.where(domain_types == 2, 1.0, 0.0),
        }
    )
    sufficient = sufficient.groupby("_bin").sum().reindex(index, fill_value=0.0)
    active = session.groupby("_bin").size().reindex(index, fill_value=0)
    result = pd.DataFrame(index=index)
    result[terminal_col] = session_id
    result[time_col] = index.to_numpy(dtype=float) * micro_interval_seconds
    result[domain_col] = domains.to_numpy()
    for column in numeric_cols:
        result[column] = numeric[column].to_numpy()
    result["active_flow_count"] = active.to_numpy(dtype=float)
    result["service_group_id"] = np.asarray([service_group_id(value, service_rules) for value in domains], dtype=int)
    for column in sufficient.columns:
        result[column] = sufficient[column].to_numpy(dtype=float)
    result[label_col] = session_label
    return result


def _fingerprint(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
