from __future__ import annotations

import json
import hashlib
import math
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .config import DataConfig
from .data import UNK_DOMAIN, _classify_domain
from model.gct import GCT_LAGS, granger_descriptors
from model.scm import (
    SCMArtifacts,
    SCMChannels,
    SCM_NORMALIZATION_EPSILON,
    GradientBoostedModel,
    apply_scm_model_with_residuals,
    build_aggregated_scm_channels,
    fit_scm_normalization,
    fit_grouped_scm_with_residuals,
    parse_service_group_rules,
)
from model.te import TE_HISTORY, TE_NEIGHBORS, TE_SURROGATES, transfer_entropy_descriptor
from .datasets import (
    DatasetSpec,
    SessionSource,
    build_time_windows,
    canonical_group_id,
    dataset_manifest,
    discover_sessions,
    _time_as_seconds,
    _valid_time_mask,
    split_fingerprint,
    stratified_group_split,
    write_split_manifest,
)
from .fixed_splits import load_fixed_session_splits


@dataclass(frozen=True)
class PreparedDataset:
    processed_dir: Path
    dataset_manifest: dict[str, object]
    split_manifest: dict[str, object]
    artifacts: dict[str, object]
    scm_manifest: dict[str, object]


def _discover_protocol_sessions(
    spec: DatasetSpec,
    data_root: str | Path,
    config: DataConfig,
) -> list[SessionSource]:
    return discover_sessions(
        spec,
        data_root,
        domain_col=config.domain_col,
        domain_classifier=lambda value: _classify_domain(value, config),
    )


def _seeded_session_order(session_ids: Iterable[str], seed: int) -> list[str]:
    return sorted(
        (str(value) for value in session_ids),
        key=lambda value: (
            hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest(),
            value,
        ),
    )


def _allocate_session_window_quotas(
    sessions: Sequence[SessionSource],
    candidate_counts: dict[str, int],
    *,
    budget: int,
    seed: int,
) -> dict[str, int]:
    if budget < 1:
        raise ValueError("Window budget must be positive")
    ids = [str(item.session_id) for item in sessions]
    capacities = {session_id: int(candidate_counts.get(session_id, 0)) for session_id in ids}
    candidates = sum(capacities.values())
    if candidates < budget:
        raise ValueError(
            "Insufficient candidate windows for requested budget: "
            f"requested={budget} candidates={candidates}"
        )
    order = _seeded_session_order(ids, seed)
    quotas = {session_id: 0 for session_id in ids}
    remaining = int(budget)
    active = [session_id for session_id in order if capacities[session_id] > 0]
    while remaining:
        active = [session_id for session_id in active if quotas[session_id] < capacities[session_id]]
        if not active:
            raise RuntimeError("Window quota allocation exhausted candidates unexpectedly")
        if remaining < len(active):
            for session_id in active[:remaining]:
                quotas[session_id] += 1
            remaining = 0
            continue
        step = max(1, remaining // len(active))
        allocated = 0
        for session_id in active:
            increment = min(step, capacities[session_id] - quotas[session_id])
            quotas[session_id] += increment
            allocated += increment
        remaining -= allocated
    return quotas


def _allocate_split_window_targets(total: int, config: DataConfig) -> dict[str, int]:
    names = ("train", "val", "test")
    ratios = (config.train_ratio, config.val_ratio, config.test_ratio)
    raw = [int(total) * float(ratio) for ratio in ratios]
    targets = [math.floor(value) for value in raw]
    remaining = int(total) - sum(targets)
    order = sorted(
        range(len(names)),
        key=lambda index: (-(raw[index] - targets[index]), index),
    )
    for index in order[:remaining]:
        targets[index] += 1
    return dict(zip(names, targets))


def _rebalance_split_window_targets(
    nominal: dict[str, int],
    capacities: dict[str, int],
    *,
    total: int,
) -> dict[str, int]:
    names = ("train", "val", "test")
    candidates = sum(int(capacities.get(name, 0)) for name in names)
    if candidates < int(total):
        raise ValueError(
            "Insufficient candidate windows for requested budget: "
            f"requested={int(total)} candidates={candidates}"
        )
    adjusted = {
        name: min(int(nominal[name]), int(capacities.get(name, 0)))
        for name in names
    }
    remaining = int(total) - sum(adjusted.values())
    for name in names:
        spare = int(capacities.get(name, 0)) - adjusted[name]
        increment = min(remaining, max(0, spare))
        adjusted[name] += increment
        remaining -= increment
        if remaining == 0:
            break
    if remaining:
        raise RuntimeError("Split window rebalance left an unallocated budget")
    return adjusted


def _build_window_budget(
    spec: DatasetSpec,
    splits: dict[str, list[str]],
    by_id: dict[str, SessionSource],
    candidate_counts: dict[str, int],
    config: DataConfig,
    *,
    seed: int,
) -> tuple[dict[str, dict[str, int]] | None, dict[str, object] | None]:
    if config.window_budget_mode == "per_session_cap":
        return None, None
    if spec.target_bot_windows is None or spec.target_human_windows is None:
        raise ValueError(
            f"Dataset {spec.name!r} has no target window totals for "
            f"window_budget_mode={config.window_budget_mode}"
        )
    totals = {0: int(spec.target_human_windows), 1: int(spec.target_bot_windows)}
    nominal_split_targets = {
        label: _allocate_split_window_targets(total, config)
        for label, total in totals.items()
    }
    split_capacities = {
        label: {
            split_name: sum(
                int(candidate_counts[session_id])
                for session_id in splits[split_name]
                if int(by_id[session_id].label) == label
            )
            for split_name in ("train", "val", "test")
        }
        for label in (0, 1)
    }
    split_targets = {
        label: _rebalance_split_window_targets(
            nominal_split_targets[label],
            split_capacities[label],
            total=totals[label],
        )
        for label in (0, 1)
    }
    quotas_by_split: dict[str, dict[str, int]] = {}
    per_session: list[dict[str, object]] = []
    candidate_totals = {0: 0, 1: 0}
    selected_totals = {0: 0, 1: 0}
    for split_name in ("train", "val", "test"):
        split_quotas: dict[str, int] = {}
        for label in (0, 1):
            class_sessions = [
                by_id[session_id]
                for session_id in splits[split_name]
                if int(by_id[session_id].label) == label
            ]
            target = int(split_targets[label][split_name])
            quotas = _allocate_session_window_quotas(
                class_sessions,
                candidate_counts,
                budget=target,
                seed=seed + label * 1009,
            )
            split_quotas.update(quotas)
            candidate_totals[label] += sum(
                int(candidate_counts[item.session_id]) for item in class_sessions
            )
            selected_totals[label] += sum(quotas.values())
            for item in class_sessions:
                per_session.append(
                    {
                        "session_id": item.session_id,
                        "split": split_name,
                        "label": label,
                        "candidates": int(candidate_counts[item.session_id]),
                        "selected": int(quotas[item.session_id]),
                    }
                )
        quotas_by_split[split_name] = split_quotas
    payload: dict[str, object] = {
        "protocol": config.window_budget_mode,
        "dataset": spec.name,
        "seed": int(seed),
        "requested_totals": {str(key): value for key, value in totals.items()},
        "nominal_split_targets": {
            split: {
                str(label): int(nominal_split_targets[label][split])
                for label in (0, 1)
            }
            for split in ("train", "val", "test")
        },
        "split_targets": {
            split: {str(label): int(split_targets[label][split]) for label in (0, 1)}
            for split in ("train", "val", "test")
        },
        "candidate_totals": {
            str(key): int(value) for key, value in candidate_totals.items()
        },
        "split_capacities": {
            split: {
                str(label): int(split_capacities[label][split])
                for label in (0, 1)
            }
            for split in ("train", "val", "test")
        },
        "selected_totals": {
            str(key): int(value) for key, value in selected_totals.items()
        },
        "per_session": sorted(per_session, key=lambda row: str(row["session_id"])),
    }
    payload["fingerprint"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    return quotas_by_split, payload


def _cache_contract(
    spec: DatasetSpec,
    *,
    minimum_sessions: int,
    window_budget_mode: str = "per_session_cap",
    fixed_split_manifest: str | None = None,
    data_root: str | Path | None = None,
) -> dict[str, object]:
    contract = {
        "schema": "session_cache_v12",
        "dataset_spec": asdict(spec),
        "minimum_sessions": int(minimum_sessions),
        "window_budget_mode": str(window_budget_mode),
    }
    if fixed_split_manifest:
        if data_root is None:
            raise ValueError("data_root is required with fixed_split_manifest")
        path = _resolve_optional_manifest(fixed_split_manifest, data_root)
        contract["fixed_split_manifest"] = {
            "path": str(path.resolve()),
            "fingerprint": hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "missing",
        }
    return json.loads(json.dumps(contract, sort_keys=True))


def _load_current_cache(
    output: Path,
    *,
    source_fingerprint: str,
    cache_contract: dict[str, object],
    required_manifest: dict[str, object] | None = None,
) -> PreparedDataset | None:
    try:
        manifest = json.loads((output / "dataset_manifest.json").read_text(encoding="utf-8"))
        split_manifest = json.loads((output / "split_manifest.json").read_text(encoding="utf-8"))
        artifacts = json.loads((output / "artifacts.json").read_text(encoding="utf-8"))
        scm_manifest = json.loads((output / "scm_manifest.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    if str(manifest.get("source_fingerprint", "")) != str(source_fingerprint):
        return None
    if manifest.get("cache_contract") != cache_contract:
        return None
    if any(not (output / f"{split}.npz").exists() for split in ("train", "val", "test")):
        return None
    for key, expected in (required_manifest or {}).items():
        if manifest.get(key) != expected:
            return None
    return PreparedDataset(output, manifest, split_manifest, artifacts, scm_manifest)


def prepare_online_evaluation_dataset(
    spec: DatasetSpec,
    data_root: str | Path,
    output_file: str | Path,
    config: DataConfig,
    *,
    source: PreparedDataset,
    te_dimensions: int,
    force: bool = False,
) -> dict[str, int]:
    from .evaluation import (
        online_content_fingerprint,
        validate_online_dataset,
    )

    output = Path(output_file)
    sessions = _discover_protocol_sessions(spec, data_root, config)
    source_manifest = dataset_manifest(
        spec, sessions, data_root, include_content_hash=not config.allow_proxy_grouping
    )
    sessions, excluded_short, _ = _filter_window_eligible_sessions(sessions, config)
    if excluded_short:
        raise ValueError(
            "Verified online cohort contains sessions shorter than one complete window: "
            f"{len(excluded_short)}"
        )
    labels = [int(item.label) for item in sessions]
    if len(sessions) != 1279 or labels.count(1) != 400 or labels.count(0) != 879:
        raise ValueError(
            "Online evaluation cohort requires exactly 1279 sessions "
            f"(400 bot, 879 benign); found {len(sessions)} "
            f"({labels.count(1)} bot, {labels.count(0)} benign)"
        )
    raw_manifest = source_manifest
    source_splits = tuple(
        _load_npz_mapping(source.processed_dir / f"{name}.npz")
        for name in ("train", "val", "test")
    )
    expected_encoding = {
        "source_dataset_fingerprint": source.dataset_manifest.get("fingerprint", ""),
        "source_split_fingerprint": source.split_manifest.get("fingerprint", ""),
        "source_scm_fingerprint": source.scm_manifest.get("fingerprint", ""),
        "te_dimensions": int(te_dimensions),
        "encoding_fit_split": "source_train",
        "encoder_representation": "flow_events_v2",
        "causal_context_seconds": int(config.causal_context_seconds),
        "online_raw_fingerprint": raw_manifest.get("fingerprint", ""),
    }
    if output.exists() and not force:
        cached = _load_npz_mapping(output)
        return validate_online_dataset(
            cached, source_splits, expected_encoding=expected_encoding
        )

    grouping, _ = resolve_grouping_metadata(sessions, data_root, config)
    stats = {
        name: np.asarray(source.artifacts[name], dtype=float)
        for name in (
            "numeric_mean", "numeric_std", "time_mean", "time_std", "byte_mean", "byte_std"
        )
    }
    vocab = {
        str(key): int(value) for key, value in dict(source.artifacts["domain_vocab"]).items()
    }
    online = _encode_sessions(sessions, config, stats, vocab, grouping)
    _apply_frozen_scm(online, _scm_artifacts_from_manifest(source.scm_manifest))
    for key, value in expected_encoding.items():
        online[key] = np.asarray(value)
    online["content_fingerprint"] = np.asarray(online_content_fingerprint(online))
    report = validate_online_dataset(
        online, source_splits, expected_encoding=expected_encoding
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **online)
    return report


def prepare_external_test_dataset(
    spec: DatasetSpec,
    data_root: str | Path,
    output_dir: str | Path,
    config: DataConfig,
    *,
    source: PreparedDataset,
    force: bool = False,
) -> PreparedDataset:
    output = Path(output_dir)
    ready = output / "PREPARED"
    discovered_sessions = _discover_protocol_sessions(spec, data_root, config)
    source_manifest = dataset_manifest(
        spec,
        discovered_sessions,
        data_root,
        include_content_hash=not config.allow_proxy_grouping,
    )
    sessions, excluded_short, _ = _filter_window_eligible_sessions(
        discovered_sessions, config
    )
    if len(sessions) < 3:
        raise ValueError("Dext requires at least three unseen external benign sessions")
    raw_manifest = dataset_manifest(
        spec, sessions, data_root, include_content_hash=not config.allow_proxy_grouping
    )
    cache_contract = _cache_contract(spec, minimum_sessions=3)
    if ready.exists() and not force:
        cached = _load_current_cache(
            output,
            source_fingerprint=str(source_manifest["fingerprint"]),
            cache_contract=cache_contract,
            required_manifest={
                "source_dataset_fingerprint": source.dataset_manifest.get("fingerprint"),
                "source_split_fingerprint": source.split_manifest.get("fingerprint"),
            },
        )
        if cached is not None:
            return cached
    grouping, grouping_audit = resolve_grouping_metadata(sessions, data_root, config)
    stats = {
        name: np.asarray(source.artifacts[name], dtype=float)
        for name in (
            "numeric_mean", "numeric_std", "time_mean", "time_std", "byte_mean", "byte_std"
        )
    }
    vocab = {
        str(key): int(value) for key, value in dict(source.artifacts["domain_vocab"]).items()
    }
    external = _encode_sessions(sessions, config, stats, vocab, grouping, require_binary=False)
    _apply_frozen_scm(external, _scm_artifacts_from_manifest(source.scm_manifest))

    source_splits = {
        name: _load_npz_mapping(source.processed_dir / f"{name}.npz")
        for name in ("train", "val", "test")
    }
    source_session_ids = {
        str(value)
        for payload in source_splits.values()
        for value in payload["terminal_ids"]
    }
    external_session_ids = {item.session_id for item in sessions}
    session_overlap = source_session_ids & external_session_ids
    source_group_ids = {
        str(row.get("group_id", ""))
        for row in source.dataset_manifest.get("sessions", [])
        if row.get("group_id")
    }
    external_group_ids = {
        grouping[item.session_id]["group_id"] for item in sessions
    }
    group_overlap = source_group_ids & external_group_ids
    if session_overlap or group_overlap:
        raise ValueError(
            "Dext external data overlaps source data: "
            f"sessions={len(session_overlap)} groups={len(group_overlap)}"
        )
    positive_mask = source_splits["test"]["labels"] >= 0.5
    positive_test = _subset_payload(source_splits["test"], positive_mask)
    combined_test = _concat_payload(positive_test, external)
    if set(combined_test["labels"].astype(int).tolist()) != {0, 1}:
        raise ValueError("Dext external test requires source bot positives and external benign sessions")

    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "train.npz", **source_splits["train"])
    np.savez_compressed(output / "val.npz", **source_splits["val"])
    np.savez_compressed(output / "test.npz", **combined_test)
    manifest = raw_manifest
    manifest.update(
        {
            "source_fingerprint": source_manifest["fingerprint"],
            "discovered_session_count": len(discovered_sessions),
            "excluded_short_sessions": excluded_short,
            "cache_contract": cache_contract,
            "grouping": grouping_audit,
            "role": "unseen_external_benign_test_only",
            "source_dataset_fingerprint": source.dataset_manifest.get("fingerprint"),
            "source_split_fingerprint": source.split_manifest.get("fingerprint"),
        }
    )
    for row in manifest["sessions"]:
        row.update(grouping[str(row["session_id"])])
    manifest["fingerprint"] = hashlib.sha256(
        json.dumps(manifest["sessions"], sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    split_payload = dict(source.split_manifest)
    split_payload.update(
        {
            "dataset": "dext",
            "external_test_sessions": sorted(item.session_id for item in sessions),
            "external_grouping": grouping_audit,
            "external_benign_used_for_fit": False,
            "external_source_session_overlap": len(session_overlap),
            "external_source_group_overlap": len(group_overlap),
            "fingerprint": hashlib.sha256(
                json.dumps(
                    {
                        "source": source.split_manifest.get("fingerprint"),
                        "external": manifest["fingerprint"],
                    },
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest(),
        }
    )
    artifacts = dict(source.artifacts)
    artifacts.update(
        {
            "external_dataset": spec.name,
            "encoding_fit_split": "source_train",
            "source_scm_fingerprint": source.scm_manifest.get("fingerprint"),
        }
    )
    scm_manifest = dict(source.scm_manifest)
    scm_manifest.update(
        {
            "applied_dataset": spec.name,
            "fit_split": "source_train",
            "target_labels_used_for_fit": False,
        }
    )
    for name, payload in (
        ("dataset_manifest.json", manifest),
        ("split_manifest.json", split_payload),
        ("artifacts.json", artifacts),
        ("scm_manifest.json", scm_manifest),
    ):
        (output / name).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    ready.write_text("prepared\n", encoding="utf-8")
    return PreparedDataset(output, manifest, split_payload, artifacts, scm_manifest)


def prepare_transfer_target_dataset(
    spec: DatasetSpec,
    data_root: str | Path,
    output_dir: str | Path,
    config: DataConfig,
    *,
    seed: int,
    source_artifacts: dict[str, object],
    source_scm_manifest: dict[str, object],
    force: bool = False,
) -> PreparedDataset:
    output = Path(output_dir)
    ready = output / "PREPARED"
    discovered_sessions = _discover_protocol_sessions(spec, data_root, config)
    source_manifest = dataset_manifest(
        spec,
        discovered_sessions,
        data_root,
        include_content_hash=not config.allow_proxy_grouping,
    )
    sessions, excluded_short, candidate_counts = _filter_window_eligible_sessions(
        discovered_sessions, config
    )
    _validate_session_count(sessions, config)
    raw_manifest = dataset_manifest(
        spec, sessions, data_root, include_content_hash=not config.allow_proxy_grouping
    )
    cache_contract = _cache_contract(
        spec,
        minimum_sessions=config.minimum_sessions,
        window_budget_mode=config.window_budget_mode,
        fixed_split_manifest=config.fixed_split_manifest,
        data_root=data_root,
    )
    if ready.exists() and not force:
        cached = _load_current_cache(
            output,
            source_fingerprint=str(source_manifest["fingerprint"]),
            cache_contract=cache_contract,
            required_manifest={"encoding_fit_split": "source_train"},
        )
        if cached is not None:
            if str(cached.artifacts.get("source_scm_fingerprint", "")) == str(
                source_scm_manifest.get("fingerprint", "")
            ):
                return cached
    grouping, grouping_audit = resolve_grouping_metadata(sessions, data_root, config)
    fixed_split_audit = None
    if config.fixed_split_manifest:
        fixed_path = _resolve_optional_manifest(config.fixed_split_manifest, data_root)
        splits, fixed_split_audit = load_fixed_session_splits(fixed_path, sessions, grouping)
    else:
        splits = stratified_group_split(
            [item.session_id for item in sessions],
            [item.label for item in sessions],
            group_ids=[grouping[item.session_id]["group_id"] for item in sessions],
            balance_attributes={
                "terminal": [grouping[item.session_id]["terminal"] for item in sessions],
                "operator": [grouping[item.session_id]["operator"] for item in sessions],
                "collection_day": [
                    grouping[item.session_id]["collection_day"] for item in sessions
                ],
            },
            seed=seed,
            train_ratio=config.train_ratio,
            val_ratio=config.val_ratio,
            test_ratio=config.test_ratio,
        )
    by_id = {item.session_id: item for item in sessions}
    quotas_by_split, budget_manifest = _build_window_budget(
        spec,
        splits,
        by_id,
        candidate_counts,
        config,
        seed=seed,
    )
    output.mkdir(parents=True, exist_ok=True)
    split_payload = write_split_manifest(output / "split_manifest.json", splits, seed=seed, dataset=spec.name)
    split_groups = {
        name: sorted({grouping[session_id]["group_id"] for session_id in ids})
        for name, ids in splits.items()
    }
    split_payload.update(
        {
            "fingerprint": split_fingerprint(splits, seed=seed, dataset=spec.name),
            "grouping": grouping_audit,
            "group_counts": {name: len(values) for name, values in split_groups.items()},
            "group_overlap": {
                "train_val": len(set(split_groups["train"]) & set(split_groups["val"])),
                "train_test": len(set(split_groups["train"]) & set(split_groups["test"])),
                "val_test": len(set(split_groups["val"]) & set(split_groups["test"])),
            },
            "encoding_fit_split": "source_train",
        }
    )
    (output / "split_manifest.json").write_text(
        json.dumps(split_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    manifest = raw_manifest
    manifest["source_fingerprint"] = source_manifest["fingerprint"]
    manifest["discovered_session_count"] = len(discovered_sessions)
    manifest["excluded_short_sessions"] = excluded_short
    manifest["cache_contract"] = cache_contract
    manifest["grouping"] = grouping_audit
    if budget_manifest is not None:
        manifest["window_budget"] = budget_manifest
    manifest["encoding_fit_split"] = "source_train"
    for row in manifest["sessions"]:
        row.update(grouping[str(row["session_id"])])
    manifest["fingerprint"] = hashlib.sha256(
        json.dumps(manifest["sessions"], sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    (output / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    stats = {
        "numeric_mean": np.asarray(source_artifacts["numeric_mean"], dtype=float),
        "numeric_std": np.asarray(source_artifacts["numeric_std"], dtype=float),
        "time_mean": np.asarray(source_artifacts["time_mean"], dtype=float),
        "time_std": np.asarray(source_artifacts["time_std"], dtype=float),
        "byte_mean": np.asarray(source_artifacts["byte_mean"], dtype=float),
        "byte_std": np.asarray(source_artifacts["byte_std"], dtype=float),
    }
    vocab = {str(key): int(value) for key, value in dict(source_artifacts["domain_vocab"]).items()}
    payloads: dict[str, dict[str, np.ndarray]] = {}
    split_counts: dict[str, int] = {}
    for split_name, ids in splits.items():
        payload = _encode_sessions(
            [by_id[item] for item in ids],
            config,
            stats,
            vocab,
            grouping,
            window_quotas=(quotas_by_split or {}).get(split_name),
        )
        payloads[split_name] = payload
        split_counts[split_name] = int(len(payload["labels"]))
    scm_artifacts = _scm_artifacts_from_manifest(source_scm_manifest)
    for payload in payloads.values():
        _apply_frozen_scm(payload, scm_artifacts)
    for split_name, payload in payloads.items():
        np.savez_compressed(output / f"{split_name}.npz", **payload)

    artifacts = dict(source_artifacts)
    artifacts.update(
        {
            "split_counts": split_counts,
            "transfer_target": spec.name,
            "encoding_fit_split": "source_train",
            "source_scm_fingerprint": scm_artifacts.fingerprint,
        }
    )
    scm_manifest = dict(source_scm_manifest)
    scm_manifest.update(
        {
            "fit_split": "source_train",
            "applied_dataset": spec.name,
            "target_labels_used_for_fit": False,
        }
    )
    (output / "artifacts.json").write_text(
        json.dumps(artifacts, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output / "scm_manifest.json").write_text(
        json.dumps(scm_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    ready.write_text("prepared\n", encoding="utf-8")
    return PreparedDataset(output, manifest, split_payload, artifacts, scm_manifest)


def prepare_dataset(
    spec: DatasetSpec,
    data_root: str | Path,
    output_dir: str | Path,
    config: DataConfig,
    *,
    seed: int,
    force: bool = False,
) -> PreparedDataset:
    output = Path(output_dir)
    ready = output / "PREPARED"
    discovered_sessions = _discover_protocol_sessions(spec, data_root, config)
    source_manifest = dataset_manifest(
        spec,
        discovered_sessions,
        data_root,
        include_content_hash=not config.allow_proxy_grouping,
    )
    cache_contract = _cache_contract(
        spec,
        minimum_sessions=config.minimum_sessions,
        window_budget_mode=config.window_budget_mode,
        fixed_split_manifest=config.fixed_split_manifest,
        data_root=data_root,
    )
    if ready.exists() and not force:
        cached = _load_current_cache(
            output,
            source_fingerprint=str(source_manifest["fingerprint"]),
            cache_contract=cache_contract,
        )
        if cached is not None:
            return cached
    if ready.exists():
        ready.unlink()
    output.mkdir(parents=True, exist_ok=True)
    sessions, excluded_short, candidate_counts = _filter_window_eligible_sessions(
        discovered_sessions, config
    )
    _validate_session_count(sessions, config)
    raw_manifest = dataset_manifest(
        spec, sessions, data_root, include_content_hash=not config.allow_proxy_grouping
    )
    grouping, grouping_audit = resolve_grouping_metadata(sessions, data_root, config)
    fixed_split_audit = None
    if config.fixed_split_manifest:
        fixed_path = _resolve_optional_manifest(config.fixed_split_manifest, data_root)
        splits, fixed_split_audit = load_fixed_session_splits(fixed_path, sessions, grouping)
    else:
        splits = stratified_group_split(
            [item.session_id for item in sessions],
            [item.label for item in sessions],
            group_ids=[grouping[item.session_id]["group_id"] for item in sessions],
            balance_attributes={
                "terminal": [grouping[item.session_id]["terminal"] for item in sessions],
                "operator": [grouping[item.session_id]["operator"] for item in sessions],
                "collection_day": [
                    grouping[item.session_id]["collection_day"] for item in sessions
                ],
            },
            seed=seed,
            train_ratio=config.train_ratio,
            val_ratio=config.val_ratio,
            test_ratio=config.test_ratio,
        )
    by_id = {item.session_id: item for item in sessions}
    _log(
        f"dataset={spec.name} discovered_sessions={len(discovered_sessions)} "
        f"eligible_sessions={len(sessions)} excluded_short={len(excluded_short)} "
        f"data_root={Path(data_root).resolve()}"
    )
    quotas_by_split, budget_manifest = _build_window_budget(
        spec, splits, by_id, candidate_counts, config, seed=seed
    )
    manifest = raw_manifest
    manifest["source_fingerprint"] = source_manifest["fingerprint"]
    manifest["discovered_session_count"] = len(discovered_sessions)
    manifest["excluded_short_sessions"] = excluded_short
    manifest["cache_contract"] = cache_contract
    manifest["grouping"] = grouping_audit
    if budget_manifest is not None:
        manifest["window_budget"] = budget_manifest
    for row in manifest["sessions"]:
        row.update(grouping[str(row["session_id"])])
    manifest["fingerprint"] = hashlib.sha256(
        json.dumps(manifest["sessions"], sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    service_rules = parse_service_group_rules(config.service_group_rules)
    serialized_service_rules = {
        group: list(patterns) for group, patterns in service_rules.items()
    }
    manifest["scm_service_group_rules"] = serialized_service_rules
    split_payload = write_split_manifest(output / "split_manifest.json", splits, seed=seed, dataset=spec.name)
    split_groups = {
        name: sorted({grouping[session_id]["group_id"] for session_id in ids})
        for name, ids in splits.items()
    }
    split_payload["grouping"] = grouping_audit
    split_payload["group_counts"] = {name: len(values) for name, values in split_groups.items()}
    split_payload["group_overlap"] = {
        "train_val": len(set(split_groups["train"]) & set(split_groups["val"])),
        "train_test": len(set(split_groups["train"]) & set(split_groups["test"])),
        "val_test": len(set(split_groups["val"]) & set(split_groups["test"])),
    }
    split_payload["fingerprint"] = split_fingerprint(splits, seed=seed, dataset=spec.name)
    if fixed_split_audit is not None:
        split_payload["fixed_split"] = fixed_split_audit
    if budget_manifest is not None:
        split_payload["window_budget_fingerprint"] = budget_manifest["fingerprint"]
    (output / "split_manifest.json").write_text(
        json.dumps(split_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    train_sessions = [by_id[item] for item in splits["train"]]
    _log(
        f"split sessions train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}"
    )
    stats, vocab = _fit_training_statistics(train_sessions, config)
    artifacts = {
        "numeric_cols": list(config.numeric_cols),
        "domain_vocab": vocab,
        "numeric_mean": stats["numeric_mean"].tolist(),
        "numeric_std": stats["numeric_std"].tolist(),
        "time_mean": stats["time_mean"].tolist(),
        "time_std": stats["time_std"].tolist(),
        "byte_mean": stats["byte_mean"].tolist(),
        "byte_std": stats["byte_std"].tolist(),
        "encoder_representation": "flow_events_v2",
        "window_seconds": config.window_seconds,
        "causal_context_seconds": config.causal_context_seconds,
        "stride_seconds": config.stride_seconds,
        "max_windows_per_session": config.max_windows_per_session,
        "window_budget_mode": config.window_budget_mode,
        "scm_service_group_rules": serialized_service_rules,
    }
    split_counts = {}
    payloads: dict[str, dict[str, np.ndarray]] = {}
    for split_name in ("train", "val", "test"):
        ids = splits[split_name]
        _log(f"encoding split={split_name} sessions={len(ids)}")
        payload = _encode_sessions(
            [by_id[item] for item in ids],
            config,
            stats,
            vocab,
            grouping,
            window_quotas=(quotas_by_split or {}).get(split_name),
        )
        payloads[split_name] = payload
        split_counts[split_name] = int(len(payload["labels"]))
    scm_manifest = _fit_scm_payloads(
        payloads,
        folds=config.scm_folds,
        n_estimators=config.scm_trees,
        max_depth=config.scm_depth,
        epsilon=config.variance_epsilon,
        seed=seed,
        service_rules=service_rules,
    )
    for split_name, payload in payloads.items():
        np.savez_compressed(output / f"{split_name}.npz", **payload)
    artifacts["split_counts"] = split_counts
    artifacts["scm_fingerprint"] = scm_manifest["fingerprint"]
    (output / "artifacts.json").write_text(json.dumps(artifacts, indent=2, ensure_ascii=False), encoding="utf-8")
    (output / "scm_manifest.json").write_text(
        json.dumps(scm_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    ready.write_text("prepared\n", encoding="utf-8")
    return PreparedDataset(output, manifest, split_payload, artifacts, scm_manifest)


def _validate_session_count(sessions: Sequence[SessionSource], config: DataConfig) -> None:
    if config.minimum_sessions and len(sessions) < config.minimum_sessions:
        raise ValueError(
            f"Configuration requires at least {config.minimum_sessions} execution sessions; "
            f"discovered {len(sessions)}"
        )


def _fit_training_statistics(sessions: Sequence[SessionSource], config: DataConfig):
    numeric_acc = _Moments(len(config.numeric_cols))
    time_acc = _Moments(1)
    byte_acc = _Moments(2)
    domains = {UNK_DOMAIN}
    for index, (source, frame) in enumerate(_iter_session_frames(sessions, config), start=1):
        _log_progress("fitting statistics", index, len(sessions), source.session_id)
        domain_types = (
            frame[config.domain_col]
            .fillna(UNK_DOMAIN)
            .astype(str)
            .map(lambda value: _classify_domain(value, config))
        )
        frame = frame.loc[domain_types.isin((1, 2))]
        if frame.empty:
            continue
        if len(frame) > config.stats_rows_per_session:
            indices = np.linspace(0, len(frame) - 1, config.stats_rows_per_session, dtype=int)
            frame = frame.iloc[indices]
        numeric = frame.loc[:, list(config.numeric_cols)].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(float)
        numeric_acc.update(numeric)
        times = _seconds(frame[config.time_col])
        time_acc.update((times - times.min()).reshape(-1, 1))
        byte_acc.update(np.log1p(np.clip(_two_bytes(numeric), 0.0, None)))
        domains.update(frame[config.domain_col].fillna(UNK_DOMAIN).astype(str))
    vocab = {UNK_DOMAIN: 0}
    for domain in sorted(domains):
        if domain != UNK_DOMAIN:
            vocab[domain] = len(vocab)
    return {
        "numeric_mean": numeric_acc.mean,
        "numeric_std": numeric_acc.std,
        "time_mean": time_acc.mean,
        "time_std": time_acc.std,
        "byte_mean": byte_acc.mean,
        "byte_std": byte_acc.std,
    }, vocab


_ENCODED_PAYLOAD_KEYS = (
    "numeric", "domain_ids", "time_deltas", "byte_features", "raw_numeric",
    "raw_time_deltas", "raw_byte_features", "domain_types", "labels",
    "causal_domain_ids", "causal_time_deltas", "causal_byte_features",
    "causal_raw_time_deltas", "causal_raw_byte_features",
    "causal_domain_types", "causal_valid_mask",
    "terminal_ids", "start_times", "payload_hex", "service_group_ids",
    "active_flow_count", "causal_q_raw", "causal_p_raw",
    "scm_q_down_raw", "scm_p_up_raw",
    "scm_q_count_raw", "scm_p_count_raw", "group_ids",
    "physical_terminal_ids", "execution_runs", "dataset_sources",
    "collection_days",
)

ENCODER_EVENT_KEYS = (
    "numeric",
    "raw_numeric",
    "domain_ids",
    "time_deltas",
    "raw_time_deltas",
    "byte_features",
    "raw_byte_features",
    "domain_types",
)


def _empty_encoded_payload() -> dict[str, list]:
    return {key: [] for key in _ENCODED_PAYLOAD_KEYS}


def _bounded_batches(items: Iterable, batch_size: int):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    iterator = iter(items)
    while batch := list(islice(iterator, batch_size)):
        yield batch


def _encode_session_payload(
    source,
    frame,
    config,
    stats,
    vocab,
    grouping,
    service_rules,
    max_windows=None,
):
    payload = _empty_encoded_payload()
    window_limit = (
        config.max_windows_per_session if max_windows is None else int(max_windows)
    )
    if window_limit < 1:
        return payload
    windows = build_time_windows(
        frame,
        terminal_col=config.terminal_col,
        time_col=config.time_col,
        domain_col=config.domain_col,
        numeric_cols=config.numeric_cols,
        label_col=config.label_col,
        window_seconds=config.window_seconds,
        stride_seconds=config.stride_seconds,
        micro_interval_seconds=config.micro_interval_seconds,
        causal_context_seconds=config.causal_context_seconds,
        max_windows=window_limit,
        domain_classifier=lambda value: _classify_domain(value, config),
        service_rules=service_rules,
    )
    for window in windows:
        values = window.frame.loc[:, list(config.numeric_cols)].to_numpy(float)
        payload["raw_numeric"].append(values.astype(np.float32))
        payload["numeric"].append(
            ((values - stats["numeric_mean"]) / stats["numeric_std"]).astype(np.float32)
        )
        domains = window.frame[config.domain_col].fillna(UNK_DOMAIN).astype(str)
        payload["domain_ids"].append(
            np.asarray([vocab.get(value, 0) for value in domains], dtype=np.int64)
        )
        times = _seconds(window.frame[config.time_col]).reshape(-1, 1)
        payload["raw_time_deltas"].append(times.astype(np.float32))
        payload["time_deltas"].append(times.astype(np.float32))
        raw_bytes = np.clip(_two_bytes(values), 0.0, None)
        payload["raw_byte_features"].append(raw_bytes.astype(np.float32))
        bytes_ = np.log1p(raw_bytes)
        payload["byte_features"].append(bytes_.astype(np.float32))
        payload["domain_types"].append(
            np.asarray([_classify_domain(value, config) for value in domains], dtype=np.int64)
        )

        causal_frame = window.causal_frame
        causal_values = causal_frame.loc[:, list(config.numeric_cols)].to_numpy(float)
        causal_domains = causal_frame[config.domain_col].fillna(UNK_DOMAIN).astype(str)
        payload["causal_domain_ids"].append(
            np.asarray([vocab.get(value, 0) for value in causal_domains], dtype=np.int64)
        )
        causal_times = _zero_based(
            _seconds(causal_frame[config.time_col])
        ).reshape(-1, 1)
        payload["causal_raw_time_deltas"].append(causal_times.astype(np.float32))
        payload["causal_time_deltas"].append(
            ((causal_times - stats["time_mean"]) / stats["time_std"]).astype(np.float32)
        )
        causal_raw_bytes = np.clip(_two_bytes(causal_values), 0.0, None)
        payload["causal_raw_byte_features"].append(
            causal_raw_bytes.astype(np.float32)
        )
        payload["causal_byte_features"].append(
            (
                (np.log1p(causal_raw_bytes) - stats["byte_mean"])
                / stats["byte_std"]
            ).astype(np.float32)
        )
        payload["causal_domain_types"].append(
            np.asarray(
                [_classify_domain(value, config) for value in causal_domains],
                dtype=np.int64,
            )
        )
        payload["causal_valid_mask"].append(float(window.causal_valid))
        payload["service_group_ids"].append(
            causal_frame["service_group_id"].to_numpy(dtype=np.int64)
        )
        payload["active_flow_count"].append(
            causal_frame["active_flow_count"].to_numpy(dtype=np.float32)
        )
        payload["causal_q_raw"].append(
            causal_frame["causal_q"].to_numpy(dtype=np.float32)
        )
        payload["causal_p_raw"].append(
            causal_frame["causal_p"].to_numpy(dtype=np.float32)
        )
        payload["scm_q_down_raw"].append(
            causal_frame["scm_q_down"].to_numpy(dtype=np.float32)
        )
        payload["scm_p_up_raw"].append(
            causal_frame["scm_p_up"].to_numpy(dtype=np.float32)
        )
        payload["scm_q_count_raw"].append(
            causal_frame["scm_q_count"].to_numpy(dtype=np.float32)
        )
        payload["scm_p_count_raw"].append(
            causal_frame["scm_p_count"].to_numpy(dtype=np.float32)
        )
        payload["labels"].append(float(source.label))
        payload["terminal_ids"].append(source.session_id)
        group = grouping[source.session_id]
        payload["group_ids"].append(group["group_id"])
        payload["physical_terminal_ids"].append(group["terminal"])
        payload["execution_runs"].append(group["execution_run"])
        payload["dataset_sources"].append(source.source_name or source.path.parent.name)
        payload["collection_days"].append(group["collection_day"])
        payload["start_times"].append(str(window.start_time))
        payload["payload_hex"].append(
            _payload_for_window(
                frame,
                time_col=config.time_col,
                payload_col=config.payload_hex_col if config.load_payload_hex else None,
                start_time=float(window.start_time),
                window_seconds=config.window_seconds,
            )
        )
    return payload


def _merge_encoded_payload(destination: dict[str, list], source: dict[str, list]) -> None:
    for key in _ENCODED_PAYLOAD_KEYS:
        destination[key].extend(source[key])


def _encode_sessions(
    sessions,
    config,
    stats,
    vocab,
    grouping,
    *,
    require_binary=True,
    window_quotas=None,
):
    payload = _empty_encoded_payload()
    service_rules = parse_service_group_rules(config.service_group_rules)
    workers = int(config.preprocessing_workers)
    frames = _iter_session_frames(sessions, config)
    _log(f"encoding sessions={len(sessions)} workers={workers}")

    if workers == 1:
        for index, (source, frame) in enumerate(frames, start=1):
            encoded = _encode_session_payload(
                source,
                frame,
                config,
                stats,
                vocab,
                grouping,
                service_rules,
                None if window_quotas is None else window_quotas[source.session_id],
            )
            _merge_encoded_payload(payload, encoded)
            _log_progress("encoding windows", index, len(sessions), source.session_id)
    else:
        merged = 0
        with ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="data-encode",
        ) as executor:
            for batch in _bounded_batches(frames, workers * 2):
                futures = [
                    executor.submit(
                        _encode_session_payload,
                        source,
                        frame,
                        config,
                        stats,
                        vocab,
                        grouping,
                        service_rules,
                        None if window_quotas is None else window_quotas[source.session_id],
                    )
                    for source, frame in batch
                ]
                for (source, _), future in zip(batch, futures):
                    try:
                        encoded = future.result()
                    except Exception as exc:
                        for pending in futures:
                            pending.cancel()
                        raise RuntimeError(
                            f"Failed to encode session {source.session_id}: {exc}"
                        ) from exc
                    _merge_encoded_payload(payload, encoded)
                    merged += 1
                    _log_progress(
                        "encoding windows", merged, len(sessions), source.session_id
                    )
    if not payload["numeric"]:
        raise ValueError("No time windows were produced; verify timestamps and window_seconds")
    if require_binary and len(set(payload["labels"])) < 2:
        raise ValueError("A processed split has only one class after window construction")
    event_lengths = np.asarray(
        [len(values) for values in payload["domain_ids"]], dtype=np.int64
    )
    event_offsets = np.concatenate(
        [np.zeros(1, dtype=np.int64), np.cumsum(event_lengths, dtype=np.int64)]
    )
    encoded_events = {
        key: np.concatenate(payload[key], axis=0)
        for key in ENCODER_EVENT_KEYS
    }
    return {
        **encoded_events,
        "event_offsets": event_offsets,
        "causal_domain_ids": np.stack(payload["causal_domain_ids"]),
        "causal_time_deltas": np.stack(payload["causal_time_deltas"]),
        "causal_raw_time_deltas": np.stack(payload["causal_raw_time_deltas"]),
        "causal_byte_features": np.stack(payload["causal_byte_features"]),
        "causal_raw_byte_features": np.stack(payload["causal_raw_byte_features"]),
        "causal_domain_types": np.stack(payload["causal_domain_types"]),
        "causal_valid_mask": np.asarray(payload["causal_valid_mask"], dtype=np.float32),
        "service_group_ids": np.stack(payload["service_group_ids"]),
        "active_flow_count": np.stack(payload["active_flow_count"]),
        "causal_q_raw": np.stack(payload["causal_q_raw"]),
        "causal_p_raw": np.stack(payload["causal_p_raw"]),
        "scm_q_down_raw": np.stack(payload["scm_q_down_raw"]),
        "scm_p_up_raw": np.stack(payload["scm_p_up_raw"]),
        "scm_q_count_raw": np.stack(payload["scm_q_count_raw"]),
        "scm_p_count_raw": np.stack(payload["scm_p_count_raw"]),
        "labels": np.asarray(payload["labels"], dtype=np.float32),
        "terminal_ids": np.asarray(payload["terminal_ids"]),
        "group_ids": np.asarray(payload["group_ids"]),
        "physical_terminal_ids": np.asarray(payload["physical_terminal_ids"]),
        "execution_runs": np.asarray(payload["execution_runs"]),
        "dataset_sources": np.asarray(payload["dataset_sources"]),
        "collection_days": np.asarray(payload["collection_days"]),
        "start_times": np.asarray(payload["start_times"]),
        "payload_hex": np.asarray(payload["payload_hex"]),
    }


def resolve_grouping_metadata(
    sessions: Sequence[SessionSource],
    data_root: str | Path,
    config: DataConfig,
) -> tuple[dict[str, dict[str, str]], dict[str, object]]:
    configured = config.grouping_manifest
    if not configured:
        metadata = {
            item.session_id: {
                "group_id": item.session_id,
                "terminal": "legacy",
                "operator": "legacy",
                "execution_run": "legacy",
                "session": item.session_id,
                "collection_day": "",
            }
            for item in sessions
        }
        return metadata, {
            "mode": "legacy_session",
            "manifest_verified": False,
            "manifest": None,
            "groups": len(metadata),
        }
    manifest_path = _resolve_optional_manifest(configured, data_root) if configured else None
    if manifest_path is None or not manifest_path.exists():
        if not config.allow_proxy_grouping:
            detail = configured or "[data].grouping_manifest"
            raise FileNotFoundError(f"grouping manifest not found: {detail}")
        # This inferred fallback is for temporary pipeline checks.
        metadata = {
            item.session_id: {
                "group_id": item.parent_session_id or item.session_id,
                "terminal": item.parent_session_id or "proxy",
                "operator": "proxy",
                "execution_run": "proxy",
                "session": item.session_id,
                "collection_day": "",
            }
            for item in sessions
        }
        return metadata, {
            "mode": "session_proxy",
            "manifest_verified": False,
            "manifest": str(manifest_path) if manifest_path is not None else None,
            "groups": len({value["group_id"] for value in metadata.values()}),
        }

    frame = pd.read_csv(manifest_path, dtype=str).fillna("")
    required = {
        "session_id",
        "terminal",
        "operator",
        "execution_run",
        "session",
        "collection_day",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Grouping manifest missing columns: {missing}")
    if frame["session_id"].duplicated().any():
        raise ValueError("Grouping manifest contains duplicate session_id rows")
    indexed = frame.set_index("session_id")
    expected = {item.session_id for item in sessions}
    absent = sorted(expected - set(indexed.index.astype(str)))
    if absent:
        raise ValueError(f"Grouping manifest is missing {len(absent)} discovered sessions")
    metadata: dict[str, dict[str, str]] = {}
    for session_id in sorted(expected):
        row = indexed.loc[session_id]
        values = {
            "terminal": str(row["terminal"]).strip(),
            "operator": str(row["operator"]).strip(),
            "execution_run": str(row["execution_run"]).strip(),
            "session": str(row["session"]).strip(),
            "collection_day": str(row["collection_day"]).strip(),
        }
        if not all(values.values()):
            raise ValueError(f"Grouping manifest has empty joint-key fields for {session_id}")
        try:
            pd.Timestamp(values["collection_day"])
        except ValueError as exc:
            raise ValueError(f"Invalid collection_day for {session_id}: {values['collection_day']}") from exc
        values["group_id"] = canonical_group_id(
            values["terminal"], values["execution_run"], values["session"], values["collection_day"]
        )
        metadata[session_id] = values
    return metadata, {
        "mode": "joint_manifest",
        "manifest_verified": True,
        "manifest": str(manifest_path.resolve()),
        "groups": len({value["group_id"] for value in metadata.values()}),
        "fingerprint": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    }


def _resolve_optional_manifest(configured: str, data_root: str | Path) -> Path:
    path = Path(configured).expanduser()
    if path.is_absolute():
        return path
    if path.exists():
        return path
    return Path(data_root) / path


def _fit_scm_payloads(
    payloads: dict[str, dict[str, np.ndarray]],
    *,
    folds: int,
    n_estimators: int,
    max_depth: int,
    epsilon: float,
    seed: int,
    service_rules=None,
) -> dict[str, object]:
    train = payloads["train"]
    valid = np.asarray(
        train.get("causal_valid_mask", np.ones(len(train["terminal_ids"]))),
        dtype=bool,
    )
    if valid.shape != (len(train["terminal_ids"]),):
        raise ValueError("causal_valid_mask must contain one value per window")
    if not valid.any():
        raise ValueError("SCM fitting requires at least one complete causal context")
    normalization = fit_scm_normalization(
        train["causal_q_raw"][valid],
        train["causal_p_raw"][valid],
        train["scm_q_down_raw"][valid],
        train["scm_p_up_raw"][valid],
    )
    channels = {
        name: _scm_channels(payload, normalization)
        for name, payload in payloads.items()
    }
    fit_channels = _subset_scm_channels(channels["train"], valid)
    fit_sessions = train["terminal_ids"][valid]
    train_tau, train_q_residual, train_p_residual, artifacts = fit_grouped_scm_with_residuals(
        fit_channels,
        fit_sessions.astype(str).tolist(),
        folds=folds,
        n_estimators=n_estimators,
        max_depth=max_depth,
        epsilon=epsilon,
        seed=seed,
        normalization=normalization,
    )
    all_train_tau, all_train_q_residual, all_train_p_residual = (
        apply_scm_model_with_residuals(channels["train"], artifacts)
    )
    all_train_tau[valid] = train_tau
    all_train_q_residual[valid] = train_q_residual
    all_train_p_residual[valid] = train_p_residual
    for split_name, payload in payloads.items():
        current = channels[split_name]
        payload["scm_q"] = current.q_down.astype(np.float32)
        payload["scm_p"] = current.p_up_next.astype(np.float32)
        payload["scm_context"] = current.context.astype(np.float32)
        if split_name == "train":
            payload["scm_features"] = all_train_tau
            payload["scm_q_residual"] = all_train_q_residual
            payload["scm_p_residual"] = all_train_p_residual
        else:
            tau, q_residual, p_residual = apply_scm_model_with_residuals(current, artifacts)
            payload["scm_features"] = tau
            payload["scm_q_residual"] = q_residual
            payload["scm_p_residual"] = p_residual
        _apply_gct_te(payload, normalization, epsilon=epsilon)
    manifest = artifacts.to_manifest()
    serialized_service_rules = {
        group: list(patterns)
        for group, patterns in (service_rules or parse_service_group_rules(())).items()
    }
    nuisance_fingerprint = manifest["fingerprint"]
    manifest["nuisance_fingerprint"] = nuisance_fingerprint
    manifest["service_group_rules"] = serialized_service_rules
    manifest["fingerprint"] = hashlib.sha256(
        json.dumps(
            {
                "nuisance_fingerprint": nuisance_fingerprint,
                "service_group_rules": serialized_service_rules,
            },
            sort_keys=True,
            ensure_ascii=True,
        ).encode("utf-8")
    ).hexdigest()
    manifest.update(
        {
            "fit_split": "train",
            "fit_windows": int(valid.sum()),
            "fit_sessions": int(len(set(fit_sessions.astype(str).tolist()))),
            "incomplete_windows_excluded": int((~valid).sum()),
            "gct_lags": list(GCT_LAGS),
            "te_history": TE_HISTORY,
            "te_neighbors": TE_NEIGHBORS,
            "te_surrogates": TE_SURROGATES,
        }
    )
    return manifest


def _standardized_causal_series(
    payload: dict[str, np.ndarray],
    normalization: dict[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    q = (
        np.log1p(np.clip(payload["causal_q_raw"], 0.0, None))
        - normalization["q_mean"]
    ) / (normalization["q_std"] + SCM_NORMALIZATION_EPSILON)
    p = (
        np.log1p(np.clip(payload["causal_p_raw"], 0.0, None))
        - normalization["p_mean"]
    ) / (normalization["p_std"] + SCM_NORMALIZATION_EPSILON)
    return q, p


def _apply_gct_te(
    payload: dict[str, np.ndarray],
    normalization: dict[str, float],
    *,
    epsilon: float,
) -> None:
    q_series, p_series = _standardized_causal_series(payload, normalization)
    payload["gct_features"] = granger_descriptors(
        q_series, p_series, lags=GCT_LAGS, epsilon=epsilon
    )
    payload["te_features"] = transfer_entropy_descriptor(
        q_series,
        p_series,
        history=TE_HISTORY,
        neighbors=TE_NEIGHBORS,
        surrogates=TE_SURROGATES,
        epsilon=epsilon,
    )


def _subset_scm_channels(channels: SCMChannels, mask: np.ndarray) -> SCMChannels:
    selected = np.asarray(mask, dtype=bool)
    return SCMChannels(
        q_down=channels.q_down[selected],
        p_up_next=channels.p_up_next[selected],
        context=channels.context[selected],
    )


def _scm_artifacts_from_manifest(manifest: dict[str, object]) -> SCMArtifacts:
    fingerprint = str(manifest.get("nuisance_fingerprint") or manifest.get("fingerprint") or "")
    if not fingerprint:
        raise ValueError("Source SCM manifest is missing its nuisance fingerprint")
    folds = tuple(
        {
            "fit_sessions": tuple(str(value) for value in row.get("fit_sessions", ())),
            "predict_sessions": tuple(str(value) for value in row.get("predict_sessions", ())),
        }
        for row in manifest.get("fold_sessions", ())
    )
    return SCMArtifacts(
        q_model=GradientBoostedModel.from_dict(manifest["q_model"]),
        p_model=GradientBoostedModel.from_dict(manifest["p_model"]),
        epsilon=float(manifest["epsilon"]),
        context_dim=int(manifest["context_dim"]),
        n_estimators=int(manifest["n_estimators"]),
        max_depth=int(manifest["max_depth"]),
        fold_sessions=folds,
        fingerprint=fingerprint,
        delta=float(manifest.get("delta", 1e-6)),
        normalization={
            str(key): float(value)
            for key, value in dict(manifest.get("normalization", {})).items()
        },
    )


def _apply_frozen_scm(payload: dict[str, np.ndarray], artifacts: SCMArtifacts) -> None:
    channels = _scm_channels(payload, artifacts.normalization)
    tau, q_residual, p_residual = apply_scm_model_with_residuals(channels, artifacts)
    payload["scm_q"] = channels.q_down.astype(np.float32)
    payload["scm_p"] = channels.p_up_next.astype(np.float32)
    payload["scm_context"] = channels.context.astype(np.float32)
    payload["scm_features"] = tau
    payload["scm_q_residual"] = q_residual
    payload["scm_p_residual"] = p_residual
    _apply_gct_te(
        payload,
        artifacts.normalization or {},
        epsilon=artifacts.epsilon,
    )


def _scm_channels(
    payload: dict[str, np.ndarray],
    normalization: dict[str, float] | None = None,
):
    return build_aggregated_scm_channels(
        payload["causal_q_raw"],
        payload["causal_p_raw"],
        payload["scm_q_down_raw"],
        payload["scm_p_up_raw"],
        payload["scm_q_count_raw"],
        payload["scm_p_count_raw"],
        normalization=normalization,
    )


def _load_session(source: SessionSource, config: DataConfig) -> pd.DataFrame:
    return next(_iter_session_frames([source], config))[1]


def _iter_session_frames(sessions: Sequence[SessionSource], config: DataConfig):
    ordered = sorted(
        sessions,
        key=lambda item: (str(item.path), "" if item.raw_id is None else item.raw_id),
    )
    current_path: Path | None = None
    source_frame: pd.DataFrame | None = None
    id_groups = None
    for source in ordered:
        if current_path != source.path:
            current_path = source.path
            source_frame = _load_source_frame(
                source.path,
                config,
                include_id=any(
                    item.path == source.path and item.raw_id is not None for item in ordered
                ),
            )
            if "id" in source_frame:
                source_frame["_normalized_session_id"] = source_frame["id"].astype(str).map(
                    _normalize_id
                )
                id_groups = source_frame.groupby("_normalized_session_id", sort=False)
            else:
                id_groups = None
        assert source_frame is not None
        frame = source_frame
        if source.raw_id is not None:
            if id_groups is None or source.raw_id not in id_groups.groups:
                raise ValueError(f"CSV {source.path} has no rows for session id {source.raw_id}")
            frame = id_groups.get_group(source.raw_id)
        if source.episode_start_time is not None or source.episode_end_time is not None:
            if source.episode_start_time is None or source.episode_end_time is None:
                raise ValueError(f"Session {source.session_id} has incomplete episode boundaries")
            seconds = _seconds(frame[config.time_col])
            frame = frame.loc[
                (seconds >= source.episode_start_time)
                & (seconds <= source.episode_end_time)
            ]
        frame = frame.copy()
        frame[config.terminal_col] = source.session_id
        frame[config.label_col] = source.label
        frame[config.domain_col] = frame[config.domain_col].fillna(UNK_DOMAIN).astype(str)
        yield source, frame.sort_values(config.time_col)


def _filter_window_eligible_sessions(
    sessions: Sequence[SessionSource], config: DataConfig
) -> tuple[list[SessionSource], list[dict[str, object]], dict[str, int]]:
    eligible: list[SessionSource] = []
    excluded: list[dict[str, object]] = []
    candidate_counts: dict[str, int] = {}
    bins_per_window = config.window_seconds // config.micro_interval_seconds
    stride_bins = max(1, config.stride_seconds // config.micro_interval_seconds)
    for source, frame in _iter_session_frames(sessions, config):
        seconds = _seconds(frame[config.time_col])
        span_seconds = float(np.max(seconds) - np.min(seconds)) if len(seconds) else 0.0
        last_bin = int(np.floor(span_seconds / config.micro_interval_seconds))
        if last_bin >= bins_per_window - 1:
            eligible.append(source)
            last_start_bin = last_bin - bins_per_window + 1
            candidate_counts[source.session_id] = last_start_bin // stride_bins + 1
            continue
        excluded.append(
            {
                "session_id": source.session_id,
                "label": int(source.label),
                "rows": int(len(frame)),
                "span_seconds": span_seconds,
                "required_window_seconds": int(config.window_seconds),
                "reason": "shorter_than_one_complete_window",
            }
        )
    return eligible, excluded, candidate_counts


def _load_source_frame(path: Path, config: DataConfig, *, include_id: bool) -> pd.DataFrame:
    columns = [config.time_col, config.domain_col, *config.numeric_cols]
    if config.load_payload_hex and config.payload_hex_col:
        columns.append(config.payload_hex_col)
    if include_id:
        columns.append("id")
    available = pd.read_csv(path, nrows=0).columns
    usecols = [column for column in dict.fromkeys(columns) if column in available]
    missing = [column for column in [config.time_col, config.domain_col, *config.numeric_cols] if column not in usecols]
    if missing:
        raise ValueError(f"CSV {path} missing required columns: {missing}")
    if include_id and "id" not in usecols:
        raise ValueError(f"CSV {path} missing required file-column session ID: id")
    dtypes = {column: "string" for column in config.numeric_cols}
    dtypes[config.time_col] = "string"
    if include_id:
        dtypes["id"] = "string"
    try:
        frame = pd.read_csv(path, usecols=usecols, dtype=dtypes)
    except IndexError:
        _log(f"retrying CSV with low_memory=False file={path}")
        try:
            frame = pd.read_csv(
                path,
                usecols=usecols,
                dtype=dtypes,
                low_memory=False,
            )
        except (IndexError, ValueError) as exc:
            raise ValueError(f"Failed to load traffic CSV {path}: {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"Failed to load traffic CSV {path}: {exc}") from exc
    valid_time = _valid_time_mask(frame[config.time_col])
    invalid_time_rows = int((~valid_time).sum())
    if not valid_time.any():
        raise ValueError(f"CSV {path} contains no usable time values")
    if invalid_time_rows:
        _log(f"discarding invalid time rows file={path} rows={invalid_time_rows}")
    frame = frame.loc[valid_time].copy()
    frame[config.time_col] = _time_as_seconds(frame[config.time_col])
    frame.attrs["invalid_time_rows"] = invalid_time_rows
    for column in config.numeric_cols:
        frame[column] = (
            pd.to_numeric(frame[column], errors="coerce")
            .fillna(0.0)
            .astype(np.float64)
        )
    return frame


def _payload_for_window(
    frame: pd.DataFrame,
    *,
    time_col: str,
    payload_col: str | None,
    start_time: float,
    window_seconds: int,
    max_hex_chars: int = 4096,
) -> str:
    if not payload_col or payload_col not in frame.columns:
        return ""
    seconds = _seconds(frame[time_col])
    relative = seconds - float(np.min(seconds))
    mask = (relative >= start_time) & (relative < start_time + window_seconds)
    chunks: list[str] = []
    size = 0
    for value in frame.loc[mask, payload_col].fillna("").astype(str):
        chunk = "".join(re.findall(r"[0-9a-f]+", value.lower()))
        if not chunk:
            continue
        remaining = max_hex_chars - size
        if remaining <= 0:
            break
        chunks.append(chunk[:remaining])
        size += min(len(chunk), remaining)
    return "".join(chunks)


def _normalize_id(value: str) -> str:
    try:
        number = float(value)
        return str(int(number)) if number.is_integer() else str(value)
    except ValueError:
        return str(value).strip()


def _load_npz_mapping(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: np.array(data[key], copy=True) for key in data.files}


def _subset_payload(data: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    window_mask = np.asarray(mask, dtype=bool).reshape(-1)
    offsets = np.asarray(data["event_offsets"], dtype=np.int64)
    if len(offsets) != len(window_mask) + 1:
        raise ValueError("event_offsets must contain one boundary per window plus one")
    selected_windows = np.flatnonzero(window_mask)
    event_lengths = offsets[1:] - offsets[:-1]
    selected_lengths = event_lengths[selected_windows]
    selected_event_indices = [
        np.arange(offsets[index], offsets[index + 1], dtype=np.int64)
        for index in selected_windows
        if offsets[index] != offsets[index + 1]
    ]
    event_indices = (
        np.concatenate(selected_event_indices)
        if selected_event_indices
        else np.empty(0, dtype=np.int64)
    )
    result = {}
    for key, value in data.items():
        if key in ENCODER_EVENT_KEYS:
            result[key] = value[event_indices]
        elif key == "event_offsets":
            result[key] = np.concatenate(
                [
                    np.zeros(1, dtype=np.int64),
                    np.cumsum(selected_lengths, dtype=np.int64),
                ]
            )
        elif len(value) == len(window_mask):
            result[key] = value[window_mask]
        else:
            result[key] = value
    return result


def _concat_payload(
    left: dict[str, np.ndarray], right: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    common = set(left) & set(right)
    missing = sorted((set(left) | set(right)) - common)
    if missing:
        raise ValueError(f"External test payload schema mismatch: {missing}")
    left_offsets = np.asarray(left["event_offsets"], dtype=np.int64)
    right_offsets = np.asarray(right["event_offsets"], dtype=np.int64)
    result = {
        key: np.concatenate([left[key], right[key]], axis=0)
        for key in left
        if key != "event_offsets"
    }
    result["event_offsets"] = np.concatenate(
        [left_offsets, right_offsets[1:] + left_offsets[-1]]
    )
    return result


def _seconds(values: pd.Series) -> np.ndarray:
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.notna().all():
        return numeric.to_numpy(float)
    stamps = pd.to_datetime(values, errors="coerce", utc=True)
    if stamps.isna().any():
        raise ValueError("Invalid time values")
    return stamps.astype("int64").to_numpy(float) / 1_000_000_000.0


def _zero_based(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if not array.size:
        return np.array(array, copy=True)
    return np.array(array - float(array.flat[0]), copy=True)


def _two_bytes(numeric: np.ndarray) -> np.ndarray:
    if numeric.shape[1] >= 2:
        return numeric[:, :2]
    return np.pad(numeric, ((0, 0), (0, 2 - numeric.shape[1])))


class _Moments:
    def __init__(self, width: int) -> None:
        self.count = 0
        self.total = np.zeros(width, dtype=np.float64)
        self.total_sq = np.zeros(width, dtype=np.float64)

    def update(self, values: np.ndarray) -> None:
        if not len(values):
            return
        self.count += len(values)
        self.total += values.sum(axis=0)
        self.total_sq += np.square(values).sum(axis=0)

    @property
    def mean(self) -> np.ndarray:
        if not self.count:
            raise ValueError("Cannot fit statistics from an empty training split")
        return self.total / self.count

    @property
    def std(self) -> np.ndarray:
        variance = np.maximum(self.total_sq / self.count - np.square(self.mean), 0.0)
        return np.where(np.sqrt(variance) < 1e-8, 1.0, np.sqrt(variance))


def _log(message: str) -> None:
    print(f"[data] {message}", flush=True)


def _log_progress(stage: str, index: int, total: int, session_id: str) -> None:
    interval = 1 if total <= 20 else 50
    if index == 1 or index == total or index % interval == 0:
        _log(f"{stage} {index}/{total} session={session_id}")
