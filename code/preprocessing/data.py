from __future__ import annotations

import fnmatch
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DataConfig


UNK_DOMAIN = "<UNK>"
DOMAIN_TYPE_NAMES = ("background", "llm", "osn")
LLM_DOMAIN_HINTS = (
    "llm",
    "openai",
    "chatgpt",
    "anthropic",
    "claude",
    "gemini",
    "bard",
    "mistral",
    "perplexity",
)
OSN_DOMAIN_HINTS = (
    "osn",
    "twitter",
    "x.com",
    "facebook",
    "instagram",
    "tiktok",
    "reddit",
    "weibo",
    "threads",
    "social",
)


@dataclass(frozen=True)
class PreprocessArtifacts:
    output_dir: str
    numeric_cols: tuple[str, ...]
    domain_vocab: dict[str, int]
    domain_type_names: tuple[str, ...]
    numeric_mean: list[float]
    numeric_std: list[float]
    time_mean: list[float]
    time_std: list[float]
    byte_mean: list[float]
    byte_std: list[float]
    seq_len: int
    split_counts: dict[str, int]


def preprocess_csv(config: DataConfig, output_dir: str | Path) -> PreprocessArtifacts:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if config.positive_dirs or config.negative_dirs:
        return _preprocess_labelled_dirs(config, output)
    frame = load_traffic_frame(config)
    _validate_columns(frame, config)
    frame = _prepare_frame(frame, config)
    return _preprocess_frame(frame, config, output)


def _preprocess_labelled_dirs(config: DataConfig, output: Path) -> PreprocessArtifacts:
    sources = list(_iter_labelled_sources(config))
    if not sources:
        raise ValueError("No CSV files found in positive_dirs/negative_dirs")
    _validate_csv_header(sources[0][2], config)
    splits = _split_labelled_terminal_list(sources, config)
    _log_preprocess(
        f"found {len(sources)} user files "
        f"(train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])})"
    )
    train_terminals = set(splits["train"])
    train_frames = [_load_labelled_file(config, terminal_id, label, csv_path) for terminal_id, label, csv_path in sources if terminal_id in train_terminals]
    if not train_frames:
        raise ValueError("No training terminals available after split")
    train_frame = pd.concat(train_frames, ignore_index=True)
    mean, std = _fit_stats(train_frame, config.numeric_cols)
    time_mean, time_std, byte_mean, byte_std = _fit_event_stats(train_frame, config)
    vocab = _fit_domain_vocab(train_frame, config.domain_col)
    del train_frame, train_frames
    split_counts: dict[str, int] = {}
    for split, split_terminals in splits.items():
        allowed = set(split_terminals)
        split_frames = [_load_labelled_file(config, terminal_id, label, csv_path) for terminal_id, label, csv_path in sources if terminal_id in allowed]
        split_frame = pd.concat(split_frames, ignore_index=True) if split_frames else pd.DataFrame()
        del split_frames
        payload = _make_windows(
            split_frame,
            config,
            mean=mean,
            std=std,
            time_mean=time_mean,
            time_std=time_std,
            byte_mean=byte_mean,
            byte_std=byte_std,
            vocab=vocab,
        )
        np.savez_compressed(output / f"{split}.npz", **payload)
        split_counts[split] = int(payload["numeric"].shape[0])
        _log_preprocess(f"wrote {split}.npz windows={split_counts[split]}")
    artifacts = PreprocessArtifacts(
        output_dir=str(output),
        numeric_cols=config.numeric_cols,
        domain_vocab=vocab,
        domain_type_names=DOMAIN_TYPE_NAMES,
        numeric_mean=mean.tolist(),
        numeric_std=std.tolist(),
        time_mean=time_mean.tolist(),
        time_std=time_std.tolist(),
        byte_mean=byte_mean.tolist(),
        byte_std=byte_std.tolist(),
        seq_len=config.seq_len,
        split_counts=split_counts,
    )
    (output / "artifacts.json").write_text(json.dumps(asdict(artifacts), indent=2), encoding="utf-8")
    return artifacts


def _preprocess_frame(frame: pd.DataFrame, config: DataConfig, output: Path) -> PreprocessArtifacts:
    splits = _split_terminals(frame, config)
    train_rows = frame[frame[config.terminal_col].isin(splits["train"])]
    mean, std = _fit_stats(train_rows, config.numeric_cols)
    time_mean, time_std, byte_mean, byte_std = _fit_event_stats(train_rows, config)
    vocab = _fit_domain_vocab(train_rows, config.domain_col)
    split_counts = {}
    for split, terminals in splits.items():
        split_frame = frame[frame[config.terminal_col].isin(terminals)]
        payload = _make_windows(
            split_frame,
            config,
            mean=mean,
            std=std,
            time_mean=time_mean,
            time_std=time_std,
            byte_mean=byte_mean,
            byte_std=byte_std,
            vocab=vocab,
        )
        np.savez_compressed(output / f"{split}.npz", **payload)
        split_counts[split] = int(payload["numeric"].shape[0])
    artifacts = PreprocessArtifacts(
        output_dir=str(output),
        numeric_cols=config.numeric_cols,
        domain_vocab=vocab,
        domain_type_names=DOMAIN_TYPE_NAMES,
        numeric_mean=mean.tolist(),
        numeric_std=std.tolist(),
        time_mean=time_mean.tolist(),
        time_std=time_std.tolist(),
        byte_mean=byte_mean.tolist(),
        byte_std=byte_std.tolist(),
        seq_len=config.seq_len,
        split_counts=split_counts,
    )
    (output / "artifacts.json").write_text(json.dumps(asdict(artifacts), indent=2), encoding="utf-8")
    return artifacts


def load_npz_dataset(path: str | Path) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=False)
    return {key: data[key] for key in data.files}


def load_traffic_frame(config: DataConfig) -> pd.DataFrame:
    if config.positive_dirs or config.negative_dirs:
        frames = [_load_labelled_file(config, terminal_id, label, csv_path) for terminal_id, label, csv_path in _iter_labelled_sources(config)]
        if not frames:
            raise ValueError("No CSV files found in positive_dirs/negative_dirs")
        return pd.concat(frames, ignore_index=True)
    if not config.csv:
        raise ValueError("Either csv or positive_dirs/negative_dirs must be provided")
    csv_path = resolve_data_path(config.csv, config.data_root)
    return _read_traffic_csv(csv_path, config)


def _iter_labelled_sources(config: DataConfig):
    for label, dirs in ((1.0, config.positive_dirs), (0.0, config.negative_dirs)):
        for dir_path in dirs:
            root = resolve_data_path(dir_path, config.data_root)
            if not root.is_dir():
                raise FileNotFoundError(
                    "Traffic directory not found: "
                    f"{root} (cwd={Path.cwd()}, data_root={config.data_root or 'unset'}, configured={dir_path})"
                )
            csv_files = sorted(path for path in root.glob(config.csv_glob) if path.is_file())
            if not csv_files:
                raise FileNotFoundError(f"No CSV files matched {config.csv_glob!r} under {root}")
            for csv_path in csv_files:
                terminal_id = f"{root.name}__{csv_path.stem}"
                yield terminal_id, label, csv_path


def _load_labelled_file(config: DataConfig, terminal_id: str, label: float, csv_path: Path) -> pd.DataFrame:
    _log_preprocess(f"loading {csv_path.name} -> {terminal_id}")
    frame = _read_traffic_csv(csv_path, config, include_terminal=False)
    frame[config.terminal_col] = terminal_id
    frame[config.label_col] = label
    return _prepare_frame(frame, config)


def resolve_data_path(path: str, data_root: str | None) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    if data_root:
        return Path(data_root) / candidate
    return Path.cwd() / candidate


def _read_traffic_csv(path: Path, config: DataConfig, *, include_terminal: bool = True) -> pd.DataFrame:
    usecols = _csv_usecols(config, include_terminal=include_terminal)
    return pd.read_csv(path, usecols=usecols)


def _csv_usecols(config: DataConfig, *, include_terminal: bool = True) -> list[str]:
    cols: list[str] = []
    if include_terminal:
        cols.append(config.terminal_col)
    cols.extend([config.time_col, config.domain_col, config.label_col, *config.numeric_cols])
    if config.load_payload_hex and config.payload_hex_col:
        cols.append(config.payload_hex_col)
    return list(dict.fromkeys(cols))


def _prepare_frame(frame: pd.DataFrame, config: DataConfig) -> pd.DataFrame:
    prepared = frame.copy()
    prepared[config.label_col] = prepared[config.label_col].map(_parse_label)
    prepared[config.domain_col] = prepared[config.domain_col].fillna(UNK_DOMAIN).astype(str)
    return prepared.sort_values([config.terminal_col, config.time_col])


def _validate_csv_header(path: Path, config: DataConfig) -> None:
    header = pd.read_csv(path, nrows=0).columns.tolist()
    _validate_columns(pd.DataFrame(columns=header), config)


def _split_terminal_list(terminals: list[str], config: DataConfig) -> dict[str, list[str]]:
    unique = sorted(dict.fromkeys(terminals))
    rng = random.Random(config.seed)
    rng.shuffle(unique)
    total = len(unique)
    if total == 0:
        raise ValueError("No terminals found")
    if total < 3:
        raise ValueError(
            f"At least 3 terminals are required for disjoint train/val/test splits; found {total}"
        )
    train_count = min(total - 2, max(1, int(total * config.train_ratio)))
    remaining = total - train_count
    val_count = min(remaining - 1, max(1, int(total * config.val_ratio)))
    return {
        "train": unique[:train_count],
        "val": unique[train_count : train_count + val_count],
        "test": unique[train_count + val_count :],
    }


def _split_labelled_terminal_list(sources: list[tuple[str, float, Path]], config: DataConfig) -> dict[str, list[str]]:
    grouped: dict[float, list[str]] = {}
    for terminal_id, label, _ in sources:
        grouped.setdefault(float(label), []).append(terminal_id)
    splits = {"train": [], "val": [], "test": []}
    for label in sorted(grouped):
        class_splits = _split_terminal_list(grouped[label], config)
        for split in splits:
            splits[split].extend(class_splits[split])
    return splits


def _log_preprocess(message: str) -> None:
    print(f"[preprocess] {message}", flush=True)


def _validate_columns(frame: pd.DataFrame, config: DataConfig) -> None:
    required = [config.time_col, config.domain_col, config.label_col, *config.numeric_cols]
    if config.load_payload_hex and config.payload_hex_col:
        required.append(config.payload_hex_col)
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")


def _split_terminals(frame: pd.DataFrame, config: DataConfig) -> dict[str, list[str]]:
    if config.split_by != "terminal":
        raise ValueError("Only split_by='terminal' is supported for leakage-safe experiments.")
    terminals = sorted(frame[config.terminal_col].astype(str).unique().tolist())
    rng = random.Random(config.seed)
    rng.shuffle(terminals)
    total = len(terminals)
    if total == 0:
        raise ValueError("No terminals found")
    train_end = max(1, int(total * config.train_ratio))
    val_end = min(total, max(train_end + 1, int(total * (config.train_ratio + config.val_ratio)))) if total > 2 else total
    return {
        "train": terminals[:train_end],
        "val": terminals[train_end:val_end] or terminals[:1],
        "test": terminals[val_end:] or terminals[-1:],
    }


def _fit_stats(frame: pd.DataFrame, numeric_cols: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    values = frame.loc[:, list(numeric_cols)].astype(float).to_numpy()
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return mean, std


def _fit_event_stats(frame: pd.DataFrame, config: DataConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    time_values: list[np.ndarray] = []
    byte_values: list[np.ndarray] = []
    for _, group in frame.groupby(config.terminal_col, sort=True):
        group = group.sort_values(config.time_col)
        times = _time_vector(group[config.time_col])
        if times.size:
            time_values.append((times - times[0]).reshape(-1, 1))
        byte_values.append(_byte_matrix(group, config))
    time_matrix = np.concatenate(time_values, axis=0) if time_values else np.zeros((1, 1), dtype=np.float64)
    byte_matrix = np.concatenate(byte_values, axis=0) if byte_values else np.zeros((1, 2), dtype=np.float64)
    time_mean = time_matrix.mean(axis=0)
    time_std = np.where(time_matrix.std(axis=0) < 1e-8, 1.0, time_matrix.std(axis=0))
    byte_mean = byte_matrix.mean(axis=0)
    byte_std = np.where(byte_matrix.std(axis=0) < 1e-8, 1.0, byte_matrix.std(axis=0))
    return time_mean, time_std, byte_mean, byte_std


def _fit_domain_vocab(frame: pd.DataFrame, domain_col: str) -> dict[str, int]:
    domains = sorted(set(frame[domain_col].fillna(UNK_DOMAIN).astype(str).tolist()))
    vocab = {UNK_DOMAIN: 0}
    for domain in domains:
        if domain != UNK_DOMAIN:
            vocab[domain] = len(vocab)
    return vocab


def _make_windows(
    frame: pd.DataFrame,
    config: DataConfig,
    *,
    mean: np.ndarray,
    std: np.ndarray,
    time_mean: np.ndarray,
    time_std: np.ndarray,
    byte_mean: np.ndarray,
    byte_std: np.ndarray,
    vocab: dict[str, int],
) -> dict[str, np.ndarray]:
    numeric_windows: list[np.ndarray] = []
    raw_numeric_windows: list[np.ndarray] = []
    domain_windows: list[np.ndarray] = []
    time_windows: list[np.ndarray] = []
    raw_time_windows: list[np.ndarray] = []
    byte_windows: list[np.ndarray] = []
    domain_type_windows: list[np.ndarray] = []
    labels: list[float] = []
    terminal_ids: list[str] = []
    start_times: list[str] = []
    payload_windows: list[str] = []
    for terminal_id, group in frame.groupby(config.terminal_col, sort=True):
        group = group.sort_values(config.time_col)
        if len(group) < config.seq_len:
            continue
        for start in range(0, len(group) - config.seq_len + 1, config.stride):
            window = group.iloc[start : start + config.seq_len]
            values = window.loc[:, list(config.numeric_cols)].astype(float).to_numpy()
            raw_numeric_windows.append(values.astype(np.float32))
            numeric_windows.append(((values - mean) / std).astype(np.float32))
            domains = [vocab.get(str(value), 0) for value in window[config.domain_col].fillna(UNK_DOMAIN)]
            domain_windows.append(np.asarray(domains, dtype=np.int64))
            times = _time_vector(window[config.time_col])
            deltas = (times - times[0]).reshape(-1, 1) if times.size else np.zeros((len(window), 1), dtype=np.float64)
            raw_time_windows.append(deltas.astype(np.float32))
            time_windows.append(((deltas - time_mean) / time_std).astype(np.float32))
            bytes_ = _byte_matrix(window, config)
            byte_windows.append(((bytes_ - byte_mean) / byte_std).astype(np.float32))
            domain_types = [_classify_domain(value, config) for value in window[config.domain_col].fillna(UNK_DOMAIN)]
            domain_type_windows.append(np.asarray(domain_types, dtype=np.int64))
            labels.append(_aggregate_label(window[config.label_col].tolist(), config.label_agg))
            terminal_ids.append(str(terminal_id))
            start_times.append(str(window.iloc[0][config.time_col]))
            if config.load_payload_hex and config.payload_hex_col and config.payload_hex_col in window.columns:
                payload_windows.append(" ".join(window[config.payload_hex_col].fillna("").astype(str).tolist()))
            else:
                payload_windows.append("")
    if not numeric_windows:
        raise ValueError("No windows produced. Check seq_len/stride and per-terminal row counts.")
    return {
        "numeric": np.stack(numeric_windows),
        "raw_numeric": np.stack(raw_numeric_windows),
        "domain_ids": np.stack(domain_windows),
        "time_deltas": np.stack(time_windows),
        "raw_time_deltas": np.stack(raw_time_windows),
        "byte_features": np.stack(byte_windows),
        "domain_types": np.stack(domain_type_windows),
        "active_flow_count": np.ones_like(np.stack(domain_type_windows), dtype=np.float32),
        "labels": np.asarray(labels, dtype=np.float32),
        "terminal_ids": np.asarray(terminal_ids),
        "start_times": np.asarray(start_times),
        "payload_hex": np.asarray(payload_windows),
    }


def _time_vector(series: pd.Series) -> np.ndarray:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        return numeric.astype(float).to_numpy()
    stamps = pd.to_datetime(series, errors="coerce")
    if stamps.notna().all():
        return (stamps.astype("int64") / 1_000_000_000).astype(float).to_numpy()
    return np.arange(len(series), dtype=np.float64)


def _byte_matrix(frame: pd.DataFrame, config: DataConfig) -> np.ndarray:
    columns = list(config.numeric_cols[:2])
    values = frame.loc[:, columns].astype(float).to_numpy()
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    if values.shape[1] == 1:
        values = np.concatenate([values, np.zeros((values.shape[0], 1), dtype=values.dtype)], axis=1)
    values = values[:, :2]
    return np.log1p(np.clip(values, a_min=0.0, a_max=None))


def _classify_domain(value: str, config: DataConfig) -> int:
    text = str(value).strip().lower()
    if _matches_any(text, config.llm_domains) or _matches_any(text, LLM_DOMAIN_HINTS):
        return 1
    if _matches_any(text, config.osn_domains) or _matches_any(text, OSN_DOMAIN_HINTS):
        return 2
    return 0


def _matches_any(text: str, patterns: tuple[str, ...]) -> bool:
    for pattern in patterns:
        needle = str(pattern).strip().lower()
        if not needle:
            continue
        if "*" in needle or "?" in needle:
            if fnmatch.fnmatch(text, needle):
                return True
        elif needle in text:
            return True
    return False


def _aggregate_label(values: list[float], mode: str) -> float:
    if mode == "last":
        return float(values[-1])
    if mode == "majority":
        return 1.0 if sum(values) >= math.ceil(len(values) / 2) else 0.0
    raise ValueError("label_agg must be 'last' or 'majority'")


def _parse_label(value) -> float:
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "positive", "pos", "anomaly", "bot"}:
        return 1.0
    if text in {"0", "false", "no", "negative", "neg", "normal", "human"}:
        return 0.0
    return 1.0 if float(value) >= 0.5 else 0.0
