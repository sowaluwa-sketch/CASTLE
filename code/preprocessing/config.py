from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


@dataclass(frozen=True)
class DataConfig:
    dataset: str = "d1"
    csv: str | None = None
    positive_dirs: tuple[str, ...] = ()
    negative_dirs: tuple[str, ...] = ()
    csv_glob: str = "*.csv"
    data_root: str | None = None
    load_payload_hex: bool = False
    terminal_col: str = "terminal_id"
    time_col: str = "time"
    domain_col: str = "domain"
    label_col: str = "label"
    numeric_cols: tuple[str, ...] = ("up_bytes", "down_bytes")
    payload_hex_col: str | None = None
    llm_domains: tuple[str, ...] = ()
    osn_domains: tuple[str, ...] = ()
    service_group_rules: tuple[str, ...] = ()
    grouping_manifest: str | None = None
    fixed_split_manifest: str | None = None
    allow_proxy_grouping: bool = False
    minimum_sessions: int = 0
    scm_folds: int = 5
    scm_trees: int = 100
    scm_depth: int = 3
    variance_epsilon: float = 1e-8
    seq_len: int = 32
    stride: int = 16
    window_mode: str = "time"
    window_seconds: int = 30
    stride_seconds: int = 10
    micro_interval_seconds: int = 1
    causal_context_seconds: int = 60
    max_windows_per_session: int = 256
    window_budget_mode: str = "per_session_cap"
    stats_rows_per_session: int = 50_000
    preprocessing_workers: int = 1
    label_agg: str = "last"
    split_by: str = "terminal"
    train_ratio: float = 0.7
    val_ratio: float = 0.1
    test_ratio: float = 0.2
    seed: int = 13


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 128
    domain_dim: int = 32
    layers: int = 4
    dropout: float = 0.1
    lambda_causal: float = 0.5
    causal_hidden: int = 128
    gct_weight: float = 1.0
    scm_weight: float = 1.0
    te_weight: float = 1.0
    encoder_type: str = "ssm"
    causal_order: str = "gct_scm_te"


@dataclass(frozen=True)
class TrainConfig:
    output_dir: str = "runs/main"
    epochs: int = 80
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    device: str = "auto"
    seed: int = 13
    seeds: tuple[int, ...] = (13, 29, 47, 71, 101)
    early_stopping_patience: int = 10
    deterministic: bool = True
    gradient_clip_norm: float = 5.0
    dataloader_workers: int = 0
    pin_memory: bool = False
    persistent_workers: bool = False


@dataclass(frozen=True)
class BaselineConfig:
    output_dir: str = "runs/baselines"
    external_dir: str = "external_baselines"
    generated_dir: str = "baselines_generated"
    names: tuple[str, ...] = (
        "xgboost", "fs_net", "input_agnostic", "prograph", "echo", "netmamba_m"
    )
    et_bert_repo: str = "external_baselines/et_bert"
    et_bert_python: str = "python"
    et_bert_pretrained_model: str = "external_baselines/et_bert/models/pre-trained_model.bin"
    et_bert_vocab: str | None = None
    et_bert_epochs: int = 10
    et_bert_batch_size: int = 32
    et_bert_seq_length: int = 128
    et_bert_learning_rate: float = 2e-5
    prograph_repo: str = "external_baselines/prograph"
    prograph_epochs: int = 3
    prograph_url_threshold: float = 0.3
    prograph_max_train_nodes: int = 0
    prograph_query_batch_size: int = 0
    prograph_evaluation_protocol: str = "transductive_batch"
    prograph_relation_mode: str = "exact_identity"
    prograph_behavior_knn_neighbors: int = 25
    netmamba_m_d_model: int = 64
    netmamba_m_epochs: int = 0


@dataclass(frozen=True)
class ExperimentConfig:
    data: DataConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    baselines: BaselineConfig = field(default_factory=BaselineConfig)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    raw = load_mapping(path)
    data = _section(raw, "data")
    csv_value = data.get("csv")
    positive_dirs = parse_optional_cols(data.get("positive_dirs", ()))
    negative_dirs = parse_optional_cols(data.get("negative_dirs", ()))
    dataset_value = str(data.get("dataset", "d1"))
    if not csv_value and not positive_dirs and not negative_dirs and not data.get("data_root"):
        raise ValueError(
            "Config requires [data].data_root for a named dataset, or csv/positive_dirs/negative_dirs"
        )
    preprocessing_workers = int(data.get("preprocessing_workers", 1))
    if preprocessing_workers < 1:
        raise ValueError("preprocessing_workers must be positive")
    window_budget_mode = str(data.get("window_budget_mode", "per_session_cap"))
    if window_budget_mode not in {"per_session_cap", "table_budget"}:
        raise ValueError(
            "window_budget_mode must be per_session_cap or table_budget"
        )
    micro_interval_seconds = int(data.get("micro_interval_seconds", 1))
    causal_context_seconds = int(data.get("causal_context_seconds", 60))
    if (
        causal_context_seconds < 1
        or micro_interval_seconds < 1
        or causal_context_seconds % micro_interval_seconds
    ):
        raise ValueError(
            "causal_context_seconds must be positive and divisible by micro_interval_seconds"
        )
    train_values = dict(_section(raw, "train"))
    if "seeds" in train_values:
        train_values["seeds"] = tuple(int(value) for value in train_values["seeds"])
    train = _dataclass_from_section(TrainConfig, train_values)
    if train.dataloader_workers < 0:
        raise ValueError("dataloader_workers must be zero or positive")
    return ExperimentConfig(
        data=DataConfig(
            dataset=dataset_value,
            csv=str(csv_value) if csv_value else None,
            positive_dirs=positive_dirs,
            negative_dirs=negative_dirs,
            csv_glob=str(data.get("csv_glob", "*.csv")),
            data_root=str(data["data_root"]) if data.get("data_root") else None,
            load_payload_hex=bool(data.get("load_payload_hex", False)),
            terminal_col=str(data.get("terminal_col", "terminal_id")),
            time_col=str(data.get("time_col", "time")),
            domain_col=str(data.get("domain_col", "domain")),
            label_col=str(data.get("label_col", "label")),
            numeric_cols=parse_cols(data.get("numeric_cols", ("up_bytes", "down_bytes"))),
            payload_hex_col=data.get("payload_hex_col"),
            llm_domains=parse_cols(data.get("llm_domains", ())) if data.get("llm_domains", ()) else (),
            osn_domains=parse_cols(data.get("osn_domains", ())) if data.get("osn_domains", ()) else (),
            service_group_rules=parse_optional_cols(data.get("service_group_rules", ())),
            grouping_manifest=str(data["grouping_manifest"]) if data.get("grouping_manifest") else None,
            fixed_split_manifest=(
                str(data["fixed_split_manifest"])
                if data.get("fixed_split_manifest")
                else None
            ),
            allow_proxy_grouping=bool(data.get("allow_proxy_grouping", False)),
            minimum_sessions=int(data.get("minimum_sessions", 0)),
            scm_folds=int(data.get("scm_folds", 5)),
            scm_trees=int(data.get("scm_trees", 100)),
            scm_depth=int(data.get("scm_depth", 3)),
            variance_epsilon=float(data.get("variance_epsilon", 1e-8)),
            seq_len=int(data.get("seq_len", 32)),
            stride=int(data.get("stride", 16)),
            window_mode=str(data.get("window_mode", "time")),
            window_seconds=int(data.get("window_seconds", 30)),
            stride_seconds=int(data.get("stride_seconds", 10)),
            micro_interval_seconds=micro_interval_seconds,
            causal_context_seconds=causal_context_seconds,
            max_windows_per_session=int(data.get("max_windows_per_session", 256)),
            window_budget_mode=window_budget_mode,
            stats_rows_per_session=int(data.get("stats_rows_per_session", 50_000)),
            preprocessing_workers=preprocessing_workers,
            label_agg=str(data.get("label_agg", "last")),
            split_by=str(data.get("split_by", "terminal")),
            train_ratio=float(data.get("train_ratio", 0.7)),
            val_ratio=float(data.get("val_ratio", 0.1)),
            test_ratio=float(data.get("test_ratio", 0.2)),
            seed=int(data.get("seed", 13)),
        ),
        model=_dataclass_from_section(ModelConfig, _section(raw, "model")),
        train=train,
        baselines=_baseline_config(_section(raw, "baselines")),
    )


def _baseline_config(raw: dict[str, Any]) -> BaselineConfig:
    prograph_evaluation_protocol = str(
        raw.get("prograph_evaluation_protocol", "transductive_batch")
    )
    if prograph_evaluation_protocol not in {
        "transductive_batch",
        "strict_inductive",
    }:
        raise ValueError(
            "prograph_evaluation_protocol must be transductive_batch or "
            "strict_inductive"
        )
    prograph_relation_mode = str(
        raw.get("prograph_relation_mode", "exact_identity")
    )
    if prograph_relation_mode not in {
        "exact_identity",
        "identity_free_metadata",
        "behavior_profile_knn",
    }:
        raise ValueError(
            "prograph_relation_mode must be exact_identity, "
            "identity_free_metadata, or behavior_profile_knn"
        )
    prograph_behavior_knn_neighbors = int(
        raw.get("prograph_behavior_knn_neighbors", 25)
    )
    if prograph_behavior_knn_neighbors < 1:
        raise ValueError("prograph_behavior_knn_neighbors must be positive")
    netmamba_m_d_model = int(raw.get("netmamba_m_d_model", 64))
    if netmamba_m_d_model < 8:
        raise ValueError("netmamba_m_d_model must be at least 8")
    netmamba_m_epochs = int(raw.get("netmamba_m_epochs", 0))
    if netmamba_m_epochs < 0:
        raise ValueError("netmamba_m_epochs must be zero or positive")
    return BaselineConfig(
        output_dir=str(raw.get("output_dir", "runs/baselines")),
        external_dir=str(raw.get("external_dir", "external_baselines")),
        generated_dir=str(raw.get("generated_dir", "baselines_generated")),
        names=parse_cols(
            raw.get(
                "names",
                ("xgboost", "fs_net", "input_agnostic", "prograph", "echo", "netmamba_m"),
            )
        ),
        et_bert_repo=str(raw.get("et_bert_repo", "external_baselines/et_bert")),
        et_bert_python=str(raw.get("et_bert_python", "python")),
        et_bert_pretrained_model=str(
            raw.get("et_bert_pretrained_model", "external_baselines/et_bert/models/pre-trained_model.bin")
        ),
        et_bert_vocab=str(raw["et_bert_vocab"]) if raw.get("et_bert_vocab") else None,
        et_bert_epochs=int(raw.get("et_bert_epochs", 10)),
        et_bert_batch_size=int(raw.get("et_bert_batch_size", 32)),
        et_bert_seq_length=int(raw.get("et_bert_seq_length", 128)),
        et_bert_learning_rate=float(raw.get("et_bert_learning_rate", 2e-5)),
        prograph_repo=str(raw.get("prograph_repo", "external_baselines/prograph")),
        prograph_epochs=int(raw.get("prograph_epochs", 3)),
        prograph_url_threshold=float(raw.get("prograph_url_threshold", 0.3)),
        prograph_max_train_nodes=int(raw.get("prograph_max_train_nodes", 0)),
        prograph_query_batch_size=int(raw.get("prograph_query_batch_size", 0)),
        prograph_evaluation_protocol=prograph_evaluation_protocol,
        prograph_relation_mode=prograph_relation_mode,
        prograph_behavior_knn_neighbors=prograph_behavior_knn_neighbors,
        netmamba_m_d_model=netmamba_m_d_model,
        netmamba_m_epochs=netmamba_m_epochs,
    )


def load_mapping(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(config_path)
    if config_path.suffix.lower() == ".json":
        return json.loads(config_path.read_text(encoding="utf-8"))
    if config_path.suffix.lower() == ".toml":
        with config_path.open("rb") as handle:
            return tomllib.load(handle)
    raise ValueError("Config must be .toml or .json")


def parse_cols(value: Any) -> tuple[str, ...]:
    cols = parse_optional_cols(value)
    if not cols:
        raise ValueError("Column list cannot be empty")
    return cols


def parse_optional_cols(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",")]
    else:
        parts = [str(part).strip() for part in value]
    return tuple(part for part in parts if part)


def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"[{name}] must be a table/object")
    return value


def _dataclass_from_section(cls, values: dict[str, Any]):
    allowed = cls.__dataclass_fields__
    return cls(**{key: value for key, value in values.items() if key in allowed})
