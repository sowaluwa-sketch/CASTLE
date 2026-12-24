from __future__ import annotations

import importlib
from pathlib import Path

import pandas as pd
import pytest

from model.train import ensure_processed
from preprocessing.config import (
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    TrainConfig,
    load_experiment_config,
)
from preprocessing.datasets import (
    DEFAULT_DATASETS,
    DatasetSpec,
    SourceSpec,
    build_time_windows,
    discover_sessions,
    split_inactivity_episodes,
    stratified_group_split,
    validate_catalog,
)


def test_default_configuration_values() -> None:
    data = DataConfig()
    model = ModelConfig()
    train = TrainConfig()

    assert data.window_mode == "time"
    assert (data.window_seconds, data.stride_seconds) == (30, 10)
    assert data.causal_context_seconds == 60
    assert data.micro_interval_seconds == 1
    assert (data.train_ratio, data.val_ratio, data.test_ratio) == (0.7, 0.1, 0.2)
    assert data.scm_folds == 5
    assert data.variance_epsilon == pytest.approx(1e-8)
    assert model.lambda_causal == pytest.approx(0.5)
    assert (train.batch_size, train.epochs, train.early_stopping_patience) == (128, 80, 10)
    assert train.seeds == (13, 29, 47, 71, 101)


def test_repository_default_keeps_all_protocol_windows() -> None:
    config = load_experiment_config(
        Path(__file__).resolve().parents[1] / "configs" / "default.toml"
    )

    assert config.data.window_budget_mode == "per_session_cap"


def test_group_split_balances_configured_attributes() -> None:
    session_ids = [f"s{index:02d}" for index in range(40)]
    labels = [index % 2 for index in range(40)]
    terminals = [f"t{(index // 2) % 2}" for index in range(40)]
    operators = [f"o{(index // 4) % 2}" for index in range(40)]
    days = [f"2026-01-0{(index // 8) % 2 + 1}" for index in range(40)]

    splits = stratified_group_split(
        session_ids,
        labels,
        group_ids=session_ids,
        balance_attributes={
            "terminal": terminals,
            "operator": operators,
            "collection_day": days,
        },
        seed=13,
    )

    expected = {"train": 28, "val": 4, "test": 8}
    by_id = {
        session_id: (labels[index], terminals[index], operators[index], days[index])
        for index, session_id in enumerate(session_ids)
    }
    assert {name: len(values) for name, values in splits.items()} == expected
    for attribute_index in range(4):
        totals = {
            name: {
                value: sum(by_id[session_id][attribute_index] == value for session_id in ids)
                for value in {row[attribute_index] for row in by_id.values()}
            }
            for name, ids in splits.items()
        }
        for value in totals["train"]:
            total = sum(totals[name][value] for name in ("train", "val", "test"))
            assert totals["train"][value] == pytest.approx(total * 0.7, abs=1.5)
            assert totals["val"][value] == pytest.approx(total * 0.1, abs=1.5)
            assert totals["test"][value] == pytest.approx(total * 0.2, abs=1.5)


def test_group_split_preserves_ratios_with_sparse_attribute_values() -> None:
    session_ids = [f"s{index:02d}" for index in range(40)]
    splits = stratified_group_split(
        session_ids,
        [index % 2 for index in range(40)],
        group_ids=session_ids,
        balance_attributes={
            "terminal": session_ids,
            "operator": [f"o{index % 2}" for index in range(40)],
            "collection_day": [f"d{index % 4}" for index in range(40)],
        },
        seed=13,
    )

    assert {name: len(values) for name, values in splits.items()} == {
        "train": 28,
        "val": 4,
        "test": 8,
    }


@pytest.mark.parametrize(
    ("name", "bot", "human"),
    [
        ("d1", 12_800, 13_100),
        ("d2", 12_600, 12_400),
        ("d3", 8_700, 13_100),
        ("dext", 25_400, 28_700),
    ],
)
def test_table_ii_window_counts(name: str, bot: int, human: int) -> None:
    spec = DEFAULT_DATASETS[name]
    assert spec.target_bot_windows == bot
    assert spec.target_human_windows == human


def test_raw_id_sources_use_common_sessionizer_thresholds() -> None:
    for name in ("d1", "d2", "d3", "dext"):
        for source in DEFAULT_DATASETS[name].sources:
            if source.id_column is None:
                continue
            assert source.session_strategy == "file_column_episode"
            assert source.inactivity_gap_seconds == pytest.approx(60.0)
            assert source.maximum_duration_seconds == pytest.approx(300.0)


def test_external_human_sources_use_the_common_sessionizer() -> None:
    for name in ("dext", "hext"):
        source = next(
            source for source in DEFAULT_DATASETS[name].sources if source.path == "Hext"
        )
        assert source.session_strategy == "file_column_episode"
        assert source.id_column == "id"
        assert source.inactivity_gap_seconds == pytest.approx(60.0)
        assert source.maximum_duration_seconds == pytest.approx(300.0)


def test_sessionizer_enforces_idle_and_maximum_duration() -> None:
    source = SourceSpec(
        "B1",
        1,
        session_strategy="file_column_episode",
        id_column="id",
        inactivity_gap_seconds=60,
        maximum_duration_seconds=300,
    )
    episodes = split_inactivity_episodes(
        [0.0, 50.0, 100.0, 150.0, 200.0, 250.0, 299.0, 301.0, 350.0, 400.0, 500.0],
        source,
    )
    assert episodes == [(0.0, 299.0), (301.0, 400.0), (500.0, 500.0)]


def test_sessionizer_closes_at_idle_and_maximum_thresholds() -> None:
    source = SourceSpec(
        "B1",
        1,
        session_strategy="file_column_episode",
        id_column="id",
        inactivity_gap_seconds=60,
        maximum_duration_seconds=300,
    )

    assert split_inactivity_episodes([0.0, 60.0], source) == [
        (0.0, 0.0),
        (60.0, 60.0),
    ]
    assert split_inactivity_episodes(
        [0.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0], source
    ) == [(0.0, 250.0), (300.0, 300.0)]


def test_session_discovery_uses_only_mapped_llm_and_osn_flows(tmp_path) -> None:
    source_root = tmp_path / "B1"
    source_root.mkdir()
    pd.DataFrame(
        {
            "id": [1] * 4,
            "time": [0.0, 50.0, 100.0, 120.0],
            "domain": [
                "api.openai.com",
                "background.example",
                "background.example",
                "mastodon.social",
            ],
        }
    ).to_csv(source_root / "trace.csv", index=False)
    spec = DatasetSpec(
        "test",
        (
            SourceSpec(
                "B1",
                1,
                session_strategy="file_column_episode",
                id_column="id",
                inactivity_gap_seconds=60,
                maximum_duration_seconds=300,
            ),
        ),
    )

    sessions = discover_sessions(
        spec,
        tmp_path,
        domain_col="domain",
        domain_classifier=lambda value: (
            1 if "openai" in value else 2 if "mastodon" in value else 0
        ),
    )

    assert [
        (session.episode_start_time, session.episode_end_time) for session in sessions
    ] == [(0.0, 0.0), (120.0, 120.0)]


@pytest.mark.parametrize("dataset", ["dext", "hext"])
def test_external_datasets_cannot_enter_source_training(dataset, tmp_path) -> None:
    config = ExperimentConfig(
        data=DataConfig(dataset=dataset, data_root=str(tmp_path)),
        train=TrainConfig(output_dir=str(tmp_path / "runs")),
    )

    with pytest.raises(ValueError, match="evaluation-only"):
        ensure_processed(config)


def test_encoder_preserves_retained_flows_while_causal_track_uses_bins() -> None:
    frame = pd.DataFrame(
        {
            "terminal_id": ["s1"] * 4,
            "time": [0.1, 0.2, 0.3, 29.1],
            "domain": [
                "api.openai.com",
                "mastodon.social",
                "background.example",
                "api.openai.com",
            ],
            "up_bytes": [10, 20, 30, 40],
            "down_bytes": [1, 2, 3, 4],
            "label": [1, 1, 1, 1],
        }
    )

    windows = build_time_windows(
        frame,
        terminal_col="terminal_id",
        time_col="time",
        domain_col="domain",
        numeric_cols=("up_bytes", "down_bytes"),
        label_col="label",
        window_seconds=30,
        stride_seconds=10,
        micro_interval_seconds=1,
        causal_context_seconds=60,
        domain_classifier=lambda value: (
            1 if "openai" in value else 2 if "mastodon" in value else 0
        ),
    )

    assert len(windows) == 1
    window = windows[0]
    assert window.frame["domain"].tolist() == [
        "api.openai.com",
        "mastodon.social",
        "api.openai.com",
    ]
    assert window.frame["time"].tolist() == pytest.approx([0.0, 0.1, 29.0])
    assert len(window.causal_frame) == 60
    assert window.causal_frame["active_flow_count"].sum() == pytest.approx(4.0)
    assert window.causal_frame["causal_q"].sum() == pytest.approx(55.0)
    assert window.causal_frame["scm_q_down"].sum() == pytest.approx(5.0)
    assert window.causal_frame["causal_p"].sum() == pytest.approx(22.0)
    assert window.causal_frame["scm_p_up"].sum() == pytest.approx(20.0)


def test_full_preprocessing_modules_are_importable() -> None:
    assert importlib.import_module("preprocessing.preprocessing")
    assert importlib.import_module("preprocessing.fixed_splits")


def test_catalog_validation_uses_local_package(tmp_path) -> None:
    config_path = tmp_path / "default.toml"
    config_path.write_text(
        "[data]\n"
        f'data_root = "{tmp_path.as_posix()}"\n'
        'dataset = "d1"\n',
        encoding="utf-8",
    )

    report = validate_catalog(config_path, dataset="d1")

    assert report["datasets"]["d1"]["status"] == "blocked"
