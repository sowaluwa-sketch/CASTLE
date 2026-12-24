from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch.nn import functional as F

from model.metrics import aggregate_session_scores, session_window_weights
from model.model import CausalTrafficLoss
from model.train import SOURCE_THRESHOLD, _batch_inputs, _loader, _profile_castle
import preprocessing.preprocessing as preprocessing_module
from preprocessing.preprocessing import _concat_payload, _encode_sessions, _subset_payload


def test_each_session_has_unit_total_window_weight() -> None:
    weights = session_window_weights(["a", "a", "b", "c", "c", "c"])
    assert weights.tolist() == pytest.approx([0.5, 0.5, 1.0, 1 / 3, 1 / 3, 1 / 3])
    assert weights[:2].sum() == pytest.approx(1.0)
    assert weights[2:3].sum() == pytest.approx(1.0)
    assert weights[3:].sum() == pytest.approx(1.0)


def test_session_scores_average_windows_and_preserve_labels() -> None:
    session_ids, labels, scores = aggregate_session_scores(
        ["a", "a", "b"],
        [1, 1, 0],
        [0.2, 0.8, 0.4],
    )
    assert session_ids == ["a", "b"]
    assert labels == [1.0, 0.0]
    assert scores == pytest.approx([0.5, 0.4])


def test_session_scores_reject_conflicting_window_labels() -> None:
    with pytest.raises(ValueError, match="conflicting labels"):
        aggregate_session_scores(["a", "a"], [0, 1], [0.2, 0.8])


def test_classification_loss_uses_inverse_session_weights() -> None:
    logits = torch.tensor([0.0, 2.0, 2.0])
    labels = torch.tensor([0.0, 1.0, 0.0])
    weights = torch.tensor([0.5, 0.5, 1.0])
    zero_targets = {
        "gct": torch.zeros(3, 4),
        "scm": torch.zeros(3, 1),
        "te": torch.zeros(3, 1),
    }
    outputs = {
        "logits": logits,
        "causal_preds": zero_targets,
        "causal_targets": zero_targets,
        "causal_valid_mask": torch.ones(3),
    }

    result = CausalTrafficLoss(0.0)(outputs, labels, window_weights=weights)
    expected = (F.binary_cross_entropy_with_logits(logits, labels, reduction="none") * weights).mean()
    assert result["total"].item() == pytest.approx(expected.item())


def test_loader_right_pads_variable_events_and_passes_window_targets() -> None:
    data = {
        "numeric": np.asarray([[10, 1], [20, 2], [30, 3]], dtype=np.float32),
        "domain_ids": np.asarray([1, 2, 3], dtype=np.int64),
        "time_deltas": np.asarray([[0.1], [0.2], [0.3]], dtype=np.float32),
        "byte_features": np.asarray([[1, 1], [2, 2], [3, 3]], dtype=np.float32),
        "event_offsets": np.asarray([0, 2, 3, 3], dtype=np.int64),
        "gct_features": np.zeros((3, 4), dtype=np.float32),
        "scm_features": np.zeros((3, 1), dtype=np.float32),
        "te_features": np.zeros((3, 1), dtype=np.float32),
        "causal_valid_mask": np.ones(3, dtype=np.float32),
        "labels": np.asarray([1, 1, 0], dtype=np.float32),
        "terminal_ids": np.asarray(["a", "a", "b"]),
    }
    batch = next(iter(_loader(data, 3, torch, shuffle=False)))
    inputs, labels, weights = _batch_inputs(batch, torch.device("cpu"))

    assert set(inputs["descriptor_targets"]) == {"gct", "scm", "te"}
    assert inputs["numeric"].shape == (3, 2, 2)
    assert inputs["domain_ids"].tolist() == [[1, 2], [3, 0], [0, 0]]
    assert inputs["event_mask"].tolist() == [
        [True, True],
        [True, False],
        [False, False],
    ]
    assert labels.tolist() == [1.0, 1.0, 0.0]
    assert weights.tolist() == pytest.approx([0.75, 0.75, 1.5])


def test_event_payload_subset_rebuilds_offsets_for_empty_windows() -> None:
    data = {
        "numeric": np.asarray([[10, 1], [20, 2], [30, 3]], dtype=np.float32),
        "domain_ids": np.asarray([1, 2, 3], dtype=np.int64),
        "event_offsets": np.asarray([0, 2, 3, 3], dtype=np.int64),
        "labels": np.asarray([1, 0, 1], dtype=np.float32),
        "terminal_ids": np.asarray(["a", "b", "c"]),
    }

    subset = _subset_payload(data, np.asarray([False, True, True]))

    assert subset["numeric"].tolist() == [[30.0, 3.0]]
    assert subset["domain_ids"].tolist() == [3]
    assert subset["event_offsets"].tolist() == [0, 1, 1]
    assert subset["labels"].tolist() == [0.0, 1.0]


def test_event_payload_concat_shifts_right_offsets() -> None:
    left = {
        "numeric": np.asarray([[10, 1], [20, 2]], dtype=np.float32),
        "domain_ids": np.asarray([1, 2], dtype=np.int64),
        "event_offsets": np.asarray([0, 2], dtype=np.int64),
        "labels": np.asarray([1], dtype=np.float32),
    }
    right = {
        "numeric": np.asarray([[30, 3]], dtype=np.float32),
        "domain_ids": np.asarray([3], dtype=np.int64),
        "event_offsets": np.asarray([0, 1, 1], dtype=np.int64),
        "labels": np.asarray([0, 1], dtype=np.float32),
    }

    combined = _concat_payload(left, right)

    assert combined["numeric"].tolist() == [[10.0, 1.0], [20.0, 2.0], [30.0, 3.0]]
    assert combined["event_offsets"].tolist() == [0, 2, 3, 3]
    assert combined["labels"].tolist() == [1.0, 0.0, 1.0]


def test_session_encoding_flattens_variable_event_windows(monkeypatch) -> None:
    source = SimpleNamespace(
        session_id="s1",
        label=1,
        path=Path("B1/s1.csv"),
        source_name="B1",
    )
    frame = pd.DataFrame(
        {
            "terminal_id": ["s1"] * 4,
            "time": [0.1, 0.2, 5.0, 40.0],
            "domain": [
                "background.example",
                "api.openai.com",
                "mastodon.social",
                "background.example",
            ],
            "up_bytes": [1, 10, 20, 1],
            "down_bytes": [1, 2, 3, 1],
            "label": [1, 1, 1, 1],
        }
    )
    config = SimpleNamespace(
        max_windows_per_session=256,
        terminal_col="terminal_id",
        time_col="time",
        domain_col="domain",
        numeric_cols=("up_bytes", "down_bytes"),
        label_col="label",
        window_seconds=30,
        stride_seconds=10,
        micro_interval_seconds=1,
        causal_context_seconds=60,
        llm_domains=("openai",),
        osn_domains=("mastodon",),
        service_group_rules=(),
        preprocessing_workers=1,
        load_payload_hex=False,
        payload_hex_col=None,
    )
    stats = {
        "numeric_mean": np.zeros(2),
        "numeric_std": np.ones(2),
        "time_mean": np.zeros(1),
        "time_std": np.ones(1),
        "byte_mean": np.zeros(2),
        "byte_std": np.ones(2),
    }
    grouping = {
        "s1": {
            "group_id": "g1",
            "terminal": "t1",
            "execution_run": "r1",
            "collection_day": "2026-01-01",
        }
    }
    monkeypatch.setattr(
        preprocessing_module,
        "_iter_session_frames",
        lambda sessions, active_config: iter([(source, frame)]),
    )

    encoded = _encode_sessions(
        [source],
        config,
        stats,
        {"<UNK>": 0, "api.openai.com": 1, "mastodon.social": 2},
        grouping,
        require_binary=False,
    )

    assert encoded["event_offsets"].tolist() == [0, 2, 2]
    assert encoded["domain_ids"].tolist() == [1, 2]
    assert encoded["time_deltas"].reshape(-1).tolist() == pytest.approx([0.1, 4.9])
    assert encoded["causal_domain_ids"].shape == (2, 60)


def test_source_supervised_threshold_is_fixed() -> None:
    assert SOURCE_THRESHOLD == 0.5


def test_training_profile_measures_single_window_inference() -> None:
    class RecordingModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(()))
            self.batch_sizes = []

        def forward(self, numeric, **unused):
            self.batch_sizes.append(int(numeric.size(0)))
            return numeric.sum() * self.scale

    data = {
        "numeric": np.asarray([[10, 1], [20, 2], [30, 3]], dtype=np.float32),
        "domain_ids": np.asarray([1, 2, 3], dtype=np.int64),
        "time_deltas": np.asarray([[0.1], [0.2], [0.3]], dtype=np.float32),
        "byte_features": np.asarray([[1, 1], [2, 2], [3, 3]], dtype=np.float32),
        "event_offsets": np.asarray([0, 1, 2, 3], dtype=np.int64),
        "gct_features": np.zeros((3, 4), dtype=np.float32),
        "scm_features": np.zeros((3, 1), dtype=np.float32),
        "te_features": np.zeros((3, 1), dtype=np.float32),
        "labels": np.asarray([1, 1, 0], dtype=np.float32),
        "terminal_ids": np.asarray(["a", "b", "c"]),
    }
    model = RecordingModel()

    metrics = _profile_castle(
        model,
        _loader(data, 3, torch, shuffle=False),
        torch.device("cpu"),
        torch,
    )

    assert metrics.batch_size == 1
    assert set(model.batch_sizes) == {1}
