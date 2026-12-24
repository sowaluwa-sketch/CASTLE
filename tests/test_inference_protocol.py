from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

import model.inference as inference_module
from model.inference import (
    LogisticRiskHead,
    apply_risk_heads,
    classifier_probabilities,
    encoder_features,
    fit_risk_heads,
    predict_descriptor_arrays,
    select_calibration_session_ids,
    select_zero_shot_threshold,
    validate_disjoint_sessions,
)
from model.model import CausalTrafficModel
from model.train import fit_source_risk_heads
from preprocessing.config import DataConfig, ExperimentConfig, TrainConfig


class _FakeMamba(nn.Module):
    def __init__(self, **settings) -> None:
        super().__init__()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values


def test_zero_shot_fits_one_l2_logistic_head_per_descriptor() -> None:
    labels = np.asarray([0, 0, 0, 1, 1, 1], dtype=float)
    sessions = np.asarray(["a", "a", "b", "c", "c", "d"])
    signal = np.asarray([-2.0, -1.5, -1.0, 1.0, 1.5, 2.0])
    descriptors = {
        "gct": np.stack([signal, signal * 0.5, -signal, signal * 0.25], axis=1),
        "scm": signal[:, None],
        "te": (signal * 0.8)[:, None],
    }

    heads = fit_risk_heads(descriptors, labels, sessions, l2_coefficient=1e-3)

    assert set(heads) == {"gct", "scm", "te"}
    assert heads["gct"].coefficients.shape == (4,)
    assert heads["scm"].coefficients.shape == (1,)
    assert heads["te"].coefficients.shape == (1,)
    assert all(head.l2_coefficient == pytest.approx(1e-3) for head in heads.values())


def test_zero_shot_score_is_maximum_descriptor_risk() -> None:
    heads = {
        "gct": LogisticRiskHead(np.asarray([1.0]), 0.0, 1e-3),
        "scm": LogisticRiskHead(np.asarray([-1.0]), 0.0, 1e-3),
        "te": LogisticRiskHead(np.asarray([0.5]), 0.0, 1e-3),
    }
    descriptors = {
        "gct": np.asarray([[2.0], [-2.0]]),
        "scm": np.asarray([[2.0], [-2.0]]),
        "te": np.asarray([[0.0], [0.0]]),
    }

    scores, risks = apply_risk_heads(heads, descriptors)

    assert np.array_equal(scores, np.max(np.column_stack([risks[key] for key in ("gct", "scm", "te")]), axis=1))


def test_zero_shot_threshold_is_selected_after_session_averaging() -> None:
    threshold = select_zero_shot_threshold(
        ["a", "a", "b", "b"],
        [0, 0, 1, 1],
        [0.2, 0.8, 0.6, 0.6],
    )
    assert 0.5 <= threshold <= 0.6


def test_few_shot_selects_target_sessions_not_individual_windows() -> None:
    selected = select_calibration_session_ids(
        ["n1", "n1", "n2", "p1", "p1", "p2"],
        [0, 0, 0, 1, 1, 1],
        shots_per_class=1,
        seed=13,
    )
    assert len(selected) == 2
    assert sum(session.startswith("n") for session in selected) == 1
    assert sum(session.startswith("p") for session in selected) == 1


def test_few_shot_rejects_calibration_test_session_overlap() -> None:
    with pytest.raises(ValueError, match="overlap"):
        validate_disjoint_sessions(["a", "b"], ["b", "c"])


def test_few_shot_seeds_torch_before_loading_probe_data(monkeypatch, tmp_path) -> None:
    calls = []
    config = ExperimentConfig(
        data=DataConfig(dataset="d1", data_root=str(tmp_path)),
        train=TrainConfig(seed=47, deterministic=True),
    )
    monkeypatch.setattr(
        inference_module,
        "seed_everything",
        lambda seed, torch_module, deterministic: calls.append(
            (seed, torch_module, deterministic)
        ),
        raising=False,
    )
    monkeypatch.setattr(
        inference_module,
        "load_npz_dataset",
        lambda path: (_ for _ in ()).throw(RuntimeError("stop after seeding")),
    )

    with pytest.raises(RuntimeError, match="stop after seeding"):
        inference_module.run_probe(
            config,
            calibration_path=tmp_path / "calibration.npz",
            test_path=tmp_path / "test.npz",
        )

    assert calls == [(47, torch, True)]


def test_source_training_serializes_risk_heads_and_validation_threshold() -> None:
    model = CausalTrafficModel(
        numeric_dim=2,
        vocab_size=4,
        d_model=16,
        domain_dim=4,
        layers=1,
        dropout=0.0,
        mamba_cls=_FakeMamba,
    )
    rng = np.random.default_rng(5)
    event_lengths = np.asarray([2, 1, 0, 3, 2, 1, 0, 2], dtype=np.int64)
    event_offsets = np.concatenate([[0], np.cumsum(event_lengths)])
    numeric = np.abs(rng.normal(size=(event_offsets[-1], 2))).astype(np.float32)
    data = {
        "numeric": numeric,
        "domain_ids": np.zeros(event_offsets[-1], dtype=np.int64),
        "time_deltas": np.zeros((event_offsets[-1], 1), dtype=np.float32),
        "byte_features": np.log1p(numeric),
        "event_offsets": event_offsets,
        "gct_features": np.zeros((8, 4), dtype=np.float32),
        "scm_features": np.zeros((8, 1), dtype=np.float32),
        "te_features": np.zeros((8, 1), dtype=np.float32),
        "labels": np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.float32),
        "terminal_ids": np.asarray(["n1", "n1", "n2", "n2", "p1", "p1", "p2", "p2"]),
    }

    descriptors = predict_descriptor_arrays(
        model, data, batch_size=3, device=torch.device("cpu"), torch=torch
    )
    probabilities = classifier_probabilities(
        model, data, batch_size=3, device=torch.device("cpu"), torch=torch
    )
    features = encoder_features(
        model, data, batch_size=3, device=torch.device("cpu"), torch=torch
    )

    assert descriptors["gct"].shape == (8, 4)
    assert probabilities.shape == (8,)
    assert features.shape == (8, 16)

    serialized, threshold = fit_source_risk_heads(
        model,
        data,
        data,
        batch_size=4,
        device=torch.device("cpu"),
        torch=torch,
    )

    assert set(serialized) == {"gct", "scm", "te"}
    assert all(head["l2_coefficient"] == pytest.approx(1e-3) for head in serialized.values())
    assert 0.0 <= threshold <= 1.0
