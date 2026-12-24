from __future__ import annotations

import numpy as np
import pytest
from scipy.special import digamma

import preprocessing.preprocessing as preprocessing_module
from model.gct import GCT_LAGS, granger_descriptors
from model.scm import (
    SCMChannels,
    build_aggregated_scm_channels,
    fit_grouped_scm,
    residual_tau,
)
from model.te import (
    TE_HISTORY,
    TE_NEIGHBORS,
    TE_SURROGATES,
    _knn_conditional_mutual_information,
    surrogate_shifts,
    transfer_entropy_descriptor,
)


def test_gct_uses_configured_lags_and_returns_four_values() -> None:
    rng = np.random.default_rng(7)
    source = rng.normal(size=(3, 60))
    target = np.roll(source, 1, axis=1) + rng.normal(scale=0.1, size=(3, 60))

    result = granger_descriptors(source, target)

    assert GCT_LAGS == (1, 2, 5, 10)
    assert result.shape == (3, 4)
    assert np.isfinite(result).all()


def test_gct_returns_zero_for_low_variance_input() -> None:
    source = np.ones((2, 60))
    target = np.arange(60, dtype=float)[None, :].repeat(2, axis=0)
    assert np.array_equal(granger_descriptors(source, target), np.zeros((2, 4)))


def test_scm_uses_scalar_gradient_boosted_cross_fitting() -> None:
    rng = np.random.default_rng(11)
    windows, steps, features = 20, 8, 12
    context = rng.normal(size=(windows, steps, features))
    q = 0.7 * context[..., 0] + rng.normal(scale=0.1, size=(windows, steps))
    p = 1.5 * q + 0.4 * context[..., 1] + rng.normal(scale=0.1, size=(windows, steps))
    sessions = [f"s{index // 2:02d}" for index in range(windows)]

    tau, artifacts = fit_grouped_scm(
        SCMChannels(q_down=q, p_up_next=p, context=context),
        sessions,
        folds=5,
        epsilon=1e-8,
        seed=13,
    )

    assert tau.shape == (windows, 1)
    assert len(artifacts.fold_sessions) == 5
    assert artifacts.n_estimators == 100
    assert artifacts.max_depth == 3
    for fold in artifacts.fold_sessions:
        assert set(fold["fit_sessions"]).isdisjoint(fold["predict_sessions"])


def test_scm_uses_total_streams_for_context_and_directional_streams_for_effect() -> None:
    q = np.asarray([[10, 20, 30, 40, 50, 60]], dtype=float)
    p = np.asarray([[70, 80, 90, 100, 110, 120]], dtype=float)
    q_down = np.asarray([[1, 2, 3, 4, 5, 6]], dtype=float)
    p_up = np.asarray([[7, 8, 9, 10, 11, 12]], dtype=float)
    counts = np.ones_like(q)
    normalization = {
        "q_mean": 0.0,
        "q_std": 1.0,
        "p_mean": 0.0,
        "p_std": 1.0,
        "q_down_mean": 0.0,
        "q_down_std": 1.0,
        "p_up_mean": 0.0,
        "p_up_std": 1.0,
    }

    channels = build_aggregated_scm_channels(
        q,
        p,
        q_down,
        p_up,
        counts,
        counts,
        history=1,
        normalization=normalization,
    )

    scale = 1.0 + 1e-6
    assert channels.context[0, 0, 0] == pytest.approx(np.log1p(q[0, 0]) / scale)
    assert channels.context[0, 0, 1] == pytest.approx(np.log1p(p[0, 0]) / scale)
    assert channels.q_down[0, 0] == pytest.approx(np.log1p(q_down[0, 1]) / scale)
    assert channels.p_up_next[0, 0] == pytest.approx(np.log1p(p_up[0, 2]) / scale)


def test_scm_effect_uses_delta_separately_from_variance_gate() -> None:
    q_residual = np.asarray([[1.0, 2.0]])
    p_residual = np.asarray([[2.0, 3.0]])

    result = residual_tau(q_residual, p_residual)

    assert result[0, 0] == pytest.approx(8.0 / (5.0 + 1e-6), abs=1e-9)


def test_te_uses_configured_histories_neighbors_and_surrogates() -> None:
    rng = np.random.default_rng(19)
    source = rng.normal(size=(2, 60))
    target = np.roll(source, 1, axis=1) + rng.normal(scale=0.2, size=(2, 60))

    shifts = surrogate_shifts(60)
    result = transfer_entropy_descriptor(source, target)

    assert (TE_HISTORY, TE_NEIGHBORS, TE_SURROGATES) == (3, 5, 20)
    assert len(shifts) == 20
    assert len(set(shifts)) == 20
    assert all(shift > TE_HISTORY for shift in shifts)
    assert result.shape == (2, 1)
    assert np.isfinite(result).all()


def test_te_returns_zero_for_low_variance_input() -> None:
    source = np.zeros((2, 60))
    target = np.arange(60, dtype=float)[None, :].repeat(2, axis=0)
    assert np.array_equal(transfer_entropy_descriptor(source, target), np.zeros((2, 1)))


def test_knn_cmi_returns_bits_from_source_standardized_coordinates() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(40, 1))
    z = rng.normal(size=(40, 1))
    y = x + 0.1 * rng.normal(size=(40, 1))
    neighbors = 5

    joint = np.concatenate([x, y, z], axis=1)
    joint_distance = np.max(np.abs(joint[:, None, :] - joint[None, :, :]), axis=2)
    np.fill_diagonal(joint_distance, np.inf)
    radii = np.partition(joint_distance, neighbors - 1, axis=1)[:, neighbors - 1]
    radii = np.nextafter(radii, 0.0)

    def counts(values):
        distance = np.max(np.abs(values[:, None, :] - values[None, :, :]), axis=2)
        return (distance < radii[:, None]).sum(axis=1) - 1

    expected = digamma(neighbors) + np.mean(
        digamma(counts(z) + 1)
        - digamma(counts(np.concatenate([x, z], axis=1)) + 1)
        - digamma(counts(np.concatenate([y, z], axis=1)) + 1)
    )
    expected /= np.log(2.0)

    assert expected > 0.0
    assert _knn_conditional_mutual_information(x, y, z, neighbors) == pytest.approx(expected)


def test_frozen_descriptor_path_populates_gct_and_te() -> None:
    source = np.linspace(0.0, 4.0, 60, dtype=np.float32)
    payload = {
        "causal_q_raw": np.stack([source, source + 0.5]),
        "causal_p_raw": np.stack([np.roll(source, 1), np.roll(source, 2)]),
    }
    normalization = {
        "q_mean": 0.0,
        "q_std": 1.0,
        "p_mean": 0.0,
        "p_std": 1.0,
    }

    preprocessing_module._apply_gct_te(payload, normalization, epsilon=1e-8)

    assert payload["gct_features"].shape == (2, 4)
    assert payload["te_features"].shape == (2, 1)
    assert np.isfinite(payload["gct_features"]).all()
    assert np.isfinite(payload["te_features"]).all()
