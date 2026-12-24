from __future__ import annotations

from collections.abc import Sequence

import numpy as np


GCT_LAGS = (1, 2, 5, 10)
GCT_VARIANCE_EPSILON = 1e-8


def granger_descriptors(
    source: np.ndarray,
    target: np.ndarray,
    lags: Sequence[int] = GCT_LAGS,
    *,
    epsilon: float = GCT_VARIANCE_EPSILON,
) -> np.ndarray:
    q = np.asarray(source, dtype=np.float64)
    p = np.asarray(target, dtype=np.float64)
    resolved_lags = tuple(int(value) for value in lags)
    if q.ndim != 2 or p.shape != q.shape:
        raise ValueError("source and target must have identical [windows, bins] shapes")
    if not resolved_lags or any(value < 1 for value in resolved_lags):
        raise ValueError("lags must contain positive integers")
    output = np.zeros((len(q), len(resolved_lags)), dtype=np.float64)
    valid_rows = (np.var(q, axis=1) >= epsilon) & (np.var(p, axis=1) >= epsilon)
    bins = q.shape[1]
    for column, lag in enumerate(resolved_lags):
        degrees = bins - 3 * lag - 1
        if degrees <= 0:
            raise ValueError(
                f"GCT denominator degrees of freedom must be positive for lag {lag}"
            )
        y, restricted, unrestricted = _lagged_design(q, p, lag)
        for row in np.flatnonzero(valid_rows):
            rss_r = _ols_rss(restricted[row], y[row])
            rss_u = _ols_rss(unrestricted[row], y[row])
            improvement = max((rss_r - rss_u) / lag, 0.0)
            statistic = improvement / (max(rss_u, float(epsilon)) / degrees)
            output[row, column] = np.log1p(statistic)
    return output.astype(np.float32)


def _lagged_design(
    source: np.ndarray,
    target: np.ndarray,
    lag: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bins = source.shape[1]
    y = target[:, lag:]
    p_lags = np.stack(
        [target[:, lag - step : bins - step] for step in range(1, lag + 1)],
        axis=-1,
    )
    q_lags = np.stack(
        [source[:, lag - step : bins - step] for step in range(1, lag + 1)],
        axis=-1,
    )
    intercept = np.ones((*y.shape, 1), dtype=np.float64)
    restricted = np.concatenate([intercept, p_lags], axis=-1)
    unrestricted = np.concatenate([restricted, q_lags], axis=-1)
    return y, restricted, unrestricted


def _ols_rss(design: np.ndarray, target: np.ndarray) -> float:
    coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
    residual = target - design @ coefficients
    return float(np.square(residual).sum())
