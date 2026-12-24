from __future__ import annotations

import numpy as np
from scipy.special import digamma


TE_HISTORY = 3
TE_NEIGHBORS = 5
TE_SURROGATES = 20
TE_VARIANCE_EPSILON = 1e-8


def surrogate_shifts(
    sequence_length: int,
    *,
    history: int = TE_HISTORY,
    count: int = TE_SURROGATES,
) -> tuple[int, ...]:
    candidates = tuple(range(int(history) + 1, int(sequence_length)))
    if count < 1 or len(candidates) < count:
        raise ValueError("sequence is too short for the requested circular-shift surrogates")
    indices = np.linspace(0, len(candidates) - 1, num=count, dtype=int)
    return tuple(candidates[index] for index in indices)


def transfer_entropy_descriptor(
    source: np.ndarray,
    target: np.ndarray,
    *,
    history: int = TE_HISTORY,
    neighbors: int = TE_NEIGHBORS,
    surrogates: int = TE_SURROGATES,
    epsilon: float = TE_VARIANCE_EPSILON,
) -> np.ndarray:
    q = np.asarray(source, dtype=np.float64)
    p = np.asarray(target, dtype=np.float64)
    if q.ndim != 2 or p.shape != q.shape:
        raise ValueError("source and target must have identical [windows, bins] shapes")
    if history < 1 or neighbors < 1 or surrogates < 1:
        raise ValueError("history, neighbors and surrogates must be positive")
    shifts = surrogate_shifts(q.shape[1], history=history, count=surrogates)
    output = np.zeros((len(q), 1), dtype=np.float64)
    for row in range(len(q)):
        if np.var(q[row]) < epsilon or np.var(p[row]) < epsilon:
            continue
        observed = _history_cmi(q[row], p[row], history, neighbors)
        null_values = [
            _history_cmi(np.roll(q[row], shift), p[row], history, neighbors)
            for shift in shifts
        ]
        output[row, 0] = observed - float(np.mean(null_values))
    return np.nan_to_num(output, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _history_cmi(source: np.ndarray, target: np.ndarray, history: int, neighbors: int) -> float:
    stop = len(source) - 1
    starts = range(history - 1, stop)
    source_history = np.asarray(
        [source[index - history + 1 : index + 1] for index in starts],
        dtype=np.float64,
    )
    target_history = np.asarray(
        [target[index - history + 1 : index + 1] for index in starts],
        dtype=np.float64,
    )
    response = np.asarray([target[index + 1] for index in starts], dtype=np.float64)[:, None]
    if len(response) <= neighbors:
        raise ValueError("TE context has too few history-response tuples for k-neighbor CMI")
    return _knn_conditional_mutual_information(source_history, response, target_history, neighbors)


def _knn_conditional_mutual_information(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    neighbors: int,
) -> float:
    xz = np.concatenate([x, z], axis=1)
    yz = np.concatenate([y, z], axis=1)
    joint = np.concatenate([x, y, z], axis=1)
    joint_distance = _chebyshev_distances(joint)
    np.fill_diagonal(joint_distance, np.inf)
    radii = np.partition(joint_distance, neighbors - 1, axis=1)[:, neighbors - 1]
    strict_radii = np.nextafter(radii, 0.0)
    n_xz = _neighbor_counts(xz, strict_radii)
    n_yz = _neighbor_counts(yz, strict_radii)
    n_z = _neighbor_counts(z, strict_radii)
    estimate = digamma(neighbors) + np.mean(
        digamma(n_z + 1) - digamma(n_xz + 1) - digamma(n_yz + 1)
    )
    return float(estimate / np.log(2.0))


def _chebyshev_distances(values: np.ndarray) -> np.ndarray:
    return np.max(np.abs(values[:, None, :] - values[None, :, :]), axis=2)


def _neighbor_counts(values: np.ndarray, radii: np.ndarray) -> np.ndarray:
    distance = _chebyshev_distances(values)
    return (distance < radii[:, None]).sum(axis=1) - 1
