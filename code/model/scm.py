from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


SCM_GROUPS = ("social", "cdn", "search", "blog", "news", "map")
SCM_VERSION = "scalar-gbdt-crossfit-v2"
SCM_HISTORY = 3
SCM_TREES = 100
SCM_DEPTH = 3
SCM_VARIANCE_EPSILON = 1e-8
SCM_NORMALIZATION_EPSILON = 1e-6
SCM_EFFECT_DELTA = 1e-6

DEFAULT_SERVICE_RULES: dict[str, tuple[str, ...]] = {
    "social": ("mastodon", "twitter", "x.com", "facebook", "instagram", "social"),
    "cdn": ("cdn", "cloudflare", "cloudfront", "akamai", "fastly", "static"),
    "search": ("google", "bing", "baidu", "duckduckgo", "search"),
    "blog": ("wordpress", "medium.com", "blog", "substack"),
    "news": ("news", "reuters", "apnews", "bbc", "cnn"),
    "map": ("mapbox", "maps.", "openstreetmap", "amap", "map."),
}


@dataclass(frozen=True)
class SCMChannels:
    q_down: np.ndarray
    p_up_next: np.ndarray
    context: np.ndarray

    def __post_init__(self) -> None:
        q = np.asarray(self.q_down)
        p = np.asarray(self.p_up_next)
        context = np.asarray(self.context)
        if q.ndim != 2:
            raise ValueError("q_down must have shape [windows, steps]")
        if p.shape != q.shape:
            raise ValueError("p_up_next must have shape [windows, steps]")
        if context.ndim != 3 or context.shape[:2] != q.shape:
            raise ValueError("context must have shape [windows, steps, features]")
        if context.shape[-1] < 1:
            raise ValueError("context requires at least one feature")


@dataclass(frozen=True)
class GradientBoostedModel:
    initial: float
    learning_rate: float
    trees: tuple[dict[str, object], ...]

    def predict(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=np.float64)
        prediction = np.full(len(x), self.initial, dtype=np.float64)
        for tree in self.trees:
            prediction += self.learning_rate * _predict_tree(tree, x)
        return prediction

    def to_dict(self) -> dict[str, object]:
        return {
            "initial": self.initial,
            "learning_rate": self.learning_rate,
            "trees": list(self.trees),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "GradientBoostedModel":
        return cls(
            initial=float(payload["initial"]),
            learning_rate=float(payload["learning_rate"]),
            trees=tuple(dict(tree) for tree in payload["trees"]),
        )


@dataclass(frozen=True)
class SCMArtifacts:
    q_model: GradientBoostedModel
    p_model: GradientBoostedModel
    epsilon: float
    context_dim: int
    n_estimators: int
    max_depth: int
    fold_sessions: tuple[dict[str, tuple[str, ...]], ...]
    fingerprint: str
    delta: float = SCM_EFFECT_DELTA
    normalization: dict[str, float] | None = None

    def to_manifest(self) -> dict[str, object]:
        return {
            "version": SCM_VERSION,
            "epsilon": self.epsilon,
            "delta": self.delta,
            "context_dim": self.context_dim,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "q_model": self.q_model.to_dict(),
            "p_model": self.p_model.to_dict(),
            "normalization": self.normalization or {},
            "fold_sessions": [
                {
                    "fit_sessions": list(fold["fit_sessions"]),
                    "predict_sessions": list(fold["predict_sessions"]),
                }
                for fold in self.fold_sessions
            ],
            "fingerprint": self.fingerprint,
        }


def service_group_id(
    domain: object,
    rules: Mapping[str, Sequence[str]] | None = None,
) -> int:
    value = str(domain).strip().lower()
    if not value:
        return -1
    configured = rules or DEFAULT_SERVICE_RULES
    for index, group in enumerate(SCM_GROUPS):
        patterns = configured.get(group, ())
        if any(_domain_pattern_matches(value, pattern) for pattern in patterns if str(pattern).strip()):
            return index
    return -1


def parse_service_group_rules(values: Sequence[object]) -> dict[str, tuple[str, ...]]:
    rules = {group: tuple(patterns) for group, patterns in DEFAULT_SERVICE_RULES.items()}
    for raw in values:
        text = str(raw).strip()
        if not text:
            continue
        if "=" not in text:
            raise ValueError(f"Invalid service group rule {text!r}; expected group=pattern|pattern")
        group, patterns = text.split("=", 1)
        group = group.strip().lower()
        if group not in SCM_GROUPS:
            raise ValueError(f"Unknown SCM service group {group!r}")
        parsed = tuple(item.strip().lower() for item in patterns.split("|") if item.strip())
        if not parsed:
            raise ValueError(f"SCM service group {group!r} has no patterns")
        rules[group] = parsed
    return rules


def fit_scm_normalization(
    q: np.ndarray,
    p: np.ndarray,
    q_down: np.ndarray,
    p_up: np.ndarray,
) -> dict[str, float]:
    values = {
        "q": np.log1p(np.clip(_two_dimensional(q, "q"), 0.0, None)),
        "p": np.log1p(np.clip(_two_dimensional(p, "p"), 0.0, None)),
        "q_down": np.log1p(np.clip(_two_dimensional(q_down, "q_down"), 0.0, None)),
        "p_up": np.log1p(np.clip(_two_dimensional(p_up, "p_up"), 0.0, None)),
    }
    return {
        f"{name}_{stat}": float(getattr(array, stat)())
        for name, array in values.items()
        for stat in ("mean", "std")
    }


def build_scm_channels(
    up_bytes: np.ndarray,
    down_bytes: np.ndarray,
    domain_types: np.ndarray,
    service_group_ids: np.ndarray | None = None,
    active_flow_count: np.ndarray | None = None,
    *,
    history: int = SCM_HISTORY,
    normalization: Mapping[str, float] | None = None,
) -> SCMChannels:
    del service_group_ids, active_flow_count
    up = _two_dimensional(up_bytes, "up_bytes")
    down = _two_dimensional(down_bytes, "down_bytes")
    types = np.asarray(domain_types, dtype=np.int64)
    if not (up.shape == down.shape == types.shape):
        raise ValueError("SCM channel inputs must have identical [windows, bins] shapes")
    q = np.where(types == 1, np.clip(up + down, 0.0, None), 0.0)
    p = np.where(types == 2, np.clip(up + down, 0.0, None), 0.0)
    q_down = np.where(types == 1, np.clip(down, 0.0, None), 0.0)
    p_up = np.where(types == 2, np.clip(up, 0.0, None), 0.0)
    n_q = (types == 1).astype(np.float64)
    n_p = (types == 2).astype(np.float64)
    return build_aggregated_scm_channels(
        q,
        p,
        q_down,
        p_up,
        n_q,
        n_p,
        history=history,
        normalization=normalization,
    )


def build_aggregated_scm_channels(
    q: np.ndarray,
    p: np.ndarray,
    q_down: np.ndarray,
    p_up: np.ndarray,
    q_count: np.ndarray,
    p_count: np.ndarray,
    *,
    history: int = SCM_HISTORY,
    normalization: Mapping[str, float] | None = None,
) -> SCMChannels:
    q_raw = _two_dimensional(q, "q")
    p_raw = _two_dimensional(p, "p")
    q_down_raw = _two_dimensional(q_down, "q_down")
    p_up_raw = _two_dimensional(p_up, "p_up")
    n_q = _two_dimensional(q_count, "q_count")
    n_p = _two_dimensional(p_count, "p_count")
    if not (
        q_raw.shape
        == p_raw.shape
        == q_down_raw.shape
        == p_up_raw.shape
        == n_q.shape
        == n_p.shape
    ):
        raise ValueError("Aggregated SCM channels must share [windows, bins] shape")
    if history < 1 or q_raw.shape[1] <= history + 1:
        raise ValueError("SCM context is too short for the requested history")
    stats = dict(
        normalization
        or fit_scm_normalization(q_raw, p_raw, q_down_raw, p_up_raw)
    )
    q_values = _standardize(q_raw, stats["q_mean"], stats["q_std"])
    p_values = _standardize(p_raw, stats["p_mean"], stats["p_std"])
    q_down_values = _standardize(
        q_down_raw, stats["q_down_mean"], stats["q_down_std"]
    )
    p_up_values = _standardize(
        p_up_raw, stats["p_up_mean"], stats["p_up_std"]
    )
    bins = q_values.shape[1]
    current_indices = np.arange(history, bins - 1)
    context_parts = []
    for lag in range(1, history + 1):
        indices = current_indices - lag
        context_parts.extend(
            [q_values[:, indices], p_values[:, indices], n_q[:, indices], n_p[:, indices]]
        )
    context = np.stack(context_parts, axis=-1)
    return SCMChannels(
        q_down=q_down_values[:, current_indices],
        p_up_next=p_up_values[:, current_indices + 1],
        context=context,
    )


def fit_grouped_scm(
    channels: SCMChannels,
    session_ids: Sequence[object],
    *,
    folds: int = 5,
    n_estimators: int = SCM_TREES,
    max_depth: int = SCM_DEPTH,
    epsilon: float = SCM_VARIANCE_EPSILON,
    seed: int = 13,
    normalization: Mapping[str, float] | None = None,
) -> tuple[np.ndarray, SCMArtifacts]:
    tau, _, _, artifacts = fit_grouped_scm_with_residuals(
        channels,
        session_ids,
        folds=folds,
        n_estimators=n_estimators,
        max_depth=max_depth,
        epsilon=epsilon,
        seed=seed,
        normalization=normalization,
    )
    return tau, artifacts


def fit_grouped_scm_with_residuals(
    channels: SCMChannels,
    session_ids: Sequence[object],
    *,
    folds: int = 5,
    n_estimators: int = SCM_TREES,
    max_depth: int = SCM_DEPTH,
    epsilon: float = SCM_VARIANCE_EPSILON,
    seed: int = 13,
    normalization: Mapping[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, SCMArtifacts]:
    sessions = np.asarray([str(value) for value in session_ids])
    if len(sessions) != channels.q_down.shape[0]:
        raise ValueError("session_ids must contain one value per window")
    unique_sessions = np.asarray(sorted(set(sessions.tolist())))
    if folds < 2 or len(unique_sessions) < folds:
        raise ValueError(f"Grouped SCM fitting requires at least {folds} training sessions")
    rng = np.random.default_rng(seed)
    shuffled = np.array(unique_sessions, copy=True)
    rng.shuffle(shuffled)
    predict_groups = [tuple(sorted(values.tolist())) for values in np.array_split(shuffled, folds)]
    q_prediction = np.zeros_like(channels.q_down, dtype=np.float64)
    p_prediction = np.zeros_like(channels.p_up_next, dtype=np.float64)
    fold_rows: list[dict[str, tuple[str, ...]]] = []
    all_sessions = set(unique_sessions.tolist())
    for fold_index, predict_sessions in enumerate(predict_groups):
        predict_set = set(predict_sessions)
        fit_sessions = tuple(sorted(all_sessions - predict_set))
        fit_mask = np.isin(sessions, fit_sessions)
        predict_mask = np.isin(sessions, predict_sessions)
        q_model, p_model = _fit_nuisance(
            channels,
            fit_mask,
            n_estimators=n_estimators,
            max_depth=max_depth,
            seed=seed + fold_index,
        )
        q_prediction[predict_mask], p_prediction[predict_mask] = _predict_nuisance(
            channels.context[predict_mask], q_model, p_model
        )
        fold_rows.append({"fit_sessions": fit_sessions, "predict_sessions": predict_sessions})
    q_residual = channels.q_down - q_prediction
    p_residual = channels.p_up_next - p_prediction
    tau = residual_tau(
        q_residual,
        p_residual,
        epsilon=epsilon,
        delta=SCM_EFFECT_DELTA,
    )
    full_mask = np.ones(len(sessions), dtype=bool)
    q_model, p_model = _fit_nuisance(
        channels,
        full_mask,
        n_estimators=n_estimators,
        max_depth=max_depth,
        seed=seed,
    )
    payload = {
        "version": SCM_VERSION,
        "epsilon": float(epsilon),
        "delta": SCM_EFFECT_DELTA,
        "context_dim": int(channels.context.shape[-1]),
        "n_estimators": int(n_estimators),
        "max_depth": int(max_depth),
        "q_model": q_model.to_dict(),
        "p_model": p_model.to_dict(),
        "normalization": dict(normalization or {}),
        "fold_sessions": fold_rows,
    }
    fingerprint = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    artifacts = SCMArtifacts(
        q_model=q_model,
        p_model=p_model,
        epsilon=float(epsilon),
        context_dim=int(channels.context.shape[-1]),
        n_estimators=int(n_estimators),
        max_depth=int(max_depth),
        fold_sessions=tuple(fold_rows),
        fingerprint=fingerprint,
        delta=SCM_EFFECT_DELTA,
        normalization=dict(normalization or {}),
    )
    return tau, q_residual.astype(np.float32), p_residual.astype(np.float32), artifacts


def apply_scm_model(channels: SCMChannels, artifacts: SCMArtifacts) -> np.ndarray:
    tau, _, _ = apply_scm_model_with_residuals(channels, artifacts)
    return tau


def apply_scm_model_with_residuals(
    channels: SCMChannels,
    artifacts: SCMArtifacts,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if channels.context.shape[-1] != artifacts.context_dim:
        raise ValueError("SCM context dimension does not match fitted artifacts")
    q_prediction, p_prediction = _predict_nuisance(
        channels.context, artifacts.q_model, artifacts.p_model
    )
    q_residual = channels.q_down - q_prediction
    p_residual = channels.p_up_next - p_prediction
    tau = residual_tau(
        q_residual,
        p_residual,
        epsilon=artifacts.epsilon,
        delta=artifacts.delta,
    )
    return tau, q_residual.astype(np.float32), p_residual.astype(np.float32)


def residual_tau(
    q_residual: np.ndarray,
    p_residual: np.ndarray,
    *,
    epsilon: float = SCM_VARIANCE_EPSILON,
    delta: float = SCM_EFFECT_DELTA,
) -> np.ndarray:
    q = np.asarray(q_residual, dtype=np.float64)
    p = np.asarray(p_residual, dtype=np.float64)
    if q.shape != p.shape or q.ndim != 2:
        raise ValueError("SCM residuals must share [windows, steps] shape")
    numerator = np.sum(q * p, axis=1)
    denominator = np.sum(np.square(q), axis=1)
    valid = np.var(q, axis=1) >= epsilon
    tau = np.zeros(len(q), dtype=np.float64)
    tau[valid] = numerator[valid] / (denominator[valid] + float(delta))
    return np.nan_to_num(tau[:, None], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _fit_nuisance(
    channels: SCMChannels,
    window_mask: np.ndarray,
    *,
    n_estimators: int,
    max_depth: int,
    seed: int,
) -> tuple[GradientBoostedModel, GradientBoostedModel]:
    x = channels.context[window_mask].reshape(-1, channels.context.shape[-1])
    q = channels.q_down[window_mask].reshape(-1)
    p = channels.p_up_next[window_mask].reshape(-1)
    if not len(x):
        raise ValueError("SCM nuisance fold contains no fit rows")
    return (
        _fit_gradient_boosted(x, q, n_estimators, max_depth, seed),
        _fit_gradient_boosted(x, p, n_estimators, max_depth, seed + 100_003),
    )


def _fit_gradient_boosted(
    features: np.ndarray,
    target: np.ndarray,
    n_estimators: int,
    max_depth: int,
    seed: int,
) -> GradientBoostedModel:
    estimator = GradientBoostingRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=seed,
        loss="squared_error",
    )
    estimator.fit(features, target)
    initial = float(np.asarray(estimator.init_.constant_).reshape(-1)[0])
    trees = tuple(_serialize_tree(item[0].tree_) for item in estimator.estimators_)
    return GradientBoostedModel(initial, float(estimator.learning_rate), trees)


def _predict_nuisance(
    context: np.ndarray,
    q_model: GradientBoostedModel,
    p_model: GradientBoostedModel,
) -> tuple[np.ndarray, np.ndarray]:
    flat = context.reshape(-1, context.shape[-1])
    shape = context.shape[:2]
    return q_model.predict(flat).reshape(shape), p_model.predict(flat).reshape(shape)


def _serialize_tree(tree) -> dict[str, object]:
    return {
        "children_left": tree.children_left.astype(int).tolist(),
        "children_right": tree.children_right.astype(int).tolist(),
        "feature": tree.feature.astype(int).tolist(),
        "threshold": tree.threshold.astype(float).tolist(),
        "value": tree.value[:, 0, 0].astype(float).tolist(),
    }


def _predict_tree(tree: Mapping[str, object], features: np.ndarray) -> np.ndarray:
    left = np.asarray(tree["children_left"], dtype=np.int64)
    right = np.asarray(tree["children_right"], dtype=np.int64)
    split_feature = np.asarray(tree["feature"], dtype=np.int64)
    threshold = np.asarray(tree["threshold"], dtype=np.float64)
    value = np.asarray(tree["value"], dtype=np.float64)
    output = np.empty(len(features), dtype=np.float64)
    for row, sample in enumerate(features):
        node = 0
        while left[node] != right[node]:
            node = left[node] if sample[split_feature[node]] <= threshold[node] else right[node]
        output[row] = value[node]
    return output


def _two_dimensional(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must have shape [windows, bins]")
    return array


def _standardize(values: np.ndarray, mean: float, std: float) -> np.ndarray:
    return (
        np.log1p(np.clip(values, 0.0, None)) - float(mean)
    ) / (float(std) + SCM_NORMALIZATION_EPSILON)


def _domain_pattern_matches(domain: str, pattern: object) -> bool:
    needle = str(pattern).strip().lower()
    if not needle:
        return False
    if needle == "x.com":
        return domain == needle or domain.endswith(f".{needle}")
    return needle in domain
