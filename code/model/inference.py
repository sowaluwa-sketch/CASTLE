from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sklearn.linear_model import LogisticRegression

from preprocessing.config import ExperimentConfig
from preprocessing.data import load_npz_dataset

from .causal import CAUSAL_KEYS
from .metrics import (
    aggregate_session_scores,
    session_metrics,
    session_window_weights,
    write_session_predictions,
)
from .profile import profile_torch_model, write_efficiency_csv, write_efficiency_json
from .train import (
    _batch_inputs,
    _deployment_inputs,
    _loader,
    ensure_processed,
    seed_everything,
    select_threshold,
)


@dataclass(frozen=True)
class LogisticRiskHead:
    coefficients: np.ndarray
    intercept: float
    l2_coefficient: float

    def probabilities(self, descriptors: np.ndarray) -> np.ndarray:
        values = np.asarray(descriptors, dtype=np.float64)
        logits = values @ np.asarray(self.coefficients, dtype=np.float64) + self.intercept
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))

    def to_dict(self) -> dict[str, object]:
        return {
            "coefficients": np.asarray(self.coefficients, dtype=float).tolist(),
            "intercept": float(self.intercept),
            "l2_coefficient": float(self.l2_coefficient),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "LogisticRiskHead":
        return cls(
            coefficients=np.asarray(payload["coefficients"], dtype=np.float64),
            intercept=float(payload["intercept"]),
            l2_coefficient=float(payload["l2_coefficient"]),
        )


def fit_risk_heads(
    descriptors: Mapping[str, np.ndarray],
    labels: np.ndarray,
    session_ids: np.ndarray,
    *,
    l2_coefficient: float = 1e-3,
) -> dict[str, LogisticRiskHead]:
    if l2_coefficient <= 0:
        raise ValueError("l2_coefficient must be positive")
    expected = np.asarray(labels, dtype=float).reshape(-1)
    sessions = np.asarray(session_ids).astype(str)
    if len(expected) != len(sessions) or len(set((expected >= 0.5).astype(int))) != 2:
        raise ValueError("Risk-head fitting requires aligned binary source labels and sessions")
    weights = session_window_weights(sessions)
    heads = {}
    for key in CAUSAL_KEYS:
        values = np.asarray(descriptors[key], dtype=np.float64)
        if values.ndim != 2 or len(values) != len(expected):
            raise ValueError(f"{key} predictions must have shape [windows, dimensions]")
        estimator = LogisticRegression(
            C=1.0 / l2_coefficient,
            solver="lbfgs",
            max_iter=1000,
            random_state=0,
        )
        estimator.fit(values, (expected >= 0.5).astype(int), sample_weight=weights)
        heads[key] = LogisticRiskHead(
            coefficients=estimator.coef_[0].astype(np.float64),
            intercept=float(estimator.intercept_[0]),
            l2_coefficient=float(l2_coefficient),
        )
    return heads


def apply_risk_heads(
    heads: Mapping[str, LogisticRiskHead],
    descriptors: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    if set(heads) != set(CAUSAL_KEYS):
        raise ValueError(f"risk heads must contain exactly {CAUSAL_KEYS}")
    risks = {key: heads[key].probabilities(descriptors[key]) for key in CAUSAL_KEYS}
    return np.max(np.column_stack([risks[key] for key in CAUSAL_KEYS]), axis=1), risks


def select_zero_shot_threshold(session_ids, labels, probabilities) -> float:
    _, session_labels, session_probabilities = aggregate_session_scores(
        session_ids, labels, probabilities
    )
    return select_threshold(session_labels, session_probabilities)[0]


def select_calibration_session_ids(
    session_ids,
    labels,
    *,
    shots_per_class: int,
    seed: int,
) -> tuple[str, ...]:
    if shots_per_class < 1:
        raise ValueError("shots_per_class must be positive")
    ids, session_labels, _ = aggregate_session_scores(
        session_ids, labels, np.zeros(len(labels), dtype=float)
    )
    rng = random.Random(seed)
    selected = []
    for target in (0, 1):
        candidates = [
            session_id
            for session_id, label in zip(ids, session_labels)
            if int(label) == target
        ]
        if len(candidates) < shots_per_class:
            raise ValueError(
                f"Few-shot calibration requires {shots_per_class} target sessions for class {target}"
            )
        rng.shuffle(candidates)
        selected.extend(candidates[:shots_per_class])
    rng.shuffle(selected)
    return tuple(selected)


def validate_disjoint_sessions(calibration_session_ids, test_session_ids) -> None:
    overlap = set(map(str, calibration_session_ids)) & set(map(str, test_session_ids))
    if overlap:
        raise ValueError(f"Calibration/test session overlap: {sorted(overlap)[:5]}")


def run_score(
    config: ExperimentConfig,
    *,
    checkpoint: str | Path | None = None,
    split: str = "test",
    data_path: str | Path | None = None,
    output: str | Path | None = None,
) -> dict[str, Any]:
    torch = _require_torch()
    processed, _ = ensure_processed(config)
    data = load_npz_dataset(data_path or processed / f"{split}.npz")
    device = _device(config.train.device, torch)
    model, payload = _load_model(config, checkpoint, device, torch)
    serialized_heads = payload.get("risk_heads")
    if not serialized_heads:
        raise ValueError("Checkpoint has no source-fitted zero-shot risk heads")
    heads = {
        key: LogisticRiskHead.from_dict(serialized_heads[key]) for key in CAUSAL_KEYS
    }
    descriptors = predict_descriptor_arrays(
        model, data, config.train.batch_size, device, torch
    )
    zero_shot, risks = apply_risk_heads(heads, descriptors)
    classifier = classifier_probabilities(
        model, data, config.train.batch_size, device, torch
    )
    threshold = float(payload.get("zero_shot_threshold", 0.5))
    output_path = Path(output) if output else Path(config.train.output_dir) / "zero_shot_scores.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "session_id",
                "start_time",
                "label",
                "classifier_probability",
                "zero_shot_probability",
                "risk_gct",
                "risk_scm",
                "risk_te",
            ],
        )
        writer.writeheader()
        for index in range(len(data["labels"])):
            writer.writerow(
                {
                    "session_id": str(data["terminal_ids"][index]),
                    "start_time": str(data.get("start_times", np.arange(len(data["labels"])))[index]),
                    "label": float(data["labels"][index]),
                    "classifier_probability": float(classifier[index]),
                    "zero_shot_probability": float(zero_shot[index]),
                    "risk_gct": float(risks["gct"][index]),
                    "risk_scm": float(risks["scm"][index]),
                    "risk_te": float(risks["te"][index]),
                }
            )
    metrics = {
        "classifier": session_metrics(
            data["terminal_ids"], data["labels"], classifier, threshold=0.5
        ).to_dict(),
        "zero_shot": session_metrics(
            data["terminal_ids"], data["labels"], zero_shot, threshold=threshold
        ).to_dict(),
        "zero_shot_threshold": threshold,
        "windows": int(len(data["labels"])),
        "sessions": int(len(set(data["terminal_ids"].astype(str).tolist()))),
        "split": split,
    }
    metrics_path = output_path.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output_path), "metrics": str(metrics_path), **metrics}, indent=2))
    return metrics


def run_probe(
    config: ExperimentConfig,
    *,
    calibration_path: str | Path,
    test_path: str | Path,
    checkpoint: str | Path | None = None,
    output_dir: str | Path | None = None,
    shots_per_class: int = 8,
    epochs: int = 80,
    lr: float = 1e-3,
) -> dict[str, Any]:
    torch = _require_torch()
    seed_everything(
        config.train.seed,
        torch,
        deterministic=config.train.deterministic,
    )
    calibration = load_npz_dataset(calibration_path)
    test = load_npz_dataset(test_path)
    validate_disjoint_sessions(calibration["terminal_ids"], test["terminal_ids"])
    device = _device(config.train.device, torch)
    model, _ = _load_model(config, checkpoint, device, torch)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    calibration_features = encoder_features(
        model, calibration, config.train.batch_size, device, torch
    )
    test_features = encoder_features(model, test, config.train.batch_size, device, torch)
    selected_sessions = select_calibration_session_ids(
        calibration["terminal_ids"],
        calibration["labels"],
        shots_per_class=shots_per_class,
        seed=config.train.seed,
    )
    selected_mask_np = np.isin(calibration["terminal_ids"].astype(str), selected_sessions)
    selected = torch.tensor(selected_mask_np, dtype=torch.bool, device=device)
    labels = torch.tensor(calibration["labels"], dtype=torch.float32, device=device)
    weights = torch.tensor(
        session_window_weights(calibration["terminal_ids"]),
        dtype=torch.float32,
        device=device,
    )
    probe = torch.nn.Linear(calibration_features.shape[1], 1).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=config.train.weight_decay)
    history = []
    for epoch in range(1, epochs + 1):
        probe.train()
        optimizer.zero_grad(set_to_none=True)
        logits = probe(calibration_features[selected]).squeeze(-1)
        per_window = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, labels[selected], reduction="none"
        )
        selected_weights = weights[selected]
        loss = (per_window * selected_weights).sum() / selected_weights.sum().clamp_min(1e-8)
        loss.backward()
        optimizer.step()
        history.append({"epoch": epoch, "loss": float(loss.detach().cpu())})
    probe.eval()
    with torch.no_grad():
        calibration_probabilities = torch.sigmoid(
            probe(calibration_features).squeeze(-1)
        ).cpu().numpy()
        test_probabilities = torch.sigmoid(probe(test_features).squeeze(-1)).cpu().numpy()
    threshold = select_zero_shot_threshold(
        calibration["terminal_ids"][selected_mask_np],
        calibration["labels"][selected_mask_np],
        calibration_probabilities[selected_mask_np],
    )
    out_dir = Path(output_dir) if output_dir else Path(config.train.output_dir) / "probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "probe": probe.state_dict(),
            "selected_sessions": list(selected_sessions),
            "threshold": threshold,
        },
        out_dir / "probe_head.pt",
    )
    (out_dir / "probe_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    metrics = write_session_predictions(
        out_dir / "probe_predictions.csv",
        test["terminal_ids"],
        test["labels"],
        test_probabilities,
        threshold=threshold,
    )
    result = {
        "output_dir": str(out_dir),
        "shots_per_class": shots_per_class,
        "calibration_sessions": len(selected_sessions),
        "threshold": threshold,
        "test": metrics.to_dict(),
    }
    print(json.dumps(result, indent=2))
    return result


def run_profile(
    config: ExperimentConfig,
    *,
    checkpoint: str | Path | None = None,
    split: str = "test",
    data_path: str | Path | None = None,
    output: str | Path | None = None,
) -> dict[str, Any]:
    torch = _require_torch()
    processed, _ = ensure_processed(config)
    data = load_npz_dataset(data_path or processed / f"{split}.npz")
    device = _device(config.train.device, torch)
    model, _ = _load_model(config, checkpoint, device, torch)
    probabilities = classifier_probabilities(model, data, 1, device, torch)
    metrics = session_metrics(data["terminal_ids"], data["labels"], probabilities)
    batches = []
    for batch in _loader(data, 1, torch, shuffle=False):
        inputs, _, _ = _batch_inputs(batch, device)
        batches.append(_deployment_inputs(inputs))
    efficiency = profile_torch_model(
        model,
        batches,
        torch,
        model_name="CASTLE",
        accuracy=metrics.accuracy,
        f1=metrics.f1,
    )
    output_path = Path(output) if output else Path(config.train.output_dir) / "efficiency.json"
    write_efficiency_json(output_path, efficiency)
    write_efficiency_csv(output_path.with_suffix(".csv"), [efficiency])
    result = {"split": split, "metrics": metrics.to_dict(), "efficiency": efficiency.to_dict()}
    print(json.dumps(result, indent=2))
    return result


def predict_descriptor_arrays(model, data, batch_size: int, device, torch) -> dict[str, np.ndarray]:
    values = {key: [] for key in CAUSAL_KEYS}
    model.eval()
    with torch.no_grad():
        for batch in _loader(data, batch_size, torch, shuffle=False):
            inputs, _, _ = _batch_inputs(batch, device)
            outputs = model(**_deployment_inputs(inputs))
            for key in CAUSAL_KEYS:
                values[key].append(outputs["causal_preds"][key].detach().cpu().numpy())
    return {key: np.concatenate(chunks, axis=0) for key, chunks in values.items()}


def classifier_probabilities(model, data, batch_size: int, device, torch) -> np.ndarray:
    probabilities = []
    model.eval()
    with torch.no_grad():
        for batch in _loader(data, batch_size, torch, shuffle=False):
            inputs, _, _ = _batch_inputs(batch, device)
            outputs = model(**_deployment_inputs(inputs))
            probabilities.append(torch.sigmoid(outputs["logits"]).detach().cpu().numpy())
    return np.concatenate(probabilities, axis=0)


def encoder_features(model, data, batch_size: int, device, torch):
    features = []
    model.eval()
    with torch.no_grad():
        for batch in _loader(data, batch_size, torch, shuffle=False):
            inputs, _, _ = _batch_inputs(batch, device)
            outputs = model(**_deployment_inputs(inputs))
            features.append(outputs["pooled"])
    return torch.cat(features, dim=0)


def _load_model(config: ExperimentConfig, checkpoint: str | Path | None, device, torch):
    from .model import CausalTrafficModel

    checkpoint_path = Path(checkpoint) if checkpoint else Path(config.train.output_dir) / "best_model.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    try:
        payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        payload = torch.load(checkpoint_path, map_location=device)
    artifacts = payload["artifacts"]
    model_cfg = payload.get("config", {}).get("model", {})
    model = CausalTrafficModel(
        numeric_dim=len(artifacts["numeric_cols"]),
        vocab_size=len(artifacts["domain_vocab"]),
        d_model=int(model_cfg.get("d_model", config.model.d_model)),
        domain_dim=int(model_cfg.get("domain_dim", config.model.domain_dim)),
        layers=int(model_cfg.get("layers", config.model.layers)),
        dropout=float(model_cfg.get("dropout", config.model.dropout)),
        causal_hidden=int(model_cfg.get("causal_hidden", config.model.causal_hidden)),
        causal_weights={
            "gct": float(model_cfg.get("gct_weight", config.model.gct_weight)),
            "scm": float(model_cfg.get("scm_weight", config.model.scm_weight)),
            "te": float(model_cfg.get("te_weight", config.model.te_weight)),
        },
        encoder_type=str(model_cfg.get("encoder_type", config.model.encoder_type)),
        causal_order=str(model_cfg.get("causal_order", config.model.causal_order)),
    ).to(device)
    model.load_state_dict(payload["model"])
    return model, payload


def _device(name: str, torch):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _require_torch():
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "PyTorch is required. Install with: python -m pip install -r requirements.txt"
        ) from exc
    return torch
