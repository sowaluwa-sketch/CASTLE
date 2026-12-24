from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from preprocessing.config import ExperimentConfig
from preprocessing.data import load_npz_dataset
from preprocessing.datasets import DEFAULT_DATASETS
from preprocessing.preprocessing import prepare_dataset

from .metrics import (
    EvaluationMetrics,
    aggregate_session_scores,
    evaluation_metrics,
    session_metrics,
    session_window_weights,
    write_session_predictions,
)
from .profile import profile_torch_model, write_efficiency_csv, write_efficiency_json


SOURCE_THRESHOLD = 0.5


def run_training(config: ExperimentConfig) -> dict[str, object]:
    torch = _require_torch()
    from .model import CausalTrafficLoss, CausalTrafficModel

    seed_everything(config.train.seed, torch, deterministic=config.train.deterministic)
    output = Path(config.train.output_dir)
    processed, artifacts = ensure_processed(config)
    train_data = load_npz_dataset(processed / "train.npz")
    val_data = load_npz_dataset(processed / "val.npz")
    test_data = load_npz_dataset(processed / "test.npz")
    device = _device(config.train.device, torch)
    model = CausalTrafficModel(
        numeric_dim=len(artifacts["numeric_cols"]),
        vocab_size=len(artifacts["domain_vocab"]),
        d_model=config.model.d_model,
        domain_dim=config.model.domain_dim,
        layers=config.model.layers,
        dropout=config.model.dropout,
        causal_hidden=config.model.causal_hidden,
        causal_weights=_causal_weights(config),
        encoder_type=config.model.encoder_type,
        causal_order=config.model.causal_order,
    ).to(device)
    loader_options = {
        "num_workers": config.train.dataloader_workers,
        "pin_memory": config.train.pin_memory,
    }
    train_loader = _loader(
        train_data,
        config.train.batch_size,
        torch,
        shuffle=True,
        persistent_workers=config.train.persistent_workers,
        **loader_options,
    )
    val_loader = _loader(
        val_data,
        config.train.batch_size,
        torch,
        shuffle=False,
        persistent_workers=False,
        **loader_options,
    )
    _fit_causal_normalization(model, train_data, torch)
    criterion = CausalTrafficLoss(config.model.lambda_causal, _causal_weights(config))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.train.lr, weight_decay=config.train.weight_decay
    )
    history = []
    stopper = EarlyStopping(config.train.early_stopping_patience)
    output.mkdir(parents=True, exist_ok=True)
    best_path = output / "best_model.pt"
    for epoch in range(1, config.train.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            inputs, labels, weights = _batch_inputs(batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(**inputs), labels, window_weights=weights)
            loss["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.gradient_clip_norm)
            optimizer.step()
            losses.append(float(loss["total"].detach().cpu()))
        val_labels, val_probabilities = _predict_with_labels(model, val_loader, device, torch)
        val_metrics = session_metrics(
            val_data["terminal_ids"],
            val_labels,
            val_probabilities,
            threshold=SOURCE_THRESHOLD,
        )
        row = {"epoch": epoch, "loss": float(np.mean(losses)), **val_metrics.to_dict()}
        history.append(row)
        print(f"epoch={epoch} loss={row['loss']:.4f} {val_metrics.format()}")
        if stopper.update(val_metrics.macro_f1, epoch):
            torch.save(
                {
                    "model": model.state_dict(),
                    "artifacts": artifacts,
                    "config": _config_to_jsonable(config),
                    "threshold": SOURCE_THRESHOLD,
                },
                best_path,
            )
        if stopper.should_stop:
            print(f"early_stop epoch={epoch} best_epoch={stopper.best_epoch}")
            break
    (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    checkpoint = _torch_load(best_path, device, torch)
    model.load_state_dict(checkpoint["model"])
    risk_heads, zero_shot_threshold = fit_source_risk_heads(
        model,
        train_data,
        val_data,
        batch_size=config.train.batch_size,
        device=device,
        torch=torch,
    )
    checkpoint["risk_heads"] = risk_heads
    checkpoint["zero_shot_threshold"] = zero_shot_threshold
    torch.save(checkpoint, best_path)
    test_loader = _loader(
        test_data,
        config.train.batch_size,
        torch,
        shuffle=False,
        persistent_workers=False,
        **loader_options,
    )
    probabilities = _predict(model, test_loader, device, torch)
    metrics = write_session_predictions(
        output / "test_predictions.csv",
        test_data["terminal_ids"],
        test_data["labels"],
        probabilities,
        threshold=SOURCE_THRESHOLD,
    )
    efficiency = _profile_castle(
        model,
        test_loader,
        device,
        torch,
        accuracy=metrics.accuracy,
        f1=metrics.f1,
    )
    write_efficiency_json(output / "efficiency.json", efficiency)
    write_efficiency_csv(output / "efficiency.csv", [efficiency])
    summary = {"metrics": metrics.to_dict(), "efficiency": efficiency.to_dict()}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"test {metrics.format()} latency_ms={efficiency.latency_ms:.4f} "
        f"throughput_windows_s={efficiency.throughput_windows_s:.4f} "
        f"parameters_m={efficiency.parameters_m:.4f}"
    )
    return summary


def ensure_processed(config: ExperimentConfig, *, force: bool = False) -> tuple[Path, dict[str, object]]:
    dataset_name = config.data.dataset.lower()
    if dataset_name in {"dext", "hext"}:
        raise ValueError(f"{dataset_name} is an evaluation-only dataset")
    processed = Path(config.train.output_dir) / "processed"
    required = [processed / f"{split}.npz" for split in ("train", "val", "test")]
    artifacts_path = processed / "artifacts.json"
    if not force and all(path.exists() for path in required) and artifacts_path.exists():
        cached_artifacts = json.loads(artifacts_path.read_text(encoding="utf-8"))
        force = cached_artifacts.get("encoder_representation") != "flow_events_v2"
    if force or not all(path.exists() for path in required) or not artifacts_path.exists():
        if not config.data.data_root:
            raise FileNotFoundError(
                "Preprocessing requires [data].data_root and a named dataset"
            )
        try:
            spec = DEFAULT_DATASETS[dataset_name]
        except KeyError as exc:
            raise ValueError(f"Unknown dataset: {config.data.dataset}") from exc
        prepared = prepare_dataset(
            spec,
            config.data.data_root,
            processed,
            config.data,
            seed=config.train.seed,
            force=force,
        )
        return processed, prepared.artifacts
    return processed, json.loads(artifacts_path.read_text(encoding="utf-8"))


def _loader(
    data: dict[str, np.ndarray],
    batch_size: int,
    torch,
    *,
    shuffle: bool,
    num_workers: int = 0,
    pin_memory: bool = False,
    persistent_workers: bool = False,
):
    from torch.utils.data import DataLoader

    required = ("gct_features", "scm_features", "te_features", "terminal_ids")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"Processed data is missing descriptor fields: {missing}")
    if num_workers < 0:
        raise ValueError("num_workers must be zero or positive")
    return DataLoader(
        _EventWindowDataset(data),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=_collate_event_windows,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=bool(persistent_workers and num_workers > 0),
    )


class _EventWindowDataset:
    def __init__(self, data: dict[str, np.ndarray]) -> None:
        self.numeric = np.asarray(data["numeric"], dtype=np.float32)
        self.domain_ids = np.asarray(data["domain_ids"], dtype=np.int64)
        self.time_deltas = np.asarray(
            data.get(
                "time_deltas",
                np.zeros((len(self.numeric), 1), dtype=np.float32),
            ),
            dtype=np.float32,
        )
        self.byte_features = np.asarray(
            data.get("byte_features", _fallback_byte_features(self.numeric)),
            dtype=np.float32,
        )
        self.offsets = np.asarray(data["event_offsets"], dtype=np.int64)
        self.gct = np.asarray(data["gct_features"], dtype=np.float32)
        self.scm = np.asarray(data["scm_features"], dtype=np.float32)
        self.te = np.asarray(data["te_features"], dtype=np.float32)
        self.valid = np.asarray(
            data.get("causal_valid_mask", np.ones(len(data["labels"]))),
            dtype=np.float32,
        )
        self.labels = np.asarray(data["labels"], dtype=np.float32)
        self.weights = session_window_weights(
            data["terminal_ids"], normalize=True
        ).astype(np.float32)
        if (
            len(self.offsets) != len(self.labels) + 1
            or self.offsets[0] != 0
            or self.offsets[-1] != len(self.numeric)
            or np.any(self.offsets[1:] < self.offsets[:-1])
        ):
            raise ValueError("event_offsets do not align with encoder events and windows")
        event_count = len(self.numeric)
        if not all(
            len(values) == event_count
            for values in (
                self.domain_ids,
                self.time_deltas,
                self.byte_features,
            )
        ):
            raise ValueError("Encoder event arrays must share the event axis")

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        start, stop = self.offsets[index : index + 2]
        event_slice = slice(int(start), int(stop))
        return (
            self.numeric[event_slice],
            self.domain_ids[event_slice],
            self.time_deltas[event_slice],
            self.byte_features[event_slice],
            self.gct[index],
            self.scm[index],
            self.te[index],
            self.valid[index],
            self.labels[index],
            self.weights[index],
        )


def _collate_event_windows(batch):
    import torch

    max_events = max(1, max(len(item[1]) for item in batch))
    batch_size = len(batch)
    numeric = torch.zeros(
        batch_size, max_events, batch[0][0].shape[-1], dtype=torch.float32
    )
    domain_ids = torch.zeros(batch_size, max_events, dtype=torch.long)
    time_deltas = torch.zeros(
        batch_size, max_events, batch[0][2].shape[-1], dtype=torch.float32
    )
    byte_features = torch.zeros(
        batch_size, max_events, batch[0][3].shape[-1], dtype=torch.float32
    )
    event_mask = torch.zeros(batch_size, max_events, dtype=torch.bool)
    for row, item in enumerate(batch):
        length = len(item[1])
        if not length:
            continue
        numeric[row, :length] = torch.as_tensor(item[0], dtype=torch.float32)
        domain_ids[row, :length] = torch.as_tensor(item[1], dtype=torch.long)
        time_deltas[row, :length] = torch.as_tensor(item[2], dtype=torch.float32)
        byte_features[row, :length] = torch.as_tensor(item[3], dtype=torch.float32)
        event_mask[row, :length] = True
    window_columns = [
        torch.as_tensor(np.stack([item[index] for item in batch]), dtype=torch.float32)
        for index in range(4, 10)
    ]
    return (
        numeric,
        domain_ids,
        time_deltas,
        byte_features,
        event_mask,
        *window_columns,
    )


def _batch_inputs(batch, device):
    if len(batch) != 11:
        raise ValueError(f"Unexpected CASTLE batch width: {len(batch)}")
    (
        numeric,
        domain_ids,
        time_deltas,
        byte_features,
        event_mask,
        gct,
        scm,
        te,
        valid,
        labels,
        weights,
    ) = batch
    return (
        {
            "numeric": numeric.to(device),
            "domain_ids": domain_ids.to(device),
            "time_deltas": time_deltas.to(device),
            "byte_features": byte_features.to(device),
            "event_mask": event_mask.to(device),
            "descriptor_targets": {
                "gct": gct.to(device),
                "scm": scm.to(device),
                "te": te.to(device),
            },
            "causal_valid_mask": valid.to(device),
        },
        labels.to(device),
        weights.to(device),
    )


def _deployment_inputs(inputs: dict[str, object]) -> dict[str, object]:
    return {
        key: inputs[key]
        for key in (
            "numeric",
            "domain_ids",
            "time_deltas",
            "byte_features",
            "event_mask",
        )
    }


def _predict_with_labels(model, loader, device, torch) -> tuple[list[float], list[float]]:
    labels: list[float] = []
    probabilities: list[float] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            inputs, batch_labels, _ = _batch_inputs(batch, device)
            outputs = model(**_deployment_inputs(inputs))
            probabilities.extend(torch.sigmoid(outputs["logits"]).detach().cpu().numpy().tolist())
            labels.extend(batch_labels.detach().cpu().numpy().tolist())
    return labels, probabilities


def _predict(model, loader, device, torch) -> list[float]:
    return _predict_with_labels(model, loader, device, torch)[1]


def _profile_castle(
    model,
    loader,
    device,
    torch,
    *,
    accuracy: float | None = None,
    f1: float | None = None,
):
    batches = []
    for batch in loader:
        inputs, _, _ = _batch_inputs(batch, device)
        deployment = _deployment_inputs(inputs)
        batch_size = int(deployment["numeric"].size(0))
        batches.extend(
            {
                key: value[index : index + 1]
                for key, value in deployment.items()
            }
            for index in range(batch_size)
        )
    return profile_torch_model(
        model,
        batches,
        torch,
        model_name="CASTLE",
        accuracy=accuracy,
        f1=f1,
    )


def _fit_causal_normalization(model, data: dict[str, np.ndarray], torch) -> None:
    valid = np.asarray(
        data.get("causal_valid_mask", np.ones(len(data["labels"]))), dtype=bool
    )
    if not valid.any():
        raise ValueError("Causal normalization requires complete causal contexts")
    stats = {}
    for key in ("gct", "scm", "te"):
        values = torch.tensor(data[f"{key}_features"][valid], dtype=torch.float32)
        stats[key] = (
            values.mean(dim=0),
            values.std(dim=0, unbiased=False),
        )
    model.causal.set_normalization_stats(stats)


def fit_source_risk_heads(
    model,
    train_data: dict[str, np.ndarray],
    validation_data: dict[str, np.ndarray],
    *,
    batch_size: int,
    device,
    torch,
) -> tuple[dict[str, dict[str, object]], float]:
    from .inference import (
        apply_risk_heads,
        fit_risk_heads,
        predict_descriptor_arrays,
        select_zero_shot_threshold,
    )

    train_descriptors = predict_descriptor_arrays(
        model, train_data, batch_size, device, torch
    )
    heads = fit_risk_heads(
        train_descriptors,
        train_data["labels"],
        train_data["terminal_ids"],
        l2_coefficient=1e-3,
    )
    validation_descriptors = predict_descriptor_arrays(
        model, validation_data, batch_size, device, torch
    )
    validation_scores, _ = apply_risk_heads(heads, validation_descriptors)
    threshold = select_zero_shot_threshold(
        validation_data["terminal_ids"],
        validation_data["labels"],
        validation_scores,
    )
    return {key: head.to_dict() for key, head in heads.items()}, threshold


def _fallback_byte_features(numeric: np.ndarray) -> np.ndarray:
    if numeric.shape[-1] >= 2:
        return numeric[..., :2].astype(np.float32)
    pad = np.zeros((*numeric.shape[:-1], 2 - numeric.shape[-1]), dtype=np.float32)
    return np.concatenate([numeric.astype(np.float32), pad], axis=-1)


def _causal_weights(config: ExperimentConfig) -> dict[str, float]:
    return {
        "gct": config.model.gct_weight,
        "scm": config.model.scm_weight,
        "te": config.model.te_weight,
    }


class EarlyStopping:
    def __init__(self, patience: int, *, min_delta: float = 0.0) -> None:
        if patience < 1:
            raise ValueError("patience must be at least 1")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best_score = -float("inf")
        self.best_epoch = 0
        self.bad_epochs = 0

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience

    def update(self, score: float, epoch: int) -> bool:
        if float(score) > self.best_score + self.min_delta:
            self.best_score = float(score)
            self.best_epoch = int(epoch)
            self.bad_epochs = 0
            return True
        self.bad_epochs += 1
        return False


def select_threshold(labels, probabilities) -> tuple[float, EvaluationMetrics]:
    labels = list(labels)
    probabilities = [float(value) for value in probabilities]
    ordered = sorted(set(probabilities))
    candidates = {0.5, *ordered}
    candidates.update((left + right) / 2.0 for left, right in zip(ordered, ordered[1:]))
    scored = [
        (evaluation_metrics(labels, probabilities, threshold=value), value)
        for value in candidates
    ]
    metrics, threshold = max(
        scored, key=lambda item: (item[0].macro_f1, -abs(item[1] - 0.5))
    )
    return float(threshold), metrics


def select_session_threshold(session_ids, labels, probabilities) -> tuple[float, EvaluationMetrics]:
    _, session_labels, session_probabilities = aggregate_session_scores(
        session_ids, labels, probabilities
    )
    return select_threshold(session_labels, session_probabilities)


def seed_everything(seed: int, torch, *, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)


def _device(name: str, torch):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _torch_load(path: Path, device, torch):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _require_torch():
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "PyTorch is required. Install with: python -m pip install -r requirements.txt"
        ) from exc
    return torch


def _config_to_jsonable(config: ExperimentConfig) -> dict[str, object]:
    return {
        "data": config.data.__dict__,
        "model": config.model.__dict__,
        "train": config.train.__dict__,
    }
