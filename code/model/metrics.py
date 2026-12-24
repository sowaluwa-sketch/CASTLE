from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class Metrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    tn: int
    fn: int

    def to_dict(self) -> dict:
        return asdict(self)

    def format(self) -> str:
        return f"accuracy={self.accuracy:.4f} precision={self.precision:.4f} recall={self.recall:.4f} f1={self.f1:.4f}"


@dataclass(frozen=True)
class EvaluationMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    macro_f1: float
    fpr: float
    roc_auc: float
    threshold: float
    support: int
    tp: int
    fp: int
    tn: int
    fn: int

    def to_dict(self) -> dict:
        return asdict(self)

    def format(self) -> str:
        return (
            f"accuracy={self.accuracy:.4f} macro_f1={self.macro_f1:.4f} "
            f"precision={self.precision:.4f} recall={self.recall:.4f} fpr={self.fpr:.4f} auc={self.roc_auc:.4f}"
        )


def session_window_weights(
    session_ids: Iterable[object], *, normalize: bool = False
) -> np.ndarray:
    resolved = [str(value) for value in session_ids]
    counts: dict[str, int] = {}
    for session_id in resolved:
        counts[session_id] = counts.get(session_id, 0) + 1
    weights = np.asarray(
        [1.0 / counts[session_id] for session_id in resolved], dtype=np.float32
    )
    if normalize and len(weights):
        weights /= weights.mean()
    return weights


def aggregate_session_scores(
    session_ids: Iterable[object],
    labels: Iterable[float],
    probabilities: Iterable[float],
) -> tuple[list[str], list[float], list[float]]:
    grouped: dict[str, dict[str, object]] = {}
    for raw_session, raw_label, raw_probability in zip(session_ids, labels, probabilities):
        session_id = str(raw_session)
        label = 1.0 if float(raw_label) >= 0.5 else 0.0
        row = grouped.setdefault(session_id, {"label": label, "scores": []})
        if float(row["label"]) != label:
            raise ValueError(f"Session {session_id!r} has conflicting labels")
        row["scores"].append(float(raw_probability))
    ids = list(grouped)
    return (
        ids,
        [float(grouped[session_id]["label"]) for session_id in ids],
        [float(np.mean(grouped[session_id]["scores"])) for session_id in ids],
    )


def session_metrics(
    session_ids: Iterable[object],
    labels: Iterable[float],
    probabilities: Iterable[float],
    threshold: float = 0.5,
) -> EvaluationMetrics:
    _, session_labels, session_probabilities = aggregate_session_scores(
        session_ids, labels, probabilities
    )
    return evaluation_metrics(session_labels, session_probabilities, threshold=threshold)


def binary_metrics(labels, probabilities, threshold: float = 0.5) -> Metrics:
    tp = fp = tn = fn = 0
    for label, probability in zip(labels, probabilities):
        expected = 1 if float(label) >= 0.5 else 0
        predicted = 1 if float(probability) >= threshold else 0
        if predicted and expected:
            tp += 1
        elif predicted and not expected:
            fp += 1
        elif not predicted and not expected:
            tn += 1
        else:
            fn += 1
    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return Metrics(accuracy, precision, recall, f1, tp, fp, tn, fn)


def evaluation_metrics(labels: Iterable[float], probabilities: Iterable[float], threshold: float = 0.5) -> EvaluationMetrics:
    expected = [1 if float(value) >= 0.5 else 0 for value in labels]
    scores = [float(value) for value in probabilities]
    if len(expected) != len(scores):
        raise ValueError("labels and probabilities must have the same length")
    positive = binary_metrics(expected, scores, threshold)
    negative_precision = positive.tn / (positive.tn + positive.fn) if (positive.tn + positive.fn) else 0.0
    negative_recall = positive.tn / (positive.tn + positive.fp) if (positive.tn + positive.fp) else 0.0
    negative_f1 = (
        2 * negative_precision * negative_recall / (negative_precision + negative_recall)
        if negative_precision + negative_recall
        else 0.0
    )
    fpr = positive.fp / (positive.fp + positive.tn) if (positive.fp + positive.tn) else 0.0
    return EvaluationMetrics(
        accuracy=positive.accuracy,
        precision=positive.precision,
        recall=positive.recall,
        f1=positive.f1,
        macro_f1=(positive.f1 + negative_f1) / 2.0,
        fpr=fpr,
        roc_auc=_roc_auc(expected, scores),
        threshold=float(threshold),
        support=len(expected),
        tp=positive.tp,
        fp=positive.fp,
        tn=positive.tn,
        fn=positive.fn,
    )


def _roc_auc(labels: list[int], scores: list[float]) -> float:
    positive_count = sum(labels)
    negative_count = len(labels) - positive_count
    if not positive_count or not negative_count:
        return 0.0
    ordered = sorted(zip(scores, labels), key=lambda item: item[0])
    rank_sum = 0.0
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1
        average_rank = ((index + 1) + end) / 2.0
        rank_sum += average_rank * sum(label for _, label in ordered[index:end])
        index = end
    return (rank_sum - positive_count * (positive_count + 1) / 2.0) / (positive_count * negative_count)


def write_predictions(path: str | Path, sample_ids, labels, probabilities, *, threshold: float = 0.5) -> Metrics:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "label", "probability", "prediction"])
        writer.writeheader()
        for sample_id, label, probability in zip(sample_ids, labels, probabilities):
            writer.writerow(
                {
                    "sample_id": sample_id,
                    "label": float(label),
                    "probability": float(probability),
                    "prediction": 1 if float(probability) >= threshold else 0,
                }
            )
    metrics = binary_metrics(labels, probabilities, threshold=threshold)
    (output.parent / "metrics.json").write_text(json.dumps(metrics.to_dict(), indent=2), encoding="utf-8")
    return metrics


def write_session_predictions(
    path: str | Path,
    session_ids,
    labels,
    probabilities,
    *,
    threshold: float = 0.5,
) -> EvaluationMetrics:
    ids, session_labels, session_probabilities = aggregate_session_scores(
        session_ids, labels, probabilities
    )
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["session_id", "label", "probability", "prediction"],
        )
        writer.writeheader()
        for session_id, label, probability in zip(ids, session_labels, session_probabilities):
            writer.writerow(
                {
                    "session_id": session_id,
                    "label": label,
                    "probability": probability,
                    "prediction": int(probability >= threshold),
                }
            )
    metrics = evaluation_metrics(session_labels, session_probabilities, threshold=threshold)
    (output.parent / "metrics.json").write_text(
        json.dumps(metrics.to_dict(), indent=2), encoding="utf-8"
    )
    return metrics
