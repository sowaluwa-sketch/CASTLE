from __future__ import annotations

import csv
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class EfficiencyMetrics:
    model: str
    latency_ms: float
    latency_median_ms: float
    latency_p95_ms: float
    throughput_flows_s: float
    throughput_windows_s: float
    throughput_kflows_s: float
    parameters_m: float
    samples: int
    batch_size: int
    repeats: int
    device: str
    accuracy: float | None = None
    f1: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format(self) -> str:
        parts = [
            f"latency_ms={self.latency_ms:.4f}",
            f"latency_median_ms={self.latency_median_ms:.4f}",
            f"latency_p95_ms={self.latency_p95_ms:.4f}",
            f"throughput_flows_s={self.throughput_flows_s:.4f}",
            f"throughput_windows_s={self.throughput_windows_s:.4f}",
            f"throughput_kflows_s={self.throughput_kflows_s:.4f}",
            f"parameters_m={self.parameters_m:.4f}",
        ]
        if self.accuracy is not None:
            parts.insert(0, f"accuracy={self.accuracy:.4f}")
        if self.f1 is not None:
            parts.insert(1 if self.accuracy is not None else 0, f"f1={self.f1:.4f}")
        return " ".join(parts)


def count_parameters_m(model) -> float:
    return sum(parameter.numel() for parameter in model.parameters()) / 1_000_000.0


def summarize_latency_ms(per_sample_seconds: list[float]) -> dict[str, float]:
    if not per_sample_seconds:
        raise ValueError("Cannot summarize an empty latency sample")
    ordered = sorted(max(float(value), 0.0) * 1000.0 for value in per_sample_seconds)
    rank = 0.95 * (len(ordered) - 1)
    lower = int(math.floor(rank))
    upper = int(math.ceil(rank))
    fraction = rank - lower
    p95 = ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction
    return {
        "latency_ms": float(statistics.fmean(ordered)),
        "latency_median_ms": float(statistics.median(ordered)),
        "latency_p95_ms": float(p95),
    }


def profile_torch_model(
    model,
    batches: list[dict[str, Any]],
    torch,
    *,
    model_name: str = "CASTLE",
    accuracy: float | None = None,
    f1: float | None = None,
    repeats: int = 5,
    warmup: int = 2,
    flow_records_fn: Callable[[dict[str, Any]], int] | None = None,
    timing_records: list[dict[str, Any]] | None = None,
) -> EfficiencyMetrics:
    if not batches:
        raise ValueError("Cannot profile without at least one batch")
    model.eval()
    device = str(next(model.parameters()).device)
    batch_size = int(batches[0]["numeric"].size(0)) if "numeric" in batches[0] else _first_batch_size(batches[0])
    samples = sum(_first_batch_size(batch) for batch in batches)
    flow_records = (
        samples
        if flow_records_fn is None
        else sum(flow_records_fn(batch) for batch in batches)
    )
    with torch.no_grad():
        for _ in range(warmup):
            for batch in batches:
                model(**batch)
        repeat_latencies = []
        for repeat in range(repeats):
            _sync_if_needed(torch, device)
            started_at = _wall_clock_now() if timing_records is not None else None
            start = time.perf_counter()
            for batch in batches:
                model(**batch)
            _sync_if_needed(torch, device)
            elapsed_seconds = max(time.perf_counter() - start, 1e-9)
            if timing_records is not None:
                timing_records.append(
                    _timing_record(repeat + 1, started_at, _wall_clock_now(), elapsed_seconds)
                )
            repeat_latencies.append(elapsed_seconds / samples)
    summary = summarize_latency_ms(repeat_latencies)
    elapsed = sum(repeat_latencies) * samples
    total_windows = samples * repeats
    total_flow_records = flow_records * repeats
    throughput_windows_s = total_windows / elapsed
    throughput_flows_s = total_flow_records / elapsed
    return EfficiencyMetrics(
        model=model_name,
        latency_ms=summary["latency_ms"],
        latency_median_ms=summary["latency_median_ms"],
        latency_p95_ms=summary["latency_p95_ms"],
        throughput_flows_s=throughput_flows_s,
        throughput_windows_s=throughput_windows_s,
        throughput_kflows_s=throughput_flows_s / 1000.0,
        parameters_m=count_parameters_m(model),
        samples=int(samples),
        batch_size=batch_size,
        repeats=repeats,
        device=device,
        accuracy=accuracy,
        f1=f1,
    )


def profile_callable(
    forward: Callable[[Any], Any],
    batches: list[Any],
    *,
    model_name: str,
    parameters_m: float,
    batch_size_fn: Callable[[Any], int],
    accuracy: float | None = None,
    f1: float | None = None,
    repeats: int = 5,
    warmup: int = 2,
    device: str = "cpu",
    flow_records_fn: Callable[[Any], int] | None = None,
    timing_records: list[dict[str, Any]] | None = None,
) -> EfficiencyMetrics:
    if not batches:
        raise ValueError("Cannot profile without at least one batch")
    samples = sum(batch_size_fn(batch) for batch in batches)
    flow_records = (
        samples
        if flow_records_fn is None
        else sum(flow_records_fn(batch) for batch in batches)
    )
    for _ in range(warmup):
        for batch in batches:
            forward(batch)
    repeat_latencies = []
    for repeat in range(repeats):
        started_at = _wall_clock_now() if timing_records is not None else None
        start = time.perf_counter()
        for batch in batches:
            forward(batch)
        elapsed_seconds = max(time.perf_counter() - start, 1e-9)
        if timing_records is not None:
            timing_records.append(
                _timing_record(repeat + 1, started_at, _wall_clock_now(), elapsed_seconds)
            )
        repeat_latencies.append(elapsed_seconds / samples)
    summary = summarize_latency_ms(repeat_latencies)
    elapsed = sum(repeat_latencies) * samples
    total_windows = samples * repeats
    total_flow_records = flow_records * repeats
    throughput_windows_s = total_windows / elapsed
    throughput_flows_s = total_flow_records / elapsed
    return EfficiencyMetrics(
        model=model_name,
        latency_ms=summary["latency_ms"],
        latency_median_ms=summary["latency_median_ms"],
        latency_p95_ms=summary["latency_p95_ms"],
        throughput_flows_s=throughput_flows_s,
        throughput_windows_s=throughput_windows_s,
        throughput_kflows_s=throughput_flows_s / 1000.0,
        parameters_m=parameters_m,
        samples=int(samples),
        batch_size=int(batch_size_fn(batches[0])),
        repeats=repeats,
        device=device,
        accuracy=accuracy,
        f1=f1,
    )


def write_efficiency_json(path: str | Path, rows: EfficiencyMetrics | list[EfficiencyMetrics]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = rows.to_dict() if isinstance(rows, EfficiencyMetrics) else [row.to_dict() for row in rows]
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_efficiency_csv(path: str | Path, rows: list[EfficiencyMetrics]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model",
        "accuracy",
        "f1",
        "latency_ms",
        "latency_median_ms",
        "latency_p95_ms",
        "throughput_flows_s",
        "throughput_windows_s",
        "throughput_kflows_s",
        "parameters_m",
        "samples",
        "batch_size",
        "repeats",
        "device",
    ]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.to_dict())


def _first_batch_size(batch: dict[str, Any]) -> int:
    first = next(iter(batch.values()))
    return int(first.size(0)) if hasattr(first, "size") else len(first)


def _wall_clock_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="microseconds")


def _timing_record(
    repeat: int,
    started_at: str | None,
    ended_at: str,
    elapsed_seconds: float,
) -> dict[str, Any]:
    return {
        "repeat": int(repeat),
        "started_at": started_at,
        "ended_at": ended_at,
        "elapsed_ms": float(elapsed_seconds * 1000.0),
    }


def _sync_if_needed(torch, device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
