from __future__ import annotations

import torch
from torch import Tensor, nn


CAUSAL_KEYS = ("gct", "scm", "te")
DESCRIPTOR_DIMS = {"gct": 4, "scm": 1, "te": 1}


class CausalFeatureEngine(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        for key, dimension in DESCRIPTOR_DIMS.items():
            self.register_buffer(f"{key}_mean", torch.zeros(dimension))
            self.register_buffer(f"{key}_std", torch.ones(dimension))

    @property
    def descriptor_dims(self) -> dict[str, int]:
        return dict(DESCRIPTOR_DIMS)

    def normalize(self, descriptors: dict[str, Tensor]) -> dict[str, Tensor]:
        if set(descriptors) != set(CAUSAL_KEYS):
            raise ValueError(f"descriptor targets must contain exactly {CAUSAL_KEYS}")
        normalized = {}
        for key in CAUSAL_KEYS:
            value = descriptors[key]
            expected = DESCRIPTOR_DIMS[key]
            if value.ndim != 2 or value.size(1) != expected:
                raise ValueError(f"{key} descriptors must have shape [batch, {expected}]")
            normalized[key] = _stable_standardize(
                value,
                getattr(self, f"{key}_mean"),
                getattr(self, f"{key}_std"),
            )
        return normalized

    def set_normalization_stats(self, stats: dict[str, tuple[Tensor, Tensor]]) -> None:
        if set(stats) != set(CAUSAL_KEYS):
            raise ValueError(f"normalization statistics must contain exactly {CAUSAL_KEYS}")
        for key in CAUSAL_KEYS:
            mean, std = stats[key]
            target_mean = getattr(self, f"{key}_mean")
            target_std = getattr(self, f"{key}_std")
            if mean.shape != target_mean.shape or std.shape != target_std.shape:
                raise ValueError(f"normalization shape mismatch for {key}")
            target_mean.copy_(mean.to(device=target_mean.device, dtype=target_mean.dtype))
            target_std.copy_(std.to(device=target_std.device, dtype=target_std.dtype))


def _stable_standardize(value: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    return (value - mean) / (std + 1e-6)
