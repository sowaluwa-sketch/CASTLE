from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor, nn

from .causal import CAUSAL_KEYS, CausalFeatureEngine


class TrafficEmbedding(nn.Module):
    def __init__(self, numeric_dim: int, vocab_size: int, d_model: int, domain_dim: int) -> None:
        super().__init__()
        time_dim = max(4, d_model // 8)
        byte_dim = d_model - time_dim - domain_dim
        if byte_dim < 1:
            raise ValueError("d_model must exceed the time and endpoint embedding dimensions")
        self.time = nn.Sequential(nn.Linear(1, time_dim), nn.SiLU())
        self.bytes = nn.Linear(2, byte_dim)
        self.domain = nn.Embedding(vocab_size, domain_dim)

    def forward(
        self,
        numeric: Tensor,
        domain_ids: Tensor,
        *,
        time_deltas: Tensor | None = None,
        byte_features: Tensor | None = None,
    ) -> Tensor:
        if time_deltas is None:
            time_deltas = numeric.new_zeros(*numeric.shape[:-1], 1)
        if byte_features is None:
            byte_features = _byte_features_from_numeric(numeric)
        return torch.cat(
            [
                self.time(time_deltas),
                self.domain(domain_ids),
                self.bytes(byte_features),
            ],
            dim=-1,
        )


class SelectiveSSMBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        dropout: float = 0.1,
        *,
        mamba_cls: Callable[..., nn.Module] | None = None,
    ) -> None:
        super().__init__()
        implementation = mamba_cls or _public_mamba_class()
        self.norm = nn.LayerNorm(d_model)
        self.mamba = implementation(d_model=d_model, d_state=16, d_conv=4, expand=2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: Tensor) -> Tensor:
        return values + self.dropout(self.mamba(self.norm(values)))


class SSMEncoder(nn.Module):
    def __init__(
        self,
        numeric_dim: int,
        vocab_size: int,
        d_model: int,
        domain_dim: int,
        layers: int,
        dropout: float,
        *,
        mamba_cls: Callable[..., nn.Module] | None = None,
    ) -> None:
        super().__init__()
        self.embed = TrafficEmbedding(numeric_dim, vocab_size, d_model, domain_dim)
        self.blocks = nn.ModuleList(
            [
                SelectiveSSMBlock(d_model, dropout, mamba_cls=mamba_cls)
                for _ in range(layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)
        self.null_token = nn.Parameter(torch.empty(d_model))
        nn.init.normal_(self.null_token, std=0.02)

    def forward(
        self,
        numeric: Tensor,
        domain_ids: Tensor,
        *,
        time_deltas: Tensor | None = None,
        byte_features: Tensor | None = None,
        event_mask: Tensor | None = None,
    ) -> Tensor:
        values = self.embed(
            numeric,
            domain_ids,
            time_deltas=time_deltas,
            byte_features=byte_features,
        )
        values, _ = _prepare_encoder_values(values, event_mask, self.null_token)
        for block in self.blocks:
            values = block(values)
        return self.norm(values)


class TransformerTrafficEncoder(nn.Module):
    def __init__(
        self,
        numeric_dim: int,
        vocab_size: int,
        d_model: int,
        domain_dim: int,
        layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.embed = TrafficEmbedding(numeric_dim, vocab_size, d_model, domain_dim)
        heads = next(value for value in (8, 4, 2, 1) if d_model % value == 0)
        transformer_layers, feedforward_dim = _matched_transformer_shape(
            d_model, layers
        )
        block = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            block,
            num_layers=transformer_layers,
            norm=nn.LayerNorm(d_model),
        )
        self.null_token = nn.Parameter(torch.empty(d_model))
        nn.init.normal_(self.null_token, std=0.02)

    def forward(
        self,
        numeric: Tensor,
        domain_ids: Tensor,
        *,
        time_deltas: Tensor | None = None,
        byte_features: Tensor | None = None,
        event_mask: Tensor | None = None,
    ) -> Tensor:
        embedded = self.embed(
            numeric,
            domain_ids,
            time_deltas=time_deltas,
            byte_features=byte_features,
        )
        embedded, effective_mask = _prepare_encoder_values(
            embedded, event_mask, self.null_token
        )
        return self.encoder(
            embedded,
            src_key_padding_mask=~effective_mask,
        )


class CausalTrafficModel(nn.Module):
    def __init__(
        self,
        numeric_dim: int,
        vocab_size: int,
        d_model: int = 128,
        domain_dim: int = 32,
        layers: int = 4,
        dropout: float = 0.1,
        causal_hidden: int = 128,
        causal_weights: dict[str, float] | None = None,
        encoder_type: str = "ssm",
        causal_order: str = "gct_scm_te",
        *,
        mamba_cls: Callable[..., nn.Module] | None = None,
    ) -> None:
        super().__init__()
        if encoder_type == "ssm":
            self.encoder = SSMEncoder(
                numeric_dim,
                vocab_size,
                d_model,
                domain_dim,
                layers,
                dropout,
                mamba_cls=mamba_cls,
            )
        elif encoder_type == "transformer":
            self.encoder = TransformerTrafficEncoder(
                numeric_dim,
                vocab_size,
                d_model,
                domain_dim,
                layers,
                dropout,
            )
        else:
            raise ValueError(f"Unknown encoder_type: {encoder_type}")
        self.causal = CausalFeatureEngine()
        self.causal_heads = nn.ModuleDict(
            {
                key: _descriptor_head(d_model, causal_hidden, dimension)
                for key, dimension in self.causal.descriptor_dims.items()
            }
        )
        self.classifier = _descriptor_head(d_model, causal_hidden, 1)
        weights = causal_weights or {"gct": 1.0, "scm": 1.0, "te": 1.0}
        self.causal_weights = {key: float(weights.get(key, 1.0)) for key in CAUSAL_KEYS}
        self.causal_order = tuple(causal_order.split("_"))
        if set(self.causal_order) != set(CAUSAL_KEYS):
            raise ValueError(f"causal_order must contain {CAUSAL_KEYS}")

    def forward(
        self,
        numeric: Tensor,
        domain_ids: Tensor,
        *,
        time_deltas: Tensor | None = None,
        byte_features: Tensor | None = None,
        event_mask: Tensor | None = None,
        descriptor_targets: dict[str, Tensor] | None = None,
        causal_valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor | dict[str, Tensor]]:
        states = self.encoder(
            numeric,
            domain_ids,
            time_deltas=time_deltas,
            byte_features=byte_features,
            event_mask=event_mask,
        )
        effective_mask = _effective_event_mask(event_mask, numeric)
        pool_mask = effective_mask.unsqueeze(-1).to(dtype=states.dtype)
        pooled = (states * pool_mask).sum(dim=1) / pool_mask.sum(dim=1)
        causal_preds = {key: self.causal_heads[key](pooled) for key in CAUSAL_KEYS}
        causal_targets = (
            {} if descriptor_targets is None else self.causal.normalize(descriptor_targets)
        )
        valid_mask = (
            torch.ones(numeric.size(0), dtype=numeric.dtype, device=numeric.device)
            if causal_valid_mask is None
            else causal_valid_mask.to(device=numeric.device, dtype=numeric.dtype).reshape(-1)
        )
        return {
            "states": states,
            "pooled": pooled,
            "event_mask": effective_mask,
            "causal_targets": causal_targets,
            "causal_preds": causal_preds,
            "causal_valid_mask": valid_mask,
            "logits": self.classifier(pooled).squeeze(-1),
        }


class CausalTrafficLoss(nn.Module):
    def __init__(self, lambda_causal: float, causal_weights: dict[str, float] | None = None) -> None:
        super().__init__()
        self.lambda_causal = float(lambda_causal)
        self.causal_weights = causal_weights or {"gct": 1.0, "scm": 1.0, "te": 1.0}
        self.bce = nn.BCEWithLogitsLoss()

    def forward(
        self,
        outputs: dict[str, Tensor | dict[str, Tensor]],
        labels: Tensor,
        *,
        window_weights: Tensor | None = None,
    ) -> dict[str, Tensor]:
        logits = outputs["logits"]
        causal_preds = outputs["causal_preds"]
        causal_targets = outputs["causal_targets"]
        valid_mask = outputs.get("causal_valid_mask")
        assert isinstance(logits, Tensor)
        assert isinstance(causal_preds, dict) and isinstance(causal_targets, dict)
        if set(causal_targets) != set(CAUSAL_KEYS):
            raise ValueError("source training requires all three descriptor targets")
        valid = (
            torch.ones_like(labels, dtype=logits.dtype)
            if valid_mask is None
            else valid_mask.to(device=logits.device, dtype=logits.dtype).reshape(-1)
        )
        if valid.shape != labels.shape:
            raise ValueError("causal_valid_mask must contain one value per window")
        valid_count = valid.sum().clamp_min(1.0)
        per_window_cls = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, labels.float(), reduction="none"
        )
        if window_weights is None:
            cls = per_window_cls.mean()
        else:
            weights = window_weights.to(device=logits.device, dtype=logits.dtype).reshape(-1)
            if weights.shape != labels.shape:
                raise ValueError("window_weights must contain one value per window")
            cls = (per_window_cls * weights).mean()
        align_terms = {}
        for key in CAUSAL_KEYS:
            prediction = causal_preds[key]
            target = causal_targets[key].detach()
            per_window = (prediction - target).square().sum(dim=1) / prediction.size(1)
            align_terms[key] = (
                (per_window * valid).sum() / valid_count
            ) * float(self.causal_weights.get(key, 1.0))
        align = sum(align_terms.values())
        return {
            "total": cls + self.lambda_causal * align,
            "reg": cls.detach(),
            "causal": align.detach(),
            **{f"causal_{key}": value.detach() for key, value in align_terms.items()},
        }


def _descriptor_head(d_model: int, hidden: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(d_model),
        nn.Linear(d_model, hidden),
        nn.SiLU(),
        nn.Linear(hidden, output_dim),
    )


def _matched_transformer_shape(d_model: int, mamba_layers: int) -> tuple[int, int]:
    transformer_layers = max(1, mamba_layers // 2)
    inner = d_model * 2
    rank = math.ceil(d_model / 16)
    mamba_parameters = (
        d_model * inner * 2
        + inner * 5
        + inner * (rank + 32)
        + rank * inner
        + inner
        + inner * 16
        + inner
        + inner * d_model
        + 2 * d_model
    )
    target_per_layer = mamba_layers * mamba_parameters / transformer_layers
    fixed_parameters = 4 * d_model * d_model + 9 * d_model
    feedforward_dim = max(
        d_model,
        round((target_per_layer - fixed_parameters) / (2 * d_model + 1)),
    )
    return transformer_layers, feedforward_dim


def _byte_features_from_numeric(numeric: Tensor) -> Tensor:
    if numeric.size(-1) >= 2:
        values = numeric[..., :2]
    else:
        pad = numeric.new_zeros(*numeric.shape[:-1], 2 - numeric.size(-1))
        values = torch.cat([numeric, pad], dim=-1)
    return torch.log1p(values.clamp_min(0.0))


def _effective_event_mask(event_mask: Tensor | None, numeric: Tensor) -> Tensor:
    if numeric.ndim != 3 or numeric.size(1) < 1:
        raise ValueError("Encoder inputs must have shape [batch, events, features]")
    if event_mask is None:
        return torch.ones(
            numeric.shape[:2], dtype=torch.bool, device=numeric.device
        )
    mask = event_mask.to(device=numeric.device, dtype=torch.bool)
    if mask.shape != numeric.shape[:2]:
        raise ValueError("event_mask must have shape [batch, events]")
    effective = mask.clone()
    empty = ~effective.any(dim=1)
    effective[empty, 0] = True
    return effective


def _prepare_encoder_values(
    values: Tensor,
    event_mask: Tensor | None,
    null_token: Tensor,
) -> tuple[Tensor, Tensor]:
    effective = _effective_event_mask(event_mask, values)
    if event_mask is None:
        return values, effective
    original = event_mask.to(device=values.device, dtype=torch.bool)
    prepared = values.masked_fill(~original.unsqueeze(-1), 0.0)
    empty = ~original.any(dim=1)
    if empty.any():
        prepared = prepared.clone()
        prepared[empty, 0] = null_token.to(dtype=values.dtype)
    return prepared, effective


def _public_mamba_class():
    try:
        from mamba_ssm import Mamba
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "The selective SSM encoder requires the Linux/CUDA mamba-ssm package. "
            "Install the project dependencies before constructing CASTLE."
        ) from exc
    return Mamba
