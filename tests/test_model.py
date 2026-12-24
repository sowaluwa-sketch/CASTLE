from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from model.model import (
    CausalTrafficLoss,
    CausalTrafficModel,
    SSMEncoder,
    SelectiveSSMBlock,
    TrafficEmbedding,
)
from model.causal import CausalFeatureEngine


class FakeMamba(nn.Module):
    def __init__(self, *, d_model: int, d_state: int, d_conv: int, expand: int) -> None:
        super().__init__()
        self.settings = (d_model, d_state, d_conv, expand)
        self.calls = 0

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return values * 0.25


class ParameterCountMamba(nn.Module):
    def __init__(self, *, d_model: int, d_state: int, d_conv: int, expand: int) -> None:
        super().__init__()
        inner = d_model * expand
        rank = math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            inner, inner, d_conv, groups=inner, bias=True
        )
        self.x_proj = nn.Linear(inner, rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(rank, inner, bias=True)
        self.a_log = nn.Parameter(torch.empty(inner, d_state))
        self.d = nn.Parameter(torch.empty(inner))
        self.out_proj = nn.Linear(inner, d_model, bias=False)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values


def test_selective_block_delegates_sequence_to_public_mamba() -> None:
    block = SelectiveSSMBlock(16, dropout=0.0, mamba_cls=FakeMamba)
    values = torch.randn(2, 7, 16)

    result = block(values)

    assert result.shape == values.shape
    assert block.mamba.calls == 1
    assert not hasattr(block, "log_decay")


def test_encoder_stacks_four_selective_blocks() -> None:
    encoder = SSMEncoder(2, 8, 16, 4, layers=4, dropout=0.0, mamba_cls=FakeMamba)
    result = encoder(torch.randn(2, 30, 2), torch.zeros(2, 30, dtype=torch.long))
    assert result.shape == (2, 30, 16)
    assert len(encoder.blocks) == 4
    assert all(block.mamba.calls == 1 for block in encoder.blocks)


def test_event_embedding_contains_only_expected_components() -> None:
    embedding = TrafficEmbedding(2, 8, 16, 4)
    result = embedding(
        torch.zeros(2, 3, 2),
        torch.zeros(2, 3, dtype=torch.long),
        time_deltas=torch.zeros(2, 3, 1),
        byte_features=torch.zeros(2, 3, 2),
    )

    assert result.shape == (2, 3, 16)
    assert isinstance(embedding.bytes, nn.Linear)
    assert not hasattr(embedding, "context")
    assert not hasattr(embedding, "fuse")


def test_masked_pooling_is_invariant_to_right_padding() -> None:
    model = CausalTrafficModel(
        numeric_dim=2,
        vocab_size=8,
        d_model=16,
        domain_dim=4,
        layers=1,
        dropout=0.0,
        mamba_cls=FakeMamba,
    )
    model.eval()
    numeric = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    domains = torch.tensor([[1, 2]])
    times = torch.tensor([[[0.1], [0.2]]])
    byte_features = torch.log1p(numeric)

    compact = model(
        numeric,
        domains,
        time_deltas=times,
        byte_features=byte_features,
        event_mask=torch.tensor([[True, True]]),
    )
    padded = model(
        torch.nn.functional.pad(numeric, (0, 0, 0, 2)),
        torch.nn.functional.pad(domains, (0, 2)),
        time_deltas=torch.nn.functional.pad(times, (0, 0, 0, 2)),
        byte_features=torch.nn.functional.pad(byte_features, (0, 0, 0, 2)),
        event_mask=torch.tensor([[True, True, False, False]]),
    )

    torch.testing.assert_close(padded["pooled"], compact["pooled"])


def test_empty_event_sequence_uses_learned_null_token() -> None:
    model = CausalTrafficModel(
        numeric_dim=2,
        vocab_size=8,
        d_model=16,
        domain_dim=4,
        layers=1,
        dropout=0.0,
        mamba_cls=FakeMamba,
    )

    outputs = model(
        torch.zeros(1, 1, 2),
        torch.zeros(1, 1, dtype=torch.long),
        event_mask=torch.tensor([[False]]),
    )
    outputs["logits"].sum().backward()

    assert model.encoder.null_token.grad is not None
    assert torch.count_nonzero(model.encoder.null_token.grad) > 0
    assert outputs["event_mask"].tolist() == [[True]]


def test_transformer_encoder_accepts_event_mask() -> None:
    model = CausalTrafficModel(
        numeric_dim=2,
        vocab_size=8,
        d_model=16,
        domain_dim=4,
        layers=1,
        dropout=0.0,
        encoder_type="transformer",
    )
    outputs = model(
        torch.zeros(2, 3, 2),
        torch.zeros(2, 3, dtype=torch.long),
        event_mask=torch.tensor([[True, False, False], [False, False, False]]),
    )

    assert outputs["pooled"].shape == (2, 16)
    assert outputs["event_mask"].tolist() == [
        [True, False, False],
        [True, False, False],
    ]


def test_transformer_ablation_is_parameter_matched_to_public_mamba() -> None:
    settings = {
        "numeric_dim": 2,
        "vocab_size": 100,
        "d_model": 128,
        "domain_dim": 32,
        "layers": 4,
        "dropout": 0.1,
    }
    mamba = CausalTrafficModel(**settings, mamba_cls=ParameterCountMamba)
    transformer = CausalTrafficModel(**settings, encoder_type="transformer")

    mamba_parameters = sum(parameter.numel() for parameter in mamba.parameters())
    transformer_parameters = sum(
        parameter.numel() for parameter in transformer.parameters()
    )

    assert abs(transformer_parameters - mamba_parameters) / mamba_parameters < 0.02


def test_model_has_descriptor_dimensions_and_skips_targets_at_inference() -> None:
    model = CausalTrafficModel(
        numeric_dim=2,
        vocab_size=8,
        d_model=16,
        domain_dim=4,
        layers=1,
        dropout=0.0,
        mamba_cls=FakeMamba,
    )
    model.eval()

    outputs = model(torch.randn(2, 30, 2), torch.zeros(2, 30, dtype=torch.long))

    assert model.causal.descriptor_dims == {"gct": 4, "scm": 1, "te": 1}
    assert outputs["causal_preds"]["gct"].shape == (2, 4)
    assert outputs["causal_preds"]["scm"].shape == (2, 1)
    assert outputs["causal_preds"]["te"].shape == (2, 1)
    assert outputs["causal_targets"] == {}


def test_source_classifier_is_a_two_layer_mlp() -> None:
    model = CausalTrafficModel(
        numeric_dim=2,
        vocab_size=8,
        d_model=16,
        domain_dim=4,
        layers=1,
        dropout=0.0,
        causal_hidden=12,
        mamba_cls=FakeMamba,
    )

    linear_layers = [
        module for module in model.classifier.modules() if isinstance(module, nn.Linear)
    ]
    assert [(layer.in_features, layer.out_features) for layer in linear_layers] == [
        (16, 12),
        (12, 1),
    ]
    assert any(isinstance(module, nn.SiLU) for module in model.classifier.modules())


def test_model_normalizes_supplied_training_descriptors() -> None:
    model = CausalTrafficModel(
        numeric_dim=2,
        vocab_size=8,
        d_model=16,
        domain_dim=4,
        layers=1,
        dropout=0.0,
        mamba_cls=FakeMamba,
    )
    targets = {
        "gct": torch.ones(2, 4),
        "scm": torch.ones(2, 1),
        "te": torch.ones(2, 1),
    }
    outputs = model(
        torch.randn(2, 30, 2),
        torch.zeros(2, 30, dtype=torch.long),
        descriptor_targets=targets,
    )
    assert set(outputs["causal_targets"]) == {"gct", "scm", "te"}


def test_descriptor_normalization_uses_epsilon_without_clipping() -> None:
    engine = CausalFeatureEngine()
    descriptors = {
        "gct": torch.full((1, 4), 100.0),
        "scm": torch.full((1, 1), 100.0),
        "te": torch.full((1, 1), 100.0),
    }

    normalized = engine.normalize(descriptors)

    expected = 100.0 / (1.0 + 1e-6)
    assert normalized["gct"][0, 0].item() == pytest.approx(expected)
    assert normalized["gct"][0, 0].item() > 8.0


def test_causal_loss_divides_each_descriptor_by_its_dimension() -> None:
    criterion = CausalTrafficLoss(lambda_causal=1.0)
    outputs = {
        "logits": torch.tensor([0.0]),
        "causal_preds": {
            "gct": torch.ones(1, 4),
            "scm": torch.zeros(1, 1),
            "te": torch.zeros(1, 1),
        },
        "causal_targets": {
            "gct": torch.zeros(1, 4),
            "scm": torch.zeros(1, 1),
            "te": torch.zeros(1, 1),
        },
        "causal_valid_mask": torch.ones(1),
    }

    losses = criterion(outputs, torch.zeros(1))

    assert losses["causal_gct"].item() == pytest.approx(1.0)
    assert losses["causal"].item() == pytest.approx(1.0)
    assert losses["total"].item() == pytest.approx(torch.log(torch.tensor(2.0)).item() + 1.0)
