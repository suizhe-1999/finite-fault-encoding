"""Stratigraphic implicit network and two-stage training routines."""

from __future__ import annotations

import torch
import torch.nn as nn


class StratigraphicMLP(nn.Module):
    """Coordinate-based MLP taking normalized XYZ and finite-fault encodings (Eq. 9)."""

    def __init__(
        self,
        input_dim: int = 4,
        hidden_dim: int = 96,
        hidden_layers: int = 3,
        softplus_beta: float = 5.0,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = int(input_dim)
        for _ in range(int(hidden_layers)):
            layers.append(nn.Linear(in_dim, int(hidden_dim)))
            layers.append(nn.Softplus(beta=float(softplus_beta)))
            in_dim = int(hidden_dim)
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)[:, 0]


def fit_fault_field(
    field: nn.Module,
    coords_norm: torch.Tensor,
    normals_norm: torch.Tensor | None = None,
    *,
    epochs: int = 300,
    learning_rate: float = 1e-3,
    normal_weight: float = 0.1,
) -> list[float]:
    """Stage 1: train fault residual field with position and normal constraints (Eq. 11)."""
    optimizer = torch.optim.Adam(field.parameters(), lr=float(learning_rate))
    history: list[float] = []
    for _ in range(int(epochs)):
        query = coords_norm.detach().clone().requires_grad_(normals_norm is not None)
        scalar = field(query)
        loss = torch.mean(scalar.square())
        if normals_norm is not None:
            grad = torch.autograd.grad(
                scalar.sum(), query, create_graph=True, retain_graph=True
            )[0]
            pred_unit = grad / torch.linalg.norm(grad, dim=1, keepdim=True).clamp_min(1e-8)
            obs_unit = normals_norm / torch.linalg.norm(
                normals_norm, dim=1, keepdim=True
            ).clamp_min(1e-8)
            normal_loss = torch.mean(1.0 - torch.abs(torch.sum(pred_unit * obs_unit, dim=1)))
            loss = loss + float(normal_weight) * normal_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach().cpu().item()))
    field.eval()
    return history


def fit_stratigraphic_field(
    model: StratigraphicMLP,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    *,
    epochs: int = 1400,
    learning_rate: float = 2.5e-3,
    weight_decay: float = 1e-6,
) -> list[float]:
    """Stage 2: train stratigraphic network with fixed finite-fault encodings."""
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay)
    )
    history: list[float] = []
    frozen_inputs = inputs.detach()
    for _ in range(int(epochs)):
        loss = torch.mean(torch.square(model(frozen_inputs) - targets))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach().cpu().item()))
    model.eval()
    return history
