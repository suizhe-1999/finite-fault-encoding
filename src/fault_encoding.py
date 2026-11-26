"""Finite-fault geometry fitting, elliptical support field, and fault encoding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn


def _canonicalize_axis(vector: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        vector = np.asarray(fallback, dtype=float)
        norm = float(np.linalg.norm(vector))
    axis = vector / max(norm, 1e-12)
    if axis[int(np.argmax(np.abs(axis)))] < 0.0:
        axis = -axis
    return axis


def _canonical_normal(normals: np.ndarray | None, fallback: np.ndarray) -> np.ndarray:
    if normals is None:
        return _canonicalize_axis(fallback, np.array([1.0, 0.0, 0.0]))
    values = np.asarray(normals, dtype=float)
    if values.ndim != 2 or values.shape[0] == 0:
        return _canonicalize_axis(fallback, np.array([1.0, 0.0, 0.0]))
    lengths = np.linalg.norm(values, axis=1)
    values = values[lengths > 1e-12]
    if values.shape[0] == 0:
        return _canonicalize_axis(fallback, np.array([1.0, 0.0, 0.0]))
    values = values / np.linalg.norm(values, axis=1, keepdims=True)
    try:
        _, eigenvectors = np.linalg.eigh(values.T @ values)
        normal = eigenvectors[:, -1]
    except np.linalg.LinAlgError:
        normal = fallback
    return _canonicalize_axis(normal, fallback)


@dataclass(frozen=True)
class FaultLocalFrame:
    """Orthonormal local frame (e_u, e_v, e_w) anchored at fault observation mean."""

    origin: np.ndarray
    axes: np.ndarray  # shape (3, 3), rows are [e_u, e_v, e_w]


def build_fault_local_frame(
    coords: np.ndarray, normals: np.ndarray | None = None
) -> FaultLocalFrame:
    """Construct the fault-local coordinate frame (Eq. 2)."""
    coords = np.asarray(coords, dtype=float)
    origin = coords.mean(axis=0)
    centered = coords - origin
    try:
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        fallback_normal = vh[-1]
    except np.linalg.LinAlgError:
        fallback_normal = np.array([1.0, 0.0, 0.0], dtype=float)
    w_axis = _canonical_normal(normals, fallback_normal)

    tangent = centered - (centered @ w_axis)[:, None] * w_axis[None, :]
    try:
        _, _, vh = np.linalg.svd(tangent, full_matrices=False)
        u_axis = vh[0]
    except np.linalg.LinAlgError:
        u_axis = np.array([0.0, 1.0, 0.0], dtype=float)
    u_axis = u_axis - float(np.dot(u_axis, w_axis)) * w_axis
    u_axis = _canonicalize_axis(u_axis, np.array([0.0, 1.0, 0.0]))
    v_axis = np.cross(w_axis, u_axis)
    v_axis = v_axis / max(float(np.linalg.norm(v_axis)), 1e-12)
    u_axis = np.cross(v_axis, w_axis)
    u_axis = u_axis / max(float(np.linalg.norm(u_axis)), 1e-12)
    return FaultLocalFrame(origin=origin, axes=np.stack([u_axis, v_axis, w_axis], axis=0))


def _poly_basis_np(u: np.ndarray, v: np.ndarray, order: int) -> np.ndarray:
    cols = [np.ones_like(u), u, v]
    if int(order) >= 2:
        cols.extend([u * u, u * v, v * v])
    return np.stack(cols, axis=1)


def _hidden_layer(in_dim: int, out_dim: int, activation: nn.Module) -> nn.Sequential:
    linear = nn.Linear(in_dim, out_dim)
    nn.init.kaiming_uniform_(linear.weight, mode="fan_in", nonlinearity="relu")
    return nn.Sequential(linear, activation)


class TrendResidualFaultField(nn.Module):
    """Implicit fault field combining a quadratic trend and a residual MLP (Eqs. 3-4)."""

    def __init__(
        self,
        coords_norm: np.ndarray,
        normals_norm: np.ndarray | None = None,
        *,
        trend_order: int = 2,
        trend_ridge: float = 1e-4,
        residual_hidden_dim: int = 128,
        residual_scale: float = 0.25,
        softplus_beta: float = 20.0,
    ):
        super().__init__()
        self.order = int(trend_order)
        self.residual_scale = float(residual_scale)

        frame = build_fault_local_frame(coords_norm, normals_norm)
        u_axis, v_axis, w_axis = frame.axes
        rel = np.asarray(coords_norm, dtype=float) - frame.origin
        u, v, w = rel @ u_axis, rel @ v_axis, rel @ w_axis
        basis = _poly_basis_np(u, v, self.order)
        reg = float(trend_ridge) * np.eye(basis.shape[1], dtype=float)
        reg[0, 0] = float(trend_ridge) * 0.01
        coef = np.linalg.solve(basis.T @ basis + reg, basis.T @ w)

        self.register_buffer("origin", torch.tensor(frame.origin, dtype=torch.float32))
        self.register_buffer("axis_u", torch.tensor(u_axis, dtype=torch.float32))
        self.register_buffer("axis_v", torch.tensor(v_axis, dtype=torch.float32))
        self.register_buffer("axis_w", torch.tensor(w_axis, dtype=torch.float32))
        self.register_buffer("coef", torch.tensor(coef, dtype=torch.float32))

        act = nn.Softplus(beta=float(softplus_beta))
        out_layer = nn.Linear(int(residual_hidden_dim), 1)
        nn.init.xavier_uniform_(out_layer.weight, gain=0.01)
        nn.init.zeros_(out_layer.bias)
        self.residual = nn.Sequential(
            _hidden_layer(3, int(residual_hidden_dim), act),
            _hidden_layer(int(residual_hidden_dim), int(residual_hidden_dim), act),
            out_layer,
        )

    def trend_scalar(self, coords_norm: torch.Tensor) -> torch.Tensor:
        rel = coords_norm - self.origin.to(coords_norm)
        u = torch.sum(rel * self.axis_u.to(coords_norm), dim=1)
        v = torch.sum(rel * self.axis_v.to(coords_norm), dim=1)
        w = torch.sum(rel * self.axis_w.to(coords_norm), dim=1)
        cols = [torch.ones_like(u), u, v]
        if self.order >= 2:
            cols.extend([u * u, u * v, v * v])
        trend = torch.sum(torch.stack(cols, dim=1) * self.coef.to(coords_norm)[None, :], dim=1)
        return w - trend

    def forward(self, coords_norm: torch.Tensor) -> torch.Tensor:
        return self.trend_scalar(coords_norm) + self.residual_scale * self.residual(coords_norm)[:, 0]


def smootherstep(values: torch.Tensor) -> torch.Tensor:
    """C2-continuous polynomial transition from 0 to 1 (Eq. 7)."""
    return values**3 * (values * (values * 6.0 - 15.0) + 10.0)


class EllipticalSupportField(nn.Module):
    """In-plane elliptical support weight A_i(u_i, v_i) in physical coordinates (Eqs. 6-7)."""

    def __init__(
        self,
        origins: np.ndarray,
        axes_to_local: np.ndarray,
        centers_uv: np.ndarray,
        semi_axes_uv: np.ndarray,
    ):
        super().__init__()
        self.n_faults = int(np.asarray(origins).shape[0])
        self.register_buffer("origins", torch.tensor(np.asarray(origins, dtype=np.float32)))
        self.register_buffer(
            "axes_to_local", torch.tensor(np.asarray(axes_to_local, dtype=np.float32))
        )
        self.register_buffer("centers_uv", torch.tensor(np.asarray(centers_uv, dtype=np.float32)))
        self.register_buffer(
            "semi_axes_uv", torch.tensor(np.asarray(semi_axes_uv, dtype=np.float32))
        )

    def for_fault(self, coords_phys: torch.Tensor, fault_index: int) -> torch.Tensor:
        idx = int(fault_index)
        local = (coords_phys - self.origins[idx].to(coords_phys)) @ self.axes_to_local[idx].to(
            coords_phys
        )
        uv = local[:, :2]
        r_sq = torch.sum(
            ((uv - self.centers_uv[idx].to(coords_phys)) / self.semi_axes_uv[idx].to(coords_phys))
            ** 2,
            dim=1,
        )
        return smootherstep(torch.clamp(1.0 - r_sq, 0.0, 1.0))


class FiniteFaultEncoder(nn.Module):
    """Combine fault side, elliptical support weight, and cross-cutting matrix (Eq. 8)."""

    def __init__(
        self,
        fault_fields: Sequence[nn.Module],
        normalize_fn,
        series_fault_matrix: Sequence[Sequence[bool]] | np.ndarray,
        support_field: EllipticalSupportField | None,
        finite_fault_mask: Sequence[bool],
    ):
        super().__init__()
        matrix = torch.as_tensor(series_fault_matrix, dtype=torch.bool)
        finite = torch.as_tensor(finite_fault_mask, dtype=torch.bool).reshape(-1)
        self.fault_fields = nn.ModuleList(fault_fields)
        self.normalize_fn = normalize_fn
        self.support_field = support_field
        self.n_faults = int(matrix.shape[0])
        self.n_series = int(matrix.shape[1])
        self.register_buffer("series_fault_matrix", matrix)
        self.register_buffer("finite_fault_mask", finite)

    def fault_scalar(self, coords_phys: torch.Tensor, fault_index: int) -> torch.Tensor:
        return self.fault_fields[int(fault_index)](self.normalize_fn(coords_phys))

    def series_condition(self, coords_phys: torch.Tensor) -> torch.Tensor:
        """Return finite-fault encoding C_{i,s} with shape [N, n_series, n_faults]."""
        features = []
        for idx in range(self.n_faults):
            scalar = self.fault_scalar(coords_phys, idx)
            side = torch.where(scalar >= 0.0, torch.ones_like(scalar), -torch.ones_like(scalar))
            if bool(self.finite_fault_mask[idx].item()):
                weight = self.support_field.for_fault(coords_phys, idx)
            else:
                weight = torch.ones_like(scalar)
            features.append(side * weight)
        fault_feature = torch.stack(features, dim=1)  # [N, n_faults]
        gate = self.series_fault_matrix.to(device=coords_phys.device, dtype=coords_phys.dtype)
        return fault_feature[:, None, :] * gate.transpose(0, 1)[None, :, :]
