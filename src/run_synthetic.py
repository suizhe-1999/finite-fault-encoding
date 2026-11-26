"""Reproduce the analytical synthetic finite-fault benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pyvista as pv
import torch

from .fault_encoding import (
    EllipticalSupportField,
    FiniteFaultEncoder,
    TrendResidualFaultField,
)
from .stratigraphic_model import (
    StratigraphicMLP,
    fit_fault_field,
    fit_stratigraphic_field,
)


ROOT = Path(__file__).resolve().parents[1]


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _fault_axes(strike_deg: float, dip_deg: float) -> np.ndarray:
    az = np.deg2rad(strike_deg)
    dip = np.deg2rad(dip_deg)
    u_axis = _unit(np.array([np.cos(az), np.sin(az), 0.0]))
    v_axis = _unit(np.array([-np.sin(az) * np.cos(dip), np.cos(az) * np.cos(dip), -np.sin(dip)]))
    w_axis = _unit(np.cross(u_axis, v_axis))
    return np.stack([u_axis, v_axis, w_axis], axis=0)


def _make_normalizer(extent: np.ndarray):
    mins = np.array([extent[0], extent[2], extent[4]], dtype=np.float32)
    spans = np.array(
        [extent[1] - extent[0], extent[3] - extent[2], extent[5] - extent[4]], dtype=np.float32
    )

    def normalize(points: np.ndarray | torch.Tensor) -> torch.Tensor:
        pts = torch.as_tensor(points, dtype=torch.float32)
        return 2.0 * (pts - pts.new_tensor(mins)) / pts.new_tensor(spans) - 1.0

    return normalize, spans / 2.0


def _error_stats(values: np.ndarray) -> dict[str, float]:
    return {
        "rmse_m": float(np.sqrt(np.mean(values**2))),
        "mae_m": float(np.mean(np.abs(values))),
        "max_abs_m": float(np.max(np.abs(values))),
    }


def _build_inputs(
    points: np.ndarray, encoder: FiniteFaultEncoder, series: int | np.ndarray
) -> torch.Tensor:
    pts = torch.as_tensor(points, dtype=torch.float32)
    with torch.no_grad():
        cond = encoder.series_condition(pts)
        if np.isscalar(series):
            cond = cond[:, int(series), :]
        else:
            idx = torch.arange(len(pts), dtype=torch.long)
            cond = cond[idx, torch.as_tensor(series, dtype=torch.long)]
    return torch.cat([encoder.normalize_fn(pts), cond], dim=1)


def _predict_scalar(
    model: StratigraphicMLP,
    encoder: FiniteFaultEncoder,
    points: np.ndarray,
    series: int | np.ndarray,
    target_scale: float,
    chunk_size: int = 32768,
) -> np.ndarray:
    chunks = []
    with torch.no_grad():
        for start in range(0, len(points), chunk_size):
            end = start + chunk_size
            s = series if np.isscalar(series) else series[start:end]
            chunks.append(model(_build_inputs(points[start:end], encoder, s)).numpy() * target_scale)
    return np.concatenate(chunks)


def _fault_metrics(encoder: FiniteFaultEncoder, mesh: pv.PolyData) -> dict[str, float]:
    pts = torch.tensor(np.asarray(mesh.points), dtype=torch.float32, requires_grad=True)
    vals = encoder.fault_scalar(pts, 0)
    grad = torch.autograd.grad(vals.sum(), pts)[0].detach().numpy()
    dist = vals.detach().numpy() / np.linalg.norm(grad, axis=1)
    obs_n = np.column_stack([mesh[k] for k in ("nx", "ny", "nz")])
    cos = np.abs(
        np.sum(grad * obs_n, axis=1)
        / np.linalg.norm(grad, axis=1)
        / np.linalg.norm(obs_n, axis=1)
    )
    return {
        **_error_stats(dist),
        "normal_mean_angle_deg": float(np.mean(np.degrees(np.arccos(np.clip(cos, 0.0, 1.0))))),
    }


def _surface_distances(points: np.ndarray, surface: pv.PolyData) -> np.ndarray:
    """Compute shortest Euclidean distance from each query point to a triangle mesh."""
    _, closest = surface.find_closest_cell(points, return_closest_point=True)
    return np.linalg.norm(points - closest, axis=1)


def _fault_roots(
    encoder: FiniteFaultEncoder,
    center: np.ndarray,
    axes: np.ndarray,
    u: float,
    v: np.ndarray,
) -> np.ndarray:
    w = np.zeros_like(v, dtype=float)
    for _ in range(6):
        local = np.column_stack([np.full_like(v, u), v, w])
        pts = torch.tensor(center + local @ axes, dtype=torch.float32, requires_grad=True)
        vals = encoder.fault_scalar(pts, 0)
        grad = torch.autograd.grad(vals.sum(), pts)[0].detach().numpy()
        w -= vals.detach().numpy() / (grad @ axes[2])
    return w


def run(config_path: Path, data_dir: Path, output_dir: Path | None = None) -> dict:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    extent = np.asarray(cfg["domain_extent_m"], dtype=float)
    spacing = np.asarray(cfg["grid_spacing_m"], dtype=float)
    fcfg = cfg["fault"]
    scfg = cfg["stratigraphy"]
    ecfg = cfg["evaluation"]

    torch.set_num_threads(4)
    torch.manual_seed(seed)

    normalize, half_span = _make_normalizer(extent)
    center = np.asarray(fcfg["center_m"], dtype=float)
    axes = _fault_axes(fcfg["strike_deg"], fcfg["dip_deg"])
    semi_axes = np.asarray(fcfg["semi_axes_m"], dtype=float)

    # Stage 1: fit implicit fault field from fault points and normals
    fault_mesh = pv.read(data_dir / "faults.vtp")
    fault_coords_norm = normalize(fault_mesh.points).numpy()
    obs_normals = np.column_stack([fault_mesh[k] for k in ("nx", "ny", "nz")])
    fault_normals_norm = obs_normals * half_span
    fault_normals_norm /= np.linalg.norm(fault_normals_norm, axis=1, keepdims=True)

    fault_field = TrendResidualFaultField(
        fault_coords_norm,
        fault_normals_norm,
        trend_order=fcfg["trend_order"],
        trend_ridge=fcfg["trend_ridge"],
        residual_hidden_dim=fcfg["residual_hidden_dim"],
        residual_scale=fcfg["residual_scale"],
        softplus_beta=fcfg["softplus_beta"],
    )
    fit_fault_field(
        fault_field,
        torch.tensor(fault_coords_norm, dtype=torch.float32),
        torch.tensor(fault_normals_norm, dtype=torch.float32),
        epochs=fcfg["epochs"],
        learning_rate=fcfg["learning_rate"],
        normal_weight=fcfg["normal_weight"],
    )

    support = EllipticalSupportField(
        origins=center[None, :],
        axes_to_local=axes.T[None, :, :],
        centers_uv=np.zeros((1, 2)),
        semi_axes_uv=semi_axes[None, :],
    )
    encoder = FiniteFaultEncoder(
        [fault_field],
        normalize,
        scfg["series_fault_matrix"],
        support_field=support,
        finite_fault_mask=[bool(fcfg["is_finite"])],
    ).eval()

    # Stage 2: train stratigraphic implicit network with finite-fault encodings
    torch.manual_seed(seed)
    horizon_names = scfg["horizon_names"]
    horizon_levels = np.asarray(scfg["horizon_levels_m"], dtype=float)
    target_scale = float(scfg["target_scale_m"])

    markers = pv.read(data_dir / "markers.vtp")
    marker_ids = np.asarray(markers["horizon_id"], dtype=int)
    train_x = _build_inputs(markers.points, encoder, (marker_ids > 0).astype(int))
    train_y = torch.tensor(horizon_levels[marker_ids] / target_scale, dtype=torch.float32)

    strat_model = StratigraphicMLP(
        input_dim=3 + encoder.n_faults,
        hidden_dim=scfg["hidden_dim"],
        hidden_layers=scfg["hidden_layers"],
        softplus_beta=scfg["softplus_beta"],
    )
    started = time.perf_counter()
    fit_stratigraphic_field(
        strat_model,
        train_x,
        train_y,
        epochs=scfg["epochs"],
        learning_rate=scfg["learning_rate"],
        weight_decay=scfg["weight_decay"],
    )
    train_seconds = time.perf_counter() - started

    # Evaluate scalar predictions on holdout horizons
    holdout = pv.read(data_dir / "holdout_horizons.vtp")
    holdout_ids = np.asarray(holdout["horizon_id"], dtype=int)
    holdout_pred = _predict_scalar(
        strat_model, encoder, holdout.points, (holdout_ids > 0).astype(int), target_scale
    )
    holdout_scalar_err = holdout_pred - horizon_levels[holdout_ids]

    # Reconstruct surfaces on regular grid and evaluate point-to-surface distances
    dims = tuple(
        int(round((extent[2 * i + 1] - extent[2 * i]) / spacing[i])) + 1 for i in range(3)
    )
    grid = pv.ImageData(dimensions=dims, spacing=tuple(spacing), origin=tuple(extent[0::2]))
    pts = grid.points.astype(np.float32)
    grid["young_scalar_m"] = _predict_scalar(strat_model, encoder, pts, 0, target_scale)
    grid["older_scalar_m"] = _predict_scalar(strat_model, encoder, pts, 1, target_scale)
    with torch.no_grad():
        f_vals = [
            encoder.fault_scalar(torch.tensor(pts[i : i + 32768]), 0).numpy()
            for i in range(0, len(pts), 32768)
        ]
        a_vals = [
            support.for_fault(torch.tensor(pts[i : i + 32768]), 0).numpy()
            for i in range(0, len(pts), 32768)
        ]
    grid["fault_scalar"] = np.concatenate(f_vals)
    grid["fault_action"] = np.concatenate(a_vals)

    per_horizon_dist = {}
    all_dists = []
    surfaces = {}
    for idx, (name, level) in enumerate(zip(horizon_names, horizon_levels)):
        scalar_name = "young_scalar_m" if idx == 0 else "older_scalar_m"
        surf = grid.contour([float(level)], scalars=scalar_name)
        if idx > 0:
            cells = surf.faces.reshape(-1, 4)[:, 1:]
            vals = surf["fault_scalar"][cells]
            active = surf["fault_action"][cells].max(axis=1) > 0.0
            crossing = (vals.min(axis=1) < 0.0) & (vals.max(axis=1) >= 0.0) & active
            surf = surf.remove_cells(np.flatnonzero(crossing))
        surfaces[name] = surf
        h_pts = np.asarray(holdout.points[holdout_ids == idx], dtype=float)
        d = _surface_distances(h_pts, surf)
        per_horizon_dist[name] = _error_stats(d)
        all_dists.append(d)
    all_dists_arr = np.concatenate(all_dists)

    # Bilateral scalar difference across F1 at center, near-tip, and outside-tip sections
    v_vals = np.arange(ecfg["v_range_m"][0], ecfg["v_range_m"][1] + 1e-6, ecfg["v_step_m"])
    dw = float(ecfg["offset_w_m"])
    sections = []
    for label, u in ecfg["section_u_m"].items():
        w = _fault_roots(encoder, center, axes, float(u), v_vals)
        low = center + np.column_stack([np.full_like(v_vals, u), v_vals, w - dw]) @ axes
        high = center + np.column_stack([np.full_like(v_vals, u), v_vals, w + dw]) @ axes
        delta = _predict_scalar(strat_model, encoder, high, 1, target_scale) - _predict_scalar(
            strat_model, encoder, low, 1, target_scale
        )
        sections.append(
            {
                "section": label,
                "u_m": float(u),
                "max_abs_scalar_diff_m": float(np.max(np.abs(delta))),
            }
        )

    metrics = {
        "training_seconds": round(train_seconds, 3),
        "fault_train": _fault_metrics(encoder, fault_mesh),
        "fault_holdout": _fault_metrics(encoder, pv.read(data_dir / "holdout_faults.vtp")),
        "holdout_scalar_error": _error_stats(holdout_scalar_err),
        "holdout_surface_distance": {
            "count": int(len(all_dists_arr)),
            **_error_stats(all_dists_arr),
            "pct_below_5m": float(100.0 * np.mean(all_dists_arr < 5.0)),
            "pct_below_10m": float(100.0 * np.mean(all_dists_arr < 10.0)),
            "per_horizon": per_horizon_dist,
        },
        "sections": sections,
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )
        for name, surf in surfaces.items():
            surf.save(output_dir / f"{name}_surface.vtp")
        fault_surf = grid.contour([0.0], scalars="fault_scalar").clip_scalar(
            scalars="fault_action", value=1e-8, invert=False
        )
        fault_surf.save(output_dir / "F1_effective_surface.vtp")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the synthetic finite-fault benchmark.")
    parser.add_argument(
        "--config", type=Path, default=ROOT / "config" / "synthetic_config.json"
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "synthetic")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to save metrics and extracted VTP surfaces.",
    )
    args = parser.parse_args()
    metrics = run(args.config, args.data_dir, args.output_dir)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
