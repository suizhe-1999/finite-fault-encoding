# Finite-Fault Encoding for Neural Implicit 3D Geological Modelling

Reference implementation and synthetic benchmark data accompanying the manuscript:

> **A finite-fault encoding method for neural implicit geological modelling**

## Overview

This repository provides the core implementation of the finite-fault encoding method described in the manuscript, including:

- Fault local frame construction and quadratic trend + residual MLP fault-surface fitting;
- Elliptical in-plane support weight $A_i(u_i, v_i)$ with $C^2$ smootherstep attenuation;
- Finite-fault encoding $C_{i,s}(\mathbf{x}) = \sigma_i(\mathbf{x}) A_i(u_i, v_i) T_{i,s}$ combining fault side, finite extent, and fault–series cross-cutting relationships;
- Two-stage training and evaluation script for the analytical synthetic benchmark (horizons H1–H5 and isolated finite fault F1).

## Repository Structure

```text
.
├── config/
│   └── synthetic_config.json    # Model architecture, training parameters, and evaluation settings
├── data/
│   └── synthetic/
│       ├── markers.vtp          # 500 training horizon points (H1–H5)
│       ├── faults.vtp           # 109 training fault points with normals (F1)
│       ├── holdout_horizons.vtp # 200 held-out horizon points (40 per horizon)
│       ├── holdout_faults.vtp   # 48 held-out fault points with normals (F1)
│       ├── domain.json          # Modelling domain extent metadata
│       ├── marker_info.csv      # Horizon codes and stratigraphic relationship metadata
│       └── fault_relations.csv  # Fault–series cross-cutting relationship metadata
├── src/
│   ├── fault_encoding.py        # Local frame, trend-residual fault field, support weight, encoding
│   ├── stratigraphic_model.py   # Stratigraphic MLP and two-stage training routines
│   └── run_synthetic.py         # End-to-end training and evaluation entry point
├── requirements.txt
└── LICENSE
```

## Requirements & Installation

Tested with Python 3.10+ on CPU (no GPU required for the synthetic case).

```bash
pip install -r requirements.txt
```

### Verified Reference Environment

The synthetic benchmark numbers reported in the manuscript (Table 4 and Section 3.1) were verified on CPU (macOS arm64) with:

- `python==3.10.15`
- `torch==2.2.2`
- `numpy==1.26.4`
- `pyvista==0.46.4`
- `vtk==9.3.1`

*(Note: `pandas` is listed in `requirements.txt` for tabular inspection convenience; the core `src/` modules depend only on `torch`, `numpy`, and `pyvista`. Running with newer PyTorch/NumPy versions or different hardware/BLAS backends may introduce small floating-point variations in trained weights and holdout metrics.)*

## Usage

Run training and evaluation on the synthetic benchmark:

```bash
python -m src.run_synthetic
```

To also export the evaluation summary (`metrics.json`) and reconstructed horizon/fault surfaces (`.vtp`) to a local output folder:

```bash
python -m src.run_synthetic --output-dir outputs/synthetic
```

All hyperparameters (network widths, Softplus $\beta$, optimizers, learning rates, epochs, and random seed) are defined in `config/synthetic_config.json`. Network training takes ~1–2 s on a standard desktop CPU (total runtime including 3D isosurface extraction is ~10–15 s).

## Paper Results & Reproduction Mapping

| Manuscript Case | Entry Point / Data Source | Key Output / Verification Target |
| :--- | :--- | :--- |
| **Analytical synthetic benchmark** (Section 3.1, Table 4, Fig. 8) | `python -m src.run_synthetic --output-dir outputs/synthetic` | `metrics.json` → `holdout_surface_distance` (Table 4) & `sections` (Fig. 8); exported `.vtp` surfaces |
| **Mexico Basin — Middle 2** (Section 3.2) | Derived from Montaño-Caro and Morales-Casique (2026) ([DOI](https://doi.org/10.1007/s12145-025-02064-9)) | Reported in manuscript: 95.96% class agreement across 7 sections, 18/18 offset-sense matches, 4.91 m cutoff MAE |

### Expected Output for the Synthetic Benchmark (`metrics.json`)

To compare against **Table 4** in the manuscript, inspect **`holdout_surface_distance`** (shortest Euclidean distance from the 200 held-out points to the reconstructed horizon meshes), rather than `holdout_scalar_error` (raw scalar-field residual):

- **Overall (`holdout_surface_distance`):** `count = 200`, `rmse_m = 5.07`, `mae_m = 3.50`, `pct_below_5m = 80.5%`, `pct_below_10m = 94.0%`
- **Per-horizon RMSE / MAE (m):**
  - `H1`: `4.54 / 3.71`
  - `H2`: `3.64 / 2.92`
  - `H3`: `2.85 / 2.26`
  - `H4`: `6.62 / 3.98`
  - `H5`: `6.53 / 4.62`
- **Cross-fault scalar difference (`sections`, Section 3.1 / Fig. 8):**
  - `center` (`u = 0 m`): `110.70 m`
  - `near_tip` (`u = 663 m`): `31.05 m`
  - `outside_tip` (`u = 918 m`): `0.0015 m` (approaching zero outside the fault tip)

## Data Availability Note

- **Synthetic benchmark:** Included in `data/synthetic/`. `src/run_synthetic.py` reads the four `.vtp` files (`markers.vtp`, `faults.vtp`, `holdout_horizons.vtp`, `holdout_faults.vtp`); `domain.json`, `marker_info.csv`, and `fault_relations.csv` record the corresponding domain, stratigraphic, and cross-cutting metadata.
- **Mexico Basin (Middle 2) case study:** Derived from the publicly available Mexico Basin dataset published by Montaño-Caro and Morales-Casique (2026), *Earth Science Informatics*, 19: 12 ([DOI: 10.1007/s12145-025-02064-9](https://doi.org/10.1007/s12145-025-02064-9)).

## Contact

For questions regarding the code, please contact: Zhe Sui (`suizhe200@gmail.com`).

## License

This project is released under the [MIT License](LICENSE).
