# Finite-Fault Encoding for Neural Implicit 3D Geological Modelling

Reference implementation and synthetic benchmark data accompanying the manuscript:

> **A neural implicit method for three-dimensional geological modelling with finite-fault encoding**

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
│   └── synthetic_config.json   # Model architecture and training parameters
├── data/
│   └── synthetic/              # Synthetic benchmark inputs and held-out evaluation points
├── src/
│   ├── fault_encoding.py       # Local frame, trend-residual fault field, support weight, encoding
│   ├── stratigraphic_model.py  # Stratigraphic MLP and two-stage training routines
│   └── run_synthetic.py        # End-to-end training and evaluation entry point
├── requirements.txt
└── LICENSE
```

## Requirements & Installation

Tested with Python 3.10+ on CPU (no GPU required for the synthetic case).

```bash
pip install -r requirements.txt
```

## Usage

Run training and evaluation on the synthetic benchmark:

```bash
python -m src.run_synthetic
```

To also export the evaluation summary (`metrics.json`) and reconstructed horizon/fault surfaces (`.vtp`) to a local output folder:

```bash
python -m src.run_synthetic --output-dir outputs/synthetic
```

All hyperparameters (network widths, Softplus $\beta$, optimizers, learning rates, epochs, and random seed) are defined in `config/synthetic_config.json`.

## Data Availability Note

- **Synthetic benchmark:** Included in `data/synthetic/` (500 training / 200 held-out horizon points across H1–H5; 109 training / 48 held-out fault points with normals for F1).
- **Mexico Basin (Middle 2) case study:** Derived from the publicly available Mexico Basin dataset published by Montaño-Caro and Morales-Casique (2026), *Earth Science Informatics*, 19: 12 ([DOI: 10.1007/s12145-025-02064-9](https://doi.org/10.1007/s12145-025-02064-9)).

## Contact

For questions regarding the code, please contact: suizhe (`suizhe200@gmail.com`).

## License

This project is released under the [MIT License](LICENSE).
