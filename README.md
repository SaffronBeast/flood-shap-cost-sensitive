# Explainable and Cost-Sensitive Flood Probability Prediction: A Comparative Study of Linear and Tree-Based Models

Harsh Saudarshan (IIT Patna) · Jasna Bharti (Guru Ghasidas Vishwavidyalaya)

📄 Paper: [PDF](./paper/paper.pdf) · 📦 DOI: `10.5281/zenodo.<ZENODO_DOI>` · 📊 Dataset: [Kaggle S4E5](https://www.kaggle.com/competitions/playground-series-s4e5)

![Python](https://img.shields.io/badge/python-3.11-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![License: CC BY 4.0](https://img.shields.io/badge/Text%20%26%20Figures-CC--BY--4.0-lightgrey.svg)
![Reproducible](https://img.shields.io/badge/reproducible-make%20reproduce-brightgreen.svg)

## Abstract

Flood risk assessment requires predictive models that are accurate, interpretable, and aligned with asymmetric decision costs. We present a reproducible methodological comparison of linear and tree-based models on the Kaggle Playground Series S4E5 flood probability dataset, which is described by Kaggle as synthetically generated. Using a 50,000-row subsample (40,000 training, 10,000 test) with no spatial or temporal identifiers, we find that pairwise interactions do not improve linear fit (5-fold CV $R^2 = 0.844$ for OLS vs. $0.844$ with interactions). Ridge regression achieves the highest test accuracy ($R^2 = 0.844$, $\text{RMSE} = 0.0199$), outperforming XGBoost ($R^2 = 0.825$) and Random Forest ($R^2 = 0.593$). Despite this near-linear structure, interventional TreeSHAP rankings between Random Forest and XGBoost show only moderate agreement (Spearman $\rho = 0.544$), and both diverge from standardized Ridge coefficients. Across 10 training resamples, XGBoost explanations are more stable ($\rho = 0.933$) than Random Forest ($\rho = 0.817$). Under an assumed $5:1$ false-negative to false-positive cost ratio via nested cross-validation, threshold optimization reduces normalized expected cost relative to $t=0.50$, with Logistic Regression achieving the lowest optimal cost ($0.1427$).

## Key Results at a Glance

- **Linearity & Accuracy:** Ridge regression ($R^2 = 0.844$) outperforms XGBoost ($0.825$), LightGBM ($0.821$), and Random Forest ($0.593$) on the near-linear synthetic target.
- **Model-Dependent Explanations:** Interventional TreeSHAP rankings between Random Forest and XGBoost show only moderate agreement (Spearman $\rho = 0.544$).
- **Resampling Stability:** Across 10 training resamples, XGBoost explanations are more stable ($\rho = 0.933$) than Random Forest ($\rho = 0.817$).
- **Cost-Sensitive Thresholding & Calibration:** Logistic Regression achieves the lowest optimal cost ($0.1427$); uncalibrated Random Forest ($\text{ECE} = 0.131$) requires isotonic recalibration to align with $t^* = 1/(1+k)$.
- **Controlled Nonlinear Simulation:** When controlled nonlinearity is introduced, XGBoost overtakes Ridge by $\Delta R^2 > 0.75$, demonstrating that model complexity must be justified by demonstrable nonlinearity.

## Quickstart

```bash
git clone https://github.com/saffronbeast/flood-shap-cost-sensitive
cd flood-shap-cost-sensitive
make install && make reproduce
```

*Total runtime: ~90 minutes on an 8-core CPU. Requires 4 GB RAM.*

## Repository Structure

```
flood-shap-cost-sensitive/
├── code/        # Modular pipeline scripts (00_download_data.py .. 11_generate_figures.py)
├── config/      # YAML configuration files (default, models, shap, cost)
├── data/        # Data access instructions (no Kaggle data committed)
├── results/     # Canonical CSVs, results.json, expected_values.json, macros.tex
├── figures/     # Publication-ready PDF figures
├── paper/       # IEEEtran LaTeX source, BibTeX, compiled PDF, and Word DOCX
├── scripts/     # End-to-end reproduction and claim-verification scripts
├── tests/       # Pytest suite (data shapes, determinism, SHAP additivity, reproducibility)
├── logs/        # Revision notes, runtime cuts, Code Availability, GitHub checklist
└── .github/     # GitHub Actions CI workflow
```

## Data Access

This repository does **not** include the Kaggle dataset due to licensing terms.

1. Create a Kaggle account at [kaggle.com](https://www.kaggle.com) and accept the rules for [Playground Series S4E5](https://www.kaggle.com/competitions/playground-series-s4e5).
2. Configure `~/.kaggle/kaggle.json` (or set `KAGGLE_USERNAME` and `KAGGLE_KEY`).
3. Run `python code/00_download_data.py` to download `train.csv` into `data/raw/`.

## Reproducing Results

| Paper Artifact | Reproduced By | Command |
|---|---|---|
| Table II (Regression) | `code/02_train_regression.py` | `python code/02_train_regression.py` |
| Table III–IV (SHAP & Stability) | `code/03_shap_analysis.py`, `code/04_stability_check.py` | `make reproduce` |
| Table V–VI (Thresholds & Calibration) | `code/05_threshold_analysis.py`, `code/07_calibration.py` | `make reproduce` |
| Fig. 2–9 (All Figures) | `code/11_generate_figures.py` | `make figures` |
| Nonlinear Simulation | `code/08_nonlinear_simulation.py` | `python code/08_nonlinear_simulation.py` |

## Verification

Run `python scripts/verify_claims.py` (or `make verify`) to check every number in the paper against `results/results.json`.

Expected output:
```
✓ All claims verified.
```

## Environment

Pinned dependencies in `requirements.txt`: `python==3.11`, `numpy==1.26.4`, `pandas==2.2.2`, `scikit-learn==1.5.1`, `xgboost==2.1.1`, `lightgbm==4.5.0`, `shap==0.46.0`, `matplotlib==3.9.2`, `pyyaml==6.0.2`.

## Citation

```bibtex
@inproceedings{saudarshan2026flood,
  title={Explainable and Cost-Sensitive Flood Probability Prediction: A Comparative Study of Linear and Tree-Based Models},
  author={Saudarshan, Harsh and Bharti, Jasna},
  year={2026},
  doi={10.5281/zenodo.<ZENODO_DOI>}
}
```

## License

- **Code:** [MIT License](./LICENSE)
- **Manuscript Text & Figures:** [CC-BY-4.0](./LICENSE-CC-BY-4.0)

## Contact

- Harsh Saudarshan: `h.saudarshan@gmail.com`
- Jasna Bharti: `bharti.jasna07@gmail.com`

## Acknowledgments

We thank Kaggle for providing the Playground Series S4E5 dataset and the open-source communities behind `scikit-learn`, `xgboost`, `lightgbm`, and `shap`.
