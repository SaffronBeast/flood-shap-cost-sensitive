#!/usr/bin/env bash
set -euo pipefail
python code/00_download_data.py
python code/01_preflight.py
python code/02_train_models.py
python code/03_shap_analysis.py
python code/04_stability_check.py
python code/05_threshold_analysis.py
python code/06_consolidate_results.py
python scripts/verify_claims.py
