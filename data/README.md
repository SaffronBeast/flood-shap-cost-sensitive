# Data

This repository does **not** include the Kaggle dataset due to licensing terms.

## How to obtain the data

1. Create a Kaggle account: https://www.kaggle.com
2. Accept the competition rules: https://www.kaggle.com/competitions/playground-series-s4e5
3. Download `train.csv` (or run `python code/00_download_data.py` with `KAGGLE_USERNAME` and `KAGGLE_KEY` set).
4. Place the file at `data/raw/train.csv`.

## Dataset summary
- Source: Kaggle Playground Series Season 4, Episode 5 — Regression with a Flood Prediction Dataset.
- Kaggle description: "We work with a synthetically generated dataset."
- Raw size: 1,117,957 rows x 22 columns (20 predictors + id + target).
- Used in this paper: 50,000-row random subsample (seed 42), 40,000 train / 10,000 test.
