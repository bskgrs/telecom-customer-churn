# Telecom Customer Churn

Exploratory machine-learning project for customer churn classification using the Kaggle Playground Series S6E3 workflow.

## Approach
- Exploratory data analysis, feature engineering and baseline modeling.
- Stratified K-fold validation using CatBoost and LightGBM.
- Multiple ensemble/blending configurations.

## Recorded results

| Estimator | Historical out-of-fold ROC-AUC |
|---|---:|
| CatBoost | 0.916316 |
| LightGBM | 0.915750 |

These are saved notebook output measurements from the original cross-validation runs, rounded to six decimal places. They are **not** Kaggle leaderboard scores or independently reproduced results. No new full training run or dedicated test suite accompanies this source snapshot.

## Run locally
1. Create a Python environment and run `pip install -r requirements.txt`.
2. Download the authorized competition data from [Kaggle](https://www.kaggle.com/competitions/playground-series-s6e3/data) and place train.csv, test.csv and sample_submission.csv in `notebooks/data/`.
3. Start Jupyter from the notebooks directory. Notebook 1 covers EDA, 2 baseline, 3 feature engineering; 4 and 5 are complete individual cross-validation experiments. Run either blending experiment after generating the corresponding prediction files from both. The original variants and experimental cells are preserved.

Only original notebook source is published. Notebook outputs, execution counters, workspace metadata, raw data, predictions, competition downloads and cached models are omitted. Dependencies are not pinned because original runtime versions were not recorded.
