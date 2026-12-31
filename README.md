# Telecom Customer Churn

**Which customers may be likely to leave, and how well does a classifier generalize across validation folds?**  
An exploratory machine-learning project using Kaggle's Playground Series S6E3 customer-churn task, with feature engineering, gradient-boosted classifiers and ensemble variants.

![Customer churn model-validation workflow](docs/overview.svg)

## Approach

| Stage | What is included |
|---|---|
| EDA | Target and feature inspection |
| Baseline | Initial CatBoost training and validation |
| Feature engineering | Derived predictors and exploratory transformations |
| Model experiments | Stratified K-fold validation of CatBoost and LightGBM |
| Ensemble | Separate blending and weighting alternatives |

## Recorded validation results

ROC-AUC measures how well predicted scores rank positive examples relative to negative examples. Higher is better; it is not the same as classification accuracy.

| Model | Historical out-of-fold ROC-AUC |
|---|---:|
| CatBoost | **0.916316** |
| LightGBM | 0.915750 |

These scores are taken from the original saved notebook output, rounded to six decimals. They are **not** Kaggle leaderboard scores and have not been independently reproduced by this documentation update. The cleaned notebooks contain the original model source but no cached prediction or output cells.

## Notebook guide

| Notebook | Purpose |
|---|---|
| [1_eda.ipynb](notebooks/1_eda.ipynb) | Explore the input and target |
| [2_baseline_model.ipynb](notebooks/2_baseline_model.ipynb) | Baseline model and exploratory validation |
| [3_feature_eng.ipynb](notebooks/3_feature_eng.ipynb) | Feature-engineering experiments |
| [4_catboost_kfold.ipynb](notebooks/4_catboost_kfold.ipynb) | Complete CatBoost K-fold experiment |
| [5_lightgbm_kfold.ipynb](notebooks/5_lightgbm_kfold.ipynb) | Complete LightGBM K-fold experiment |
| [6_ensemble.ipynb](notebooks/6_ensemble.ipynb), [6.1_enseble.ipynb](notebooks/6.1_enseble.ipynb), [6.3_ensemble.ipynb](notebooks/6.3_ensemble.ipynb) | Original blending variants |

## Run locally

1. Create a Python environment and install:
   ```bash
   python -m pip install -r requirements.txt
   ```
2. Download authorized `train.csv`, `test.csv` and `sample_submission.csv` from [Kaggle S6E3](https://www.kaggle.com/competitions/playground-series-s6e3/data) following the competition terms. Place them in `notebooks/data/`.
3. Start Jupyter from the `notebooks/` directory. Run the individual model notebooks separately, then a blending variant after both corresponding prediction files exist.

The project preserves experimental notebooks, not a packaged production model. Original dependency versions were not recorded; the requirements are therefore unpinned. No raw competition files, customer data, prediction CSVs, trained model files, notebook outputs or local system metadata are included.

**Validation boundary:** the recorded OOF estimates describe the original experiment only. No new end-to-end training, external validation or dedicated test suite is claimed.
