# Binary Prediction of Rainfall

A structured ML experiment comparing **14 models** — from single classifiers to ensemble methods and two-layer stacking - for predicting daily rainfall as a binary classification task. Built for the [Kaggle Playground Series S5E3](https://www.kaggle.com/competitions/playground-series-s5e3) competition, evaluated on AUC-ROC.

---

## What This Project Does

The central question was: *how much does model complexity actually buy you?* Rather than jumping straight to stacking, we built incrementally — starting with tuned single models, then voting ensembles, then stratified K-fold ensembles, and finally a two-layer stacking architecture — so each added layer of complexity could be evaluated against the one before it.

**14 models across three tiers:**

| Tier | Models |
|---|---|
| Single models | Logistic Regression, Random Forest (x2), LightGBM (x2), XGBoost, CatBoost |
| Ensemble models | Soft Voting, Weighted Ensemble (x2), Stratified K-Fold Weighted Ensemble (x2) |
| Meta-model stacking | Logistic Regression stacker, LightGBM stacker |

---

## Key Findings

- **Single models**: LightGBM and XGBoost consistently outperformed Logistic Regression and Random Forest on AUC-ROC, even before ensembling.
- **Ensembling**: Stratified K-Fold weighted ensembles beat simple soft voting — cross-validated probability calibration meaningfully reduced variance.
- **Stacking**: The two-layer stacking architecture (base models → LGBM meta-learner trained on out-of-fold predictions) yielded the best generalization. The meta-model learned which base models to trust in different regions of the feature space, rather than treating them equally.
- **Feature importance**: Humidity and pressure-related features dominated across both Logistic Regression coefficients and tree-based importance scores.
- **Temporal patterns**: Rainfall probability peaked in summer months and dropped sharply through winter - season is a meaningful signal even without being explicitly engineered as a feature.

---

## Results

![All 14 models comparison](plots/Combined%2014%20models%20plot.png)

---

## Modeling Approach

### Data Preprocessing
- Missing values imputed via `SimpleImputer` (median strategy)
- Features standardized with `StandardScaler` inside `Pipeline` objects to prevent data leakage
- Class imbalance handled through `compute_class_weight` and model-level `scale_pos_weight`

### Base Models
Each model was tuned independently before being used in ensemble/stacking layers:
- **Logistic Regression** — L2-regularized; used as both a baseline and as the meta-learner in one stacking variant
- **Random Forest** — tuned over depth and number of estimators
- **LightGBM** — early stopping with `log_evaluation` callback; gradient-based leaf selection
- **XGBoost** — early stopping via `EarlyStopping` callback; depth-regularized
- **CatBoost** — natively handles categorical features; minimal preprocessing required

### Ensembling
- **Soft Voting**: averages predicted probabilities across models
- **Weighted Ensemble**: weights hand-tuned and grid-searched based on individual AUC-ROC
- **Stratified K-Fold Weighted Ensemble**: weights optimized per fold to reduce variance

### Meta-Model Stacking
Out-of-fold (OOF) predictions from base models served as input features to a second-level learner — ensuring the meta-model never trains on predictions it would have influenced.

---

## Project Structure

```
.
├── Binary_Prediction_of_Rainfall.ipynb   # Full pipeline: EDA → modeling → evaluation → viz
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── plots/
│   ├── Single model scores.png
│   ├── Ensemble Model scores.png
│   ├── Combined 14 models plot.png
│   ├── Feature Importance for the Log Reg model plot.png
│   ├── Meta model relative importance plot.png
│   ├── Rainfall by Month Plot.png
│   └── Rainfall by Season Plot.png
└── requirements.txt
```

---

## Data Source

Dataset from the [Kaggle Playground Series S5E3](https://www.kaggle.com/competitions/playground-series-s5e3) competition. The training set contains daily weather observations with features including humidity, pressure, temperature, wind speed, and cloud cover. The task is binary: predict whether it rained (`1`) or not (`0`).

---

## Setup

```bash
pip install -r requirements.txt
jupyter notebook Binary_Prediction_of_Rainfall.ipynb
```

> **Note:** Originally developed in Google Colab. When running locally, update data file paths from `/content/` to `data/`.

---

## Authors

Shilpa Sundar · Kevin Boyles (collaborator)