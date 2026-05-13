# Binary Prediction of Rainfall

A machine learning pipeline that predicts whether it will rain on a given day using a combination of classical ML models, ensemble methods, and meta-model stacking — with a focus on maximizing AUC-ROC.

---

## Overview

This project builds and compares **14 models** across three tiers:

| Tier | Models |
|---|---|
| Single models | Logistic Regression, Random Forest (x2), LightGBM (x2), XGBoost, CatBoost |
| Ensemble models | Soft Voting, Weighted Ensemble (x2), Stratified K-Fold Weighted Ensemble (x2) |
| Meta-model stacking | Logistic Regression stacker, LightGBM stacker |

The best-performing model — a **meta-model stacking approach (LGBM over OOF predictions)** — achieved the highest AUC-ROC on the held-out test set.

---

## Key Findings

- **Single models**: LightGBM and XGBoost outperformed Logistic Regression and Random Forest on raw AUC-ROC.
- **Ensembling**: Stratified K-Fold weighted ensembles consistently beat simple voting, demonstrating the value of cross-validated probability calibration.
- **Stacking**: A two-layer stacking architecture (base models → LGBM meta-learner) yielded the strongest generalization, with the meta-model learning to weight each base model's out-of-fold predictions.
- **Feature importance**: Humidity and pressure-related features dominated across both Logistic Regression coefficients and tree-based importance scores.
- **Temporal patterns**: Rainfall probability peaked in summer months, with a sharp drop through winter — confirming that season is a meaningful signal even when not explicitly engineered as a feature.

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

## Modeling Approach

### Data Preprocessing
- Missing values imputed via `SimpleImputer` (median strategy)
- Features standardized with `StandardScaler` inside `Pipeline` objects to prevent data leakage
- Class imbalance handled through `compute_class_weight` and model-level `scale_pos_weight`

### Base Models
Each model was tuned independently before being incorporated into ensemble/stacking layers:
- **Logistic Regression** — regularized with L2, used as a linear baseline and as the stacking meta-learner in Model 13
- **Random Forest** — grid-searched over depth and estimators
- **LightGBM** — early stopping with `log_evaluation` callback; gradient-based feature selection
- **XGBoost** — early stopping via `EarlyStopping` callback; depth-regularized
- **CatBoost** — native handling of categorical features; minimal preprocessing required

### Ensembling
- **Soft Voting**: averages predicted probabilities across models
- **Weighted Ensemble**: hand-tuned and grid-searched weights based on individual AUC-ROC
- **Stratified K-Fold Weighted Ensemble**: weights optimized within each fold to reduce variance

### Meta-Model Stacking
Out-of-fold (OOF) predictions from base models were used as features for a second-level learner, allowing the stacker to learn which models to trust in different regions of the feature space.

---

## Results

![All 14 models comparison](plots/Combined%2014%20models%20plot.png)

---

## Setup

```bash
pip install -r requirements.txt
jupyter notebook Binary_Prediction_of_Rainfall.ipynb
```

> **Note:** The notebook was originally developed in Google Colab. Update the data file paths from `/content/` to `data/` when running locally.

---

## Authors

Shilpa Sundar · Kevin Boyles (collaborator)