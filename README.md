<div align="center">

# 🏙️ Communities & Crime — Violent Crime Prediction

**Predicting violent crimes per capita in US communities from socio-economic, demographic and policing data**

*Master's project · University of Luxembourg*

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8.0-F7931E?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.x-2E8B57)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![Test R²](https://img.shields.io/badge/Test%20R%C2%B2-0.640-blue)
![CQR coverage](https://img.shields.io/badge/90%25%20PI%20coverage-92.5%25-brightgreen)

</div>

---

> [!WARNING]
> **For academic analysis only — not for deployment.** The model has documented fairness limitations:
> on held-out test data, prediction error is **2.49× higher** for communities in the top quartile of
> `racepctblack`. Predictions are *associative*, not causal. See [Limitations & fairness](#%EF%B8%8F-limitations--fairness).

<p align="center">
  <img src="screenshots/interface.png" alt="Streamlit app: model configuration sidebar and community profile sliders" width="900">
</p>

## 📖 Overview

This project builds a regression model for **`ViolentCrimesPerPop`** (violent crimes per 100K population,
normalized to 0–1) using the [UCI Communities and Crime dataset](https://archive.ics.uci.edu/dataset/183/communities+and+crime):
**1,994 communities** and **122 predictive features** drawn from the 1990 US Census, the 1990 LEMAS police survey
and the 1995 FBI Uniform Crime Report.

The workflow emphasizes methodological honesty:

- 🔒 **Test set locked away on day one.** 199 communities held out before any EDA, touched once at the very end.
- ⚖️ **Every preprocessing choice decided empirically** with cross-validation (imputation, target transform, KNN *k*).
- 🧪 **A broad model sweep.** Linear models, tree ensembles, Optuna-tuned boosters, an MLP and a leak-free stacked ensemble.
- 📏 **Calibrated uncertainty** via Conformalized Quantile Regression (CQR).
- 🔍 **A fairness and honesty audit** with stratified error analysis and a race-free sensitivity model.

## 📊 Results

### Lock-box test set (199 held-out communities)

| Model | Test R² | Test MAE | Notes |
|---|:---:|:---:|---|
| **Spline-Ridge (GAM-style)** ✅ | **0.640** | **0.087** | Deployed: ~150× smaller and ~100× faster than the stack |
| Stacked ensemble | 0.641 | 0.085 | Dev CV R² 0.685; dev advantage did not transfer to test |

| Prediction intervals (CQR) | Value |
|---|:---:|
| Target coverage | 90% |
| Dev out-of-fold coverage | 88.6% |
| **Test coverage** | **92.5%** |
| Mean interval width | 0.367 |

### Development leaderboard (5-fold CV R²)

| Family | Best model | CV R² |
|---|---|:---:|
| Stacking | Stacked ensemble | **0.685** |
| Tree ensembles (Optuna-tuned) | CatBoost | 0.678 |
| Additive | Spline-Ridge | 0.676 |
| Linear | Ridge (CV) | 0.667 |
| Neural network | MLP (tuned) | 0.658 |
| Baseline | Dummy (mean) | −0.009 |

### Most predictive features (permutation importance)

`PctKids2Par` · `PctIlleg` · `racepctblack` · `racePctWhite` · `PctFam2Par` · `PctVacantBoarded` · …

## 🔬 Methodology

```mermaid
flowchart LR
    A[Raw data<br/>1,994 × 128] --> B[🔒 Lock-box split<br/>dev 1,795 / test 199]
    B --> C[EDA &<br/>feature diagnostics]
    C --> D[Imputation<br/>KNN k=3 + LEMAS indicator]
    D --> E[Target transform<br/>log 1+y]
    E --> F[Model sweep<br/>linear · trees · MLP · stack]
    F --> G[Spline-Ridge +<br/>CQR intervals]
    G --> H[Honesty &<br/>fairness audit]
    H --> I[🔓 Single test<br/>evaluation]
    I --> J[Streamlit app]
```

The full analysis lives in [`codebook.ipynb`](codebook.ipynb), in 16 documented steps:

<details>
<summary><b>Show all steps</b></summary>

| # | Step |
|:-:|---|
| 1 | Data loading and immediate test-set hold-out |
| 2 | Initial EDA on the development set |
| 3 | Feature-level EDA |
| 4 | Missing-value strategy: empirical comparison |
| 5 | Target transformation: empirical comparison |
| 6 | Baselines and the linear model family |
| 7 | Tree ensembles (default hyperparameters) |
| 8 | Hyperparameter tuning of tree ensembles via Optuna |
| 9 | Neural network with architecture and learning-rate search |
| 10 | Stacked ensemble with leak-free out-of-fold predictions |
| 11 | Smooth additive effects (splines) and Conformalized Quantile Regression |
| 12 | Feature importance and per-feature effects |
| 13 | Model honesty audit |
| 14 | Counterfactual analysis |
| 15 | Lock-box test evaluation |
| 16 | Save artifacts for Streamlit deployment |

</details>

**Key decisions backed by experiments:**

- **Missing values.** LEMAS police variables are missing for ~84% of communities. KNN imputation (k=3) plus a binary
  `lemas_observed` indicator scored best (CV R² 0.667). Only the indicator carries signal, not the imputed values.
- **Target transform.** `log(1+y)` beat `sqrt(y)` and the identity for the right-skewed target (skewness 1.51).

## 🖥️ Streamlit app

The interactive demo lets you:

- 🎚️ Adjust the **top 10 most predictive features** with sliders, or load a low, median or high-crime sample community.
- 🎯 See a **point prediction** with a **90% CQR prediction interval**.
- ⚠️ Get a flag when the community falls in the **Q4 stratum**, where the model is least accurate.
- 🔀 Explore **counterfactual scenarios** such as poverty reduction or housing rehabilitation.
- 🔁 Switch to the **race-free sensitivity model** (test R² 0.629) for comparison.

<p align="center">
  <img src="screenshots/interface_2.png" alt="Streamlit app: point prediction, 90% interval, Q4 flag and counterfactual scenarios table" width="800">
  <br>
  <sub><i>Low-crime sample community: prediction 0.103 with interval [0.000, 0.343], and the counterfactual scenarios table.</i></sub>
</p>

### Run it locally

```bash
git clone https://github.com/abhishekjha462000/Crime-Communities-ML-project.git
cd Crime-Communities-ML-project

python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

streamlit run streamlit_app.py
```

> [!NOTE]
> The saved spline models need **scipy 1.17.1** (pinned in `requirements.txt`). Other scipy versions either
> fail to load the models or crash on prediction. Python 3.13 is recommended.

## 📁 Project structure

```
Crime-Communities-ML-project/
├── codebook.ipynb            # Full analysis notebook (steps 1–16)
├── streamlit_app.py          # Interactive prediction demo
├── pipeline_components.py    # Custom sklearn transformers (needed to unpickle models)
├── requirements.txt
├── communities.data          # Raw UCI dataset
├── README.txt                # Original UCI dataset documentation & attribute list
├── screenshots/              # App screenshots used in this README
├── data_splits/
│   ├── dev.pkl               # Development set (1,795 communities)
│   └── test_LOCKED.pkl       # Lock-box test set (199 communities)
└── artifacts/
    ├── production_spline.joblib          # Deployed Spline-Ridge model
    ├── production_spline_no_race.joblib  # Race-free sensitivity model
    ├── production_q_low.joblib           # CQR lower quantile (LightGBM)
    ├── production_q_high.joblib          # CQR upper quantile (LightGBM)
    ├── production_stack.joblib           # Stacked ensemble (reference)
    ├── production_metadata.json          # Metrics, features, caveats
    └── *.csv / *.json                    # Experiment results from each step
```

## ⚖️ Limitations & fairness

| Stratum (`racepctblack`) | Test R² | Test MAE |
|---|:---:|:---:|
| Q4 (≥ 0.23, n=50) | 0.325 | 0.154 |
| Not Q4 (n=149) | 0.652 | 0.062 |
| **MAE ratio** | | **2.49×** |

- **Associative, not causal.** Counterfactuals show what the *model* predicts, not what an intervention would do.
  Per-community effects are much smaller than the prediction-interval width.
- **Race variables** add only modest lift (+0.0066 R² on dev). A race-free model is provided for comparison.
- **Historical data (1990–1995).** It reflects segregation, concentrated poverty and unequal public investment,
  which confound the race coefficients.
- **LEMAS values are not used meaningfully.** Only whether a community has LEMAS data carries signal.

## 📚 Data source

Redmond, M. (2009). *Communities and Crime* [Dataset]. UCI Machine Learning Repository.
Compiled from the 1990 US Census, the 1990 LEMAS survey and the 1995 FBI UCR.
See [`README.txt`](README.txt) for the full attribute descriptions.
