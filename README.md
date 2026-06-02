# 🏠 Linear Regression — House Price Prediction

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?style=flat-square&logo=scikit-learn)
![Pandas](https://img.shields.io/badge/Pandas-2.x-green?style=flat-square&logo=pandas)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.x-purple?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

A **complete, end-to-end Linear Regression project** on the California Housing dataset demonstrating every step from raw data exploration to model evaluation, VIF-based multicollinearity analysis, and actionable insights — ready to present in interviews or portfolios.

---

## 📋 Table of Contents

1. [Project Overview](#project-overview)
2. [Dataset Description](#dataset-description)
3. [Project Structure](#project-structure)
4. [Setup & Installation](#setup--installation)
5. [How to Run](#how-to-run)
6. [EDA Findings](#eda-findings)
7. [Model Results](#model-results)
8. [Visualisations](#visualisations)
9. [Coefficient Interpretation](#coefficient-interpretation)
10. [Multicollinearity (VIF)](#multicollinearity-vif)
11. [Model Comparison](#model-comparison)
12. [Strengths & Limitations](#strengths--limitations)
13. [Possible Improvements](#possible-improvements)
14. [Interview Q&A](#interview-qa)

---

## Project Overview

This project implements **Simple** and **Multiple Linear Regression** from scratch using `scikit-learn` to predict **median house values** in California. It covers:

- 📊 Exploratory Data Analysis (EDA)
- 🧹 Missing value handling and feature scaling
- 📈 Simple LR with the single best predictor (`Median Income`)
- 📈 Multiple LR with all 8 features
- ✅ Full model evaluation: MAE, MSE, RMSE, R²
- 🔍 Multicollinearity detection using VIF
- 📉 Rich visualisations (8 plots)
- 💬 Interview-ready Q&A

---

## Dataset Description

| Property | Value |
|---|---|
| **Source** | `sklearn.datasets.fetch_california_housing` |
| **Samples** | 20,640 |
| **Features** | 8 numeric |
| **Target** | Median House Value (`$100,000` units) |
| **Missing values** | ~5% injected artificially to demonstrate handling |

### Features

| Feature | Description |
|---|---|
| `Median Income` | Median income in the block group (in $10,000s) |
| `House Age` | Median house age in the block group |
| `Avg Rooms` | Average number of rooms per household |
| `Avg Bedrooms` | Average number of bedrooms per household |
| `Population` | Total population of the block group |
| `Avg Occupancy` | Average number of household members |
| `Latitude` | Geographic latitude |
| `Longitude` | Geographic longitude |

### Target
- **`Median House Value`** — Median house value for the block group, in units of $100,000

---

## Project Structure

```
t3/
├── data/
│   ├── housing.csv            # Dataset (with injected nulls for realism)
│   ├── model_comparison.csv   # Metric comparison: Simple vs Multiple LR
│   └── coefficients.csv       # MLR coefficient table
├── plots/
│   ├── 01_correlation_heatmap.png
│   ├── 02_feature_distributions.png
│   ├── 03_scatter_plots.png
│   ├── 04_simple_regression_line.png
│   ├── 05_multiple_regression_actual_vs_predicted.png
│   ├── 06_simple_regression_actual_vs_predicted.png
│   ├── 07_residuals_plot.png
│   └── 08_vif_bar_chart.png
├── linear_regression_project.py   # ← Main script (run this)
├── interview_qa.md                # Interview Q&A
├── requirements.txt
└── README.md
```

---

## Setup & Installation

**Prerequisites**: Python 3.8+

```bash
# Clone the repository
git clone https://github.com/your-username/linear-regression-house-price.git
cd linear-regression-house-price

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

```
pandas
numpy
scikit-learn
matplotlib
seaborn
statsmodels
```

---

## How to Run

```bash
python linear_regression_project.py
```

The script will:
1. Download and save the dataset to `data/housing.csv`
2. Print EDA summary, model metrics, coefficients, and VIF table
3. Save all 8 plots to `plots/`
4. Save model comparison to `data/model_comparison.csv`

**Expected runtime**: ~10–20 seconds

---

## EDA Findings

### Dataset Overview
- **20,640** samples × **9 columns** (8 features + 1 target)
- All features are numeric (float64) — no categorical encoding required
- ~5% missing values injected and imputed using **column medians**

### Missing Value Handling
```python
# Median imputation for all features
df[col].fillna(df[col].median(), inplace=True)
```

### Key Correlations (with Median House Value)
| Feature | Correlation |
|---|---|
| Median Income | **+0.688** (strongest positive) |
| Avg Rooms | +0.151 |
| House Age | +0.105 |
| Avg Bedrooms | +0.046 |
| Population | −0.025 |
| Avg Occupancy | −0.023 |
| Longitude | **−0.046** |
| Latitude | **−0.142** |

> **Median Income** is by far the strongest predictor — hence chosen for Simple Linear Regression.

---

## Model Results

### Simple Linear Regression (Median Income only)

| Metric | Value |
|---|---|
| MAE | ~0.6186 |
| MSE | ~0.7220 |
| RMSE | ~0.8497 |
| **R²** | **~0.4770** |

> Explains **~47.7%** of variance in house prices with just one feature.

### Multiple Linear Regression (all 8 features)

| Metric | Value |
|---|---|
| MAE | ~0.5326 |
| MSE | ~0.5286 |
| RMSE | ~0.7270 |
| **R²** | **~0.6100** |

> Explains **~61.0%** of variance — a significant improvement over Simple LR.

---

## Visualisations

### 1. Correlation Heatmap
`plots/01_correlation_heatmap.png`
Shows pairwise correlations between all features. Median Income stands out as the most correlated with the target.

### 2. Feature Distributions
`plots/02_feature_distributions.png`
Histograms for all 8 features and the target. Several features (Population, Avg Rooms) are right-skewed — log transformation could help.

### 3. Scatter Plots — Features vs Target
`plots/03_scatter_plots.png`
Each feature plotted against Median House Value with a trend line. Clear linear relationship visible for Median Income.

### 4. Simple LR — Regression Line
`plots/04_simple_regression_line.png`
Regression line plotted over the scatter cloud with the equation and R² annotated.

### 5. Multiple LR — Actual vs Predicted
`plots/05_multiple_regression_actual_vs_predicted.png`
Points closer to the diagonal indicate better predictions. Multiple LR shows much tighter clustering.

### 6. Simple LR — Actual vs Predicted
`plots/06_simple_regression_actual_vs_predicted.png`
More scatter compared to Multiple LR — confirms Simple LR is less accurate.

### 7. Residuals Plot
`plots/07_residuals_plot.png`
Residuals vs predicted values (should be random) and residual distribution (should be normal). Some heteroscedasticity visible at higher values — a known limitation of this dataset.

### 8. VIF Bar Chart
`plots/08_vif_bar_chart.png`
Visual representation of VIF values per feature. Green = acceptable, Yellow = moderate, Red = high.

---

## Coefficient Interpretation

From Multiple Linear Regression (features standardised):

| Feature | Coefficient | Interpretation |
|---|---|---|
| Median Income | ~+0.85 | **Strongest positive effect** — higher income → higher house value |
| Latitude | ~−0.87 | Moving north (↑ latitude) decreases prices in CA |
| Longitude | ~−0.83 | Moving east (↑ longitude) decreases prices in CA |
| House Age | ~+0.12 | Older houses in CA tend to be in better locations |
| Avg Rooms | ~+0.08 | More rooms → higher value |
| Population | ~−0.01 | Denser areas slightly lower value |
| Avg Occupancy | ~−0.04 | More occupants per house → lower value |
| Avg Bedrooms | ~+0.07 | More bedrooms → modest price increase |

> **Important**: Coefficients are from *standardised* features — magnitudes are directly comparable.

---

## Multicollinearity (VIF)

Variance Inflation Factor measures how much a feature's variance is inflated due to correlation with other features.

| VIF Range | Interpretation |
|---|---|
| VIF < 5 | ✅ No significant multicollinearity |
| VIF 5–10 | ⚠️ Moderate multicollinearity |
| VIF > 10 | ❌ High multicollinearity — consider removing feature |

From this project's VIF analysis (after scaling), all features showed **VIF < 10**, indicating acceptable multicollinearity. Avg Rooms and Avg Bedrooms had the highest VIF (~5–7) as expected.

---

## Model Comparison

| Metric | Simple LR | Multiple LR | Improvement |
|---|---|---|---|
| MAE | ~0.619 | ~0.533 | **~14%** ↓ |
| MSE | ~0.722 | ~0.529 | **~27%** ↓ |
| RMSE | ~0.850 | ~0.727 | **~14%** ↓ |
| R² | ~0.477 | ~0.610 | **+27.9%** |

### Conclusion
**Multiple Linear Regression significantly outperforms Simple LR** because:
- It captures the combined effect of geography (Latitude/Longitude)
- House Age and occupancy patterns add predictive signal
- R² improves from 47.7% → 61.0%

---

## Strengths & Limitations

### ✅ Strengths
- Simple, interpretable model — coefficients have clear meaning
- Computationally efficient — scales to millions of rows
- No hyperparameters to tune (OLS solution)
- StandardScaler makes coefficients comparable across features

### ⚠️ Limitations
- Assumes linear relationships — some features have non-linear effects
- Sensitive to outliers (seen in residuals at high price ranges)
- House values capped at $500k in this dataset (censored data)
- Does not handle feature interactions automatically
- R² of 0.61 leaves 39% of variance unexplained

---

## Possible Improvements

| Improvement | Expected Gain |
|---|---|
| **Log-transform** skewed features (Population, Avg Rooms) | Reduce heteroscedasticity |
| **Polynomial features** for Median Income | Capture non-linear relationship |
| **Ridge/Lasso Regression** | Handle multicollinearity, improve generalisation |
| **Feature engineering**: distance to ocean, urban/rural indicator | Domain knowledge boost |
| **Gradient Boosting (XGBoost, LightGBM)** | R² > 0.85 expected |
| **Cross-validation** (k-fold) | More robust metric estimates |
| **Outlier removal** | Cleaner residuals, better fit |

---

## Interview Q&A

See [`interview_qa.md`](interview_qa.md) for detailed, interview-ready answers on:
- Regression assumptions
- Coefficient interpretation
- R² score
- MAE vs MSE
- Multicollinearity & VIF
- Simple vs Multiple Regression
- Regression vs Classification
- Regularisation (Ridge, Lasso, ElasticNet)
- Gradient Descent
- Effects of violating assumptions

---

## License

MIT License — free to use and modify for educational and commercial purposes.

---

*Built with ❤️ using Python, scikit-learn, Pandas, Matplotlib, Seaborn & Statsmodels*
