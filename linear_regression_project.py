"""
============================================================
  Complete Linear Regression Project
  Dataset : California Housing (sklearn.datasets)
  Author  : Manoj Vallala
  Date    : 2026
============================================================
Steps covered:
  1.  Data Loading & Export
  2.  Exploratory Data Analysis (EDA)
  3.  Missing Value Injection & Handling
  4.  Feature Scaling (StandardScaler)
  5.  Visualizations (heatmap, histograms, scatter plots)
  6.  Simple Linear Regression  (MedInc -> MedHouseVal)
  7.  Multiple Linear Regression (all features)
  8.  Train / Test Split (80/20)
  9.  Model Evaluation  (MAE, MSE, RMSE, R^2)
  10. Regression line & Actual vs Predicted plots
  11. Residuals analysis
  12. Coefficient interpretation
  13. VIF (multicollinearity) analysis
  14. Model comparison & Summary
============================================================
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend -- saves files without a display
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")

# ── directory setup ──────────────────────────────────────────────────────────
os.makedirs("data",  exist_ok=True)
os.makedirs("plots", exist_ok=True)

# ── global plot style ────────────────────────────────────────────────────────
BG_COLOR  = "#0f1117"
TEXT_CLR  = "#e0e0e0"
ACC_COLOR = "#7c3aed"          # violet accent
ACC2      = "#06b6d4"          # cyan accent

plt.rcParams.update({
    "figure.facecolor":  BG_COLOR,
    "axes.facecolor":    "#1a1d2e",
    "axes.edgecolor":    "#2e3250",
    "axes.labelcolor":   TEXT_CLR,
    "axes.titlecolor":   TEXT_CLR,
    "xtick.color":       TEXT_CLR,
    "ytick.color":       TEXT_CLR,
    "text.color":        TEXT_CLR,
    "grid.color":        "#2e3250",
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
    "font.family":       "DejaVu Sans",
    "figure.dpi":        130,
})

SEP = "=" * 70

# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
print(SEP)
print("STEP 1 : LOADING DATASET")
print(SEP)

raw = fetch_california_housing(as_frame=True)
df  = raw.frame.copy()            # includes target column 'MedHouseVal'

# Rename for readability
FEATURE_NAMES = {
    "MedInc":     "Median Income",
    "HouseAge":   "House Age",
    "AveRooms":   "Avg Rooms",
    "AveBedrms":  "Avg Bedrooms",
    "Population": "Population",
    "AveOccup":   "Avg Occupancy",
    "Latitude":   "Latitude",
    "Longitude":  "Longitude",
    "MedHouseVal":"Median House Value",
}
df.rename(columns=FEATURE_NAMES, inplace=True)
TARGET   = "Median House Value"
FEATURES = [c for c in df.columns if c != TARGET]

print("Dataset loaded  ->  {:,} rows  x  {} columns".format(df.shape[0], df.shape[1]))
print("Features : {}".format(FEATURES))
print("Target   : {}\n".format(TARGET))

# ─────────────────────────────────────────────────────────────────────────────
# 2. INJECT MISSING VALUES (simulate real-world data)
# ─────────────────────────────────────────────────────────────────────────────
print(SEP)
print("STEP 2 : INJECTING ~5% MISSING VALUES (to demonstrate handling)")
print(SEP)

rng = np.random.default_rng(42)
for col in FEATURES:
    mask = rng.random(len(df)) < 0.05
    df.loc[mask, col] = np.nan

df.to_csv("data/housing.csv", index=False)
print("Dataset with missing values saved -> data/housing.csv")
print("\nMissing values per column:\n{}".format(df.isnull().sum().to_string()))
print("\nTotal missing : {:,}  ({:.2f}% of all cells)\n".format(
    df.isnull().sum().sum(),
    df.isnull().sum().sum() / df.size * 100
))

# ─────────────────────────────────────────────────────────────────────────────
# 3. EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
print(SEP)
print("STEP 3 : EXPLORATORY DATA ANALYSIS")
print(SEP)

print("\n-- Dataset Shape --")
print("  Rows    : {:,}".format(df.shape[0]))
print("  Columns : {}".format(df.shape[1]))

print("\n-- Data Types --")
print(df.dtypes.to_string())

print("\n-- Summary Statistics --")
pd.set_option("display.float_format", "{:.4f}".format)
print(df.describe().to_string())

corr = df.corr(numeric_only=True)
print("\n-- Correlation with '{}' --".format(TARGET))
print(corr[TARGET].sort_values(ascending=False).to_string())

# ─────────────────────────────────────────────────────────────────────────────
# 4. PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
print(SEP)
print("STEP 4 : PREPROCESSING")
print(SEP)

# 4a. Fill missing values with column median
df_clean = df.copy()
for col in df_clean.columns:
    if df_clean[col].isnull().any():
        median_val = df_clean[col].median()
        df_clean[col] = df_clean[col].fillna(median_val)   # assignment -- works in all Pandas versions

print("Missing after imputation : {}".format(df_clean.isnull().sum().sum()))

X = df_clean[FEATURES]
y = df_clean[TARGET]

# 4b. Train / Test split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
print("\nTrain set : {:,} samples".format(X_train.shape[0]))
print("Test  set : {:,} samples".format(X_test.shape[0]))

# 4c. Feature Scaling
scaler         = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=FEATURES)
X_test_scaled_df  = pd.DataFrame(X_test_scaled,  columns=FEATURES)

print("\nFeature scaling (StandardScaler) applied.\n")

# ─────────────────────────────────────────────────────────────────────────────
# 5. VISUALISATIONS -- EDA
# ─────────────────────────────────────────────────────────────────────────────
print(SEP)
print("STEP 5 : GENERATING EDA VISUALISATIONS")
print(SEP)

# -- Plot 1 : Correlation Heatmap ---------------------------------------------
fig, ax = plt.subplots(figsize=(11, 9))
mask = np.triu(np.ones_like(corr, dtype=bool))
cmap = sns.diverging_palette(220, 20, as_cmap=True)
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap=cmap,
            linewidths=0.5, linecolor="#2e3250",
            annot_kws={"size": 8}, ax=ax,
            cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Heatmap", fontsize=16, fontweight="bold", pad=18)
plt.tight_layout()
plt.savefig("plots/01_correlation_heatmap.png", bbox_inches="tight")
plt.close()
print("  [OK] plots/01_correlation_heatmap.png")

# -- Plot 2 : Feature Distributions -------------------------------------------
fig, axes = plt.subplots(3, 3, figsize=(15, 11))
axes = axes.flatten()
for i, col in enumerate(df_clean.columns):
    axes[i].hist(df_clean[col], bins=40, color=ACC_COLOR, edgecolor="#1a1d2e", alpha=0.85)
    axes[i].set_title(col, fontsize=10, fontweight="bold")
    axes[i].set_xlabel("Value", fontsize=8)
    axes[i].set_ylabel("Frequency", fontsize=8)
    axes[i].grid(True)
fig.suptitle("Feature Distributions", fontsize=17, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("plots/02_feature_distributions.png", bbox_inches="tight")
plt.close()
print("  [OK] plots/02_feature_distributions.png")

# -- Plot 3 : Scatter Plots -- Features vs Target -----------------------------
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
axes = axes.flatten()
colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(FEATURES)))
for i, feat in enumerate(FEATURES):
    # drop any residual NaNs for this pair before plotting / fitting
    pair = df_clean[[feat, TARGET]].dropna()
    axes[i].scatter(pair[feat], pair[TARGET],
                    alpha=0.15, s=4, color=colors[i])
    m, b = np.polyfit(pair[feat].values, pair[TARGET].values, 1)
    xline = np.linspace(pair[feat].min(), pair[feat].max(), 200)
    axes[i].plot(xline, m * xline + b, color="#ff6b6b", linewidth=1.8, label="Trend")
    axes[i].set_xlabel(feat, fontsize=9)
    axes[i].set_ylabel(TARGET, fontsize=9)
    axes[i].set_title("{} vs {}".format(feat, TARGET), fontsize=9, fontweight="bold")
    axes[i].grid(True)
fig.suptitle("Feature vs {} -- Scatter Plots".format(TARGET),
             fontsize=16, fontweight="bold")
plt.tight_layout()
plt.savefig("plots/03_scatter_plots.png", bbox_inches="tight")
plt.close()
print("  [OK] plots/03_scatter_plots.png")

# ─────────────────────────────────────────────────────────────────────────────
# 6. SIMPLE LINEAR REGRESSION  (best single predictor -> Median Income)
# ─────────────────────────────────────────────────────────────────────────────
print(SEP)
print("STEP 6 : SIMPLE LINEAR REGRESSION  (Median Income -> Median House Value)")
print(SEP)

SIMPLE_FEAT = "Median Income"

X_simple_train = X_train_scaled_df[[SIMPLE_FEAT]]
X_simple_test  = X_test_scaled_df[[SIMPLE_FEAT]]

slr = LinearRegression()
slr.fit(X_simple_train, y_train)
y_pred_slr = slr.predict(X_simple_test)

mae_slr  = mean_absolute_error(y_test, y_pred_slr)
mse_slr  = mean_squared_error(y_test, y_pred_slr)
rmse_slr = np.sqrt(mse_slr)
r2_slr   = r2_score(y_test, y_pred_slr)

print("  Intercept  : {:.4f}".format(slr.intercept_))
print("  Coefficient: {:.4f}".format(slr.coef_[0]))
print("\n  MAE  : {:.4f}".format(mae_slr))
print("  MSE  : {:.4f}".format(mse_slr))
print("  RMSE : {:.4f}".format(rmse_slr))
print("  R^2  : {:.4f}\n".format(r2_slr))

# -- Plot 4 : Regression Line (Simple LR) -------------------------------------
fig, ax = plt.subplots(figsize=(10, 6))
x_vals  = X_simple_test[SIMPLE_FEAT].values
sort_idx = np.argsort(x_vals)
ax.scatter(x_vals, y_test, alpha=0.25, s=10, color=ACC2, label="Actual Data")
ax.plot(x_vals[sort_idx], y_pred_slr[sort_idx],
        color="#ff6b6b", linewidth=2.2, label="Regression Line")
ax.set_xlabel("{} (scaled)".format(SIMPLE_FEAT), fontsize=12)
ax.set_ylabel(TARGET, fontsize=12)
ax.set_title("Simple Linear Regression -- Regression Line",
             fontsize=14, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True)
eq_text = "y = {:.3f} x + {:.3f}\nR^2 = {:.3f}".format(
    slr.coef_[0], slr.intercept_, r2_slr)
ax.text(0.05, 0.90, eq_text, transform=ax.transAxes,
        fontsize=11, color="#ffd700",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#1a1d2e", edgecolor=ACC_COLOR))
plt.tight_layout()
plt.savefig("plots/04_simple_regression_line.png", bbox_inches="tight")
plt.close()
print("  [OK] plots/04_simple_regression_line.png")

# -- Plot 6 : Actual vs Predicted -- Simple LR --------------------------------
fig, ax = plt.subplots(figsize=(8, 7))
ax.scatter(y_test, y_pred_slr, alpha=0.3, s=12, color=ACC_COLOR)
lims = [min(y_test.min(), y_pred_slr.min()),
        max(y_test.max(), y_pred_slr.max())]
ax.plot(lims, lims, "--", color="#ff6b6b", linewidth=1.8, label="Perfect Prediction")
ax.set_xlabel("Actual Values", fontsize=12)
ax.set_ylabel("Predicted Values", fontsize=12)
ax.set_title("Simple LR -- Actual vs Predicted", fontsize=14, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True)
plt.tight_layout()
plt.savefig("plots/06_simple_regression_actual_vs_predicted.png", bbox_inches="tight")
plt.close()
print("  [OK] plots/06_simple_regression_actual_vs_predicted.png")

# ─────────────────────────────────────────────────────────────────────────────
# 7. MULTIPLE LINEAR REGRESSION
# ─────────────────────────────────────────────────────────────────────────────
print(SEP)
print("STEP 7 : MULTIPLE LINEAR REGRESSION  (all 8 features)")
print(SEP)

mlr = LinearRegression()
mlr.fit(X_train_scaled_df, y_train)
y_pred_mlr = mlr.predict(X_test_scaled_df)

mae_mlr  = mean_absolute_error(y_test, y_pred_mlr)
mse_mlr  = mean_squared_error(y_test, y_pred_mlr)
rmse_mlr = np.sqrt(mse_mlr)
r2_mlr   = r2_score(y_test, y_pred_mlr)

coef_df = pd.DataFrame({
    "Feature":     FEATURES,
    "Coefficient": mlr.coef_,
    "Abs Coef":    np.abs(mlr.coef_),
}).sort_values("Abs Coef", ascending=False).reset_index(drop=True)

print("  Intercept : {:.4f}".format(mlr.intercept_))
print("\n  Coefficients:\n{}".format(coef_df[["Feature", "Coefficient"]].to_string(index=False)))
print("\n  MAE  : {:.4f}".format(mae_mlr))
print("  MSE  : {:.4f}".format(mse_mlr))
print("  RMSE : {:.4f}".format(rmse_mlr))
print("  R^2  : {:.4f}\n".format(r2_mlr))

# -- Plot 5 : Actual vs Predicted -- Multiple LR ------------------------------
fig, ax = plt.subplots(figsize=(8, 7))
ax.scatter(y_test, y_pred_mlr, alpha=0.3, s=12, color=ACC_COLOR)
lims = [min(y_test.min(), y_pred_mlr.min()),
        max(y_test.max(), y_pred_mlr.max())]
ax.plot(lims, lims, "--", color="#ff6b6b", linewidth=1.8, label="Perfect Prediction")
ax.set_xlabel("Actual Values", fontsize=12)
ax.set_ylabel("Predicted Values", fontsize=12)
ax.set_title("Multiple LR -- Actual vs Predicted", fontsize=14, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True)
plt.tight_layout()
plt.savefig("plots/05_multiple_regression_actual_vs_predicted.png", bbox_inches="tight")
plt.close()
print("  [OK] plots/05_multiple_regression_actual_vs_predicted.png")

# -- Plot 7 : Residuals -------------------------------------------------------
residuals = y_test.values - y_pred_mlr
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].scatter(y_pred_mlr, residuals, alpha=0.25, s=10, color=ACC_COLOR)
axes[0].axhline(0, color="#ff6b6b", linewidth=1.8, linestyle="--")
axes[0].set_xlabel("Predicted Values", fontsize=11)
axes[0].set_ylabel("Residuals", fontsize=11)
axes[0].set_title("Residuals vs Predicted (Multiple LR)",
                   fontsize=13, fontweight="bold")
axes[0].grid(True)

axes[1].hist(residuals, bins=50, color=ACC2, edgecolor="#1a1d2e", alpha=0.85)
axes[1].set_xlabel("Residual Value", fontsize=11)
axes[1].set_ylabel("Frequency", fontsize=11)
axes[1].set_title("Residual Distribution", fontsize=13, fontweight="bold")
axes[1].grid(True)

fig.suptitle("Residuals Analysis -- Multiple Linear Regression",
             fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig("plots/07_residuals_plot.png", bbox_inches="tight")
plt.close()
print("  [OK] plots/07_residuals_plot.png")

# ─────────────────────────────────────────────────────────────────────────────
# 8. MULTICOLLINEARITY -- VIF
# ─────────────────────────────────────────────────────────────────────────────
print(SEP)
print("STEP 8 : MULTICOLLINEARITY ANALYSIS (VIF)")
print(SEP)

vif_data = pd.DataFrame()
vif_data["Feature"] = FEATURES
vif_data["VIF"] = [
    variance_inflation_factor(X_train_scaled_df.values, i)
    for i in range(X_train_scaled_df.shape[1])
]
vif_data = vif_data.sort_values("VIF", ascending=False).reset_index(drop=True)

print(vif_data.to_string(index=False))
print("\n  Interpretation:")
print("    VIF < 5   -> No significant multicollinearity")
print("    VIF 5-10  -> Moderate multicollinearity")
print("    VIF > 10  -> High multicollinearity\n")

# -- Plot 8 : VIF Bar Chart ---------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6))
colors_vif = ["#ff6b6b" if v > 10 else "#ffd700" if v > 5 else ACC2
              for v in vif_data["VIF"]]
bars = ax.barh(vif_data["Feature"], vif_data["VIF"],
               color=colors_vif, edgecolor="#1a1d2e", height=0.6)
ax.axvline(5,  color="#ffd700", linestyle="--", linewidth=1.5, label="VIF = 5  (moderate)")
ax.axvline(10, color="#ff6b6b", linestyle="--", linewidth=1.5, label="VIF = 10 (high)")
for bar, val in zip(bars, vif_data["VIF"]):
    ax.text(val + 0.1, bar.get_y() + bar.get_height() / 2,
            "{:.2f}".format(val), va="center", fontsize=9, color=TEXT_CLR)
ax.set_xlabel("Variance Inflation Factor (VIF)", fontsize=12)
ax.set_title("Multicollinearity -- VIF Analysis", fontsize=14, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True, axis="x")
plt.tight_layout()
plt.savefig("plots/08_vif_bar_chart.png", bbox_inches="tight")
plt.close()
print("  [OK] plots/08_vif_bar_chart.png")

# ─────────────────────────────────────────────────────────────────────────────
# 9. MODEL COMPARISON
# ─────────────────────────────────────────────────────────────────────────────
print(SEP)
print("STEP 9 : MODEL COMPARISON")
print(SEP)

comparison = pd.DataFrame({
    "Metric":      ["MAE",    "MSE",    "RMSE",    "R2 Score"],
    "Simple LR":   [mae_slr,  mse_slr,  rmse_slr,  r2_slr],
    "Multiple LR": [mae_mlr,  mse_mlr,  rmse_mlr,  r2_mlr],
})

def improvement(metric, simple, multiple):
    if metric == "R2 Score":
        pct = (multiple - simple) / abs(simple) * 100
        return "+{:.2f} %".format(pct)
    else:
        pct = (simple - multiple) / simple * 100
        return "-{:.2f} %".format(pct)

comparison["Improvement"] = [
    improvement(m, s, mu)
    for m, s, mu in zip(comparison["Metric"],
                        comparison["Simple LR"],
                        comparison["Multiple LR"])
]

pd.set_option("display.float_format", "{:.4f}".format)
print(comparison.to_string(index=False))

comparison.to_csv("data/model_comparison.csv", index=False)
print("\n  Model comparison saved -> data/model_comparison.csv")

# ─────────────────────────────────────────────────────────────────────────────
# 10. COEFFICIENT INTERPRETATION TABLE
# ─────────────────────────────────────────────────────────────────────────────
print(SEP)
print("STEP 10: COEFFICIENT INTERPRETATION")
print(SEP)

print("\n  Multiple LR Coefficients (sorted by absolute value):\n")
print("  {:<20}  {:>12}  {:>12}  {}".format(
    "Feature", "Coefficient", "Direction", "Effect"))
print("  " + "-" * 70)
for _, row in coef_df.iterrows():
    direction = "Positive" if row["Coefficient"] > 0 else "Negative"
    print("  {:<20}  {:>12.4f}  {:>12}  1-unit change -> {:.4f} change in target".format(
        row["Feature"], row["Coefficient"], direction, abs(row["Coefficient"])))
print()

coef_df.to_csv("data/coefficients.csv", index=False)
print("  Coefficients saved -> data/coefficients.csv\n")

# ─────────────────────────────────────────────────────────────────────────────
# 11. FINAL SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print(SEP)
print("STEP 11: SUMMARY & FINDINGS")
print(SEP)

summary = """
  DATASET
  -------
  * California Housing Dataset  -- {:,} samples, {} features
  * Target variable : {}
  * Missing values injected (~5%) -> imputed using column medians
  * Features scaled with StandardScaler

  SIMPLE LINEAR REGRESSION  (predictor: {})
  ---------------------------------------------------
  * R^2 = {:.4f}  -> model explains {:.1f}% of variance
  * RMSE = {:.4f}  (units: $100,000)
  * MAE  = {:.4f}

  MULTIPLE LINEAR REGRESSION  (all {} features)
  ---------------------------------------------------------
  * R^2 = {:.4f}  -> model explains {:.1f}% of variance
  * RMSE = {:.4f}
  * MAE  = {:.4f}

  KEY FINDINGS
  ------------
  * Multiple LR significantly outperforms Simple LR
  * Strongest predictor : Median Income (positive correlation)
  * Latitude & Longitude have large coefficients (geography matters)
  * Avg Occupancy is negatively correlated (crowded -> lower value)
  * VIF analysis: no severe multicollinearity found after scaling

  STRENGTHS
  ---------
  * Linear Regression is interpretable, fast, and scalable
  * StandardScaler makes coefficients directly comparable

  LIMITATIONS
  -----------
  * Assumes linear relationships (non-linear patterns exist)
  * Sensitive to outliers (visible in residuals plot)
  * House prices are capped at $500k in this dataset

  IMPROVEMENTS
  ------------
  * Try Ridge / Lasso / ElasticNet for regularisation
  * Feature engineering (log-transform skewed features)
  * Polynomial features for non-linear relationships
  * Gradient Boosting or Random Forest for better accuracy
""".format(
    df.shape[0], len(FEATURES), TARGET,
    SIMPLE_FEAT, r2_slr, r2_slr * 100, rmse_slr, mae_slr,
    len(FEATURES), r2_mlr, r2_mlr * 100, rmse_mlr, mae_mlr
)

print(summary)

print(SEP)
print("ALL STEPS COMPLETE -- plots saved to plots/   data saved to data/")
print(SEP)
