# 📋 Interview Q&A — Linear Regression

> Concise, interview-ready answers covering all key regression concepts.

---

## 1. What are the assumptions of Linear Regression?

Linear Regression relies on **five core assumptions** (often remembered as **LINE**):

| Assumption | Description |
|---|---|
| **Linearity** | Relationship between predictors and target is linear |
| **Independence** | Observations are independent of each other |
| **Normality** | Residuals (errors) are normally distributed |
| **Equal Variance (Homoscedasticity)** | Variance of residuals is constant across all predicted values |
| **No Multicollinearity** | Predictor variables are not highly correlated with each other |

> **How to check**: Residual plots, Q-Q plots, Breusch-Pagan test, VIF scores.

---

## 2. How do you interpret regression coefficients?

A coefficient **β** for feature **X** means:

> *"Holding all other features constant, a one-unit increase in X is associated with a β-unit change in the target variable Y."*

**Example** (from this project):
- `Median Income` coefficient ≈ **+0.82** → Every 1-unit increase in median income (scaled) increases the predicted house value by ~$82,000.
- `Average Occupancy` coefficient ≈ **−0.04** → More occupancy per household slightly decreases house value.
- **Positive coefficient** → Feature and target move in the same direction.
- **Negative coefficient** → Feature and target move in opposite directions.

> After standardisation (StandardScaler), the **magnitude** of coefficients can be directly compared — a larger absolute value means a stronger influence.

---

## 3. What does the R² Score mean?

**R² (Coefficient of Determination)** measures how much variance in the target variable is explained by the model.

$$R^2 = 1 - \frac{SS_{res}}{SS_{tot}}$$

| R² Value | Interpretation |
|---|---|
| 1.0 | Perfect fit — model explains all variance |
| 0.7–0.9 | Good fit |
| 0.5–0.7 | Moderate fit |
| < 0.5 | Poor fit |
| 0.0 | Model is no better than predicting the mean |
| Negative | Model is worse than predicting the mean |

**Limitation**: R² always increases when you add more features, even if they're irrelevant. Use **Adjusted R²** for multiple regression to penalise for unnecessary features.

---

## 4. What is the difference between MAE and MSE?

| Metric | Formula | Characteristics |
|---|---|---|
| **MAE** (Mean Absolute Error) | `mean(|y - ŷ|)` | Robust to outliers; same units as target |
| **MSE** (Mean Squared Error) | `mean((y - ŷ)²)` | Penalises large errors heavily; sensitive to outliers |
| **RMSE** (Root MSE) | `√MSE` | Same units as target; more interpretable than MSE |

**When to use which?**
- Use **MAE** when you want a straightforward average error and outliers are not critical.
- Use **MSE/RMSE** when large errors are especially bad and you want to penalise them more.
- **RMSE** is most commonly used in practice because it's in the same unit as the target.

---

## 5. What is Multicollinearity? How do you detect and handle it?

**Multicollinearity** occurs when two or more predictor variables are highly correlated, making it difficult to determine the individual effect of each predictor.

**Problems it causes:**
- Unstable, unreliable coefficient estimates
- Large standard errors for coefficients
- Makes the model sensitive to small changes in data

**Detection methods:**
- **Correlation matrix** — Look for |r| > 0.8 between predictors
- **VIF (Variance Inflation Factor)** — VIF > 5 is moderate; VIF > 10 is severe
  - `VIF = 1 / (1 - R²ᵢ)` where R²ᵢ is R² of regressing feature i on all other features

**How to handle:**
1. Remove one of the highly correlated features
2. Use **Ridge Regression** (L2 regularisation) — handles multicollinearity gracefully
3. Apply **Principal Component Analysis (PCA)** to decorrelate features
4. Combine correlated features (domain knowledge)

---

## 6. Simple vs Multiple Linear Regression — What's the difference?

| Aspect | Simple LR | Multiple LR |
|---|---|---|
| **Predictors** | 1 feature | 2+ features |
| **Equation** | `y = β₀ + β₁x` | `y = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ` |
| **Use case** | Quick exploratory analysis | Real-world predictions |
| **R² (this project)** | ~0.48 | ~0.61 |
| **Interpretability** | Very easy | Moderate |
| **Risk** | Underfitting | Multicollinearity |

> **Multiple LR almost always performs better** because it captures more information. However, it requires more careful feature selection and assumption checking.

---

## 7. Regression vs Classification — What's the difference?

| Aspect | Regression | Classification |
|---|---|---|
| **Target variable** | Continuous (e.g., price, temperature) | Categorical (e.g., spam/not spam, cat/dog) |
| **Output** | A number | A class label or probability |
| **Algorithms** | Linear Regression, Ridge, Lasso | Logistic Regression, SVM, Decision Trees |
| **Evaluation metrics** | MAE, MSE, RMSE, R² | Accuracy, Precision, Recall, F1, AUC-ROC |
| **Example** | Predicting house price | Predicting if a house will sell above $500k |

> **Tip**: Logistic Regression, despite its name, is a *classification* algorithm — it predicts probabilities that map to class labels.

---

## 8. What happens when Linear Regression assumptions are violated?

| Violated Assumption | Consequence | Fix |
|---|---|---|
| **Non-linearity** | Model systematically under/over-predicts; curved residual patterns | Add polynomial features; use non-linear models |
| **Non-independence** | Inflated standard errors; unreliable p-values | Time-series models (ARIMA); clustering |
| **Non-normal residuals** | Unreliable confidence intervals and hypothesis tests | Log-transform target; robust regression |
| **Heteroscedasticity** | Inefficient estimates; unreliable standard errors | Weighted least squares; log-transform features |
| **Multicollinearity** | Unstable coefficients; can flip signs | Ridge regression; PCA; remove correlated features |

> **Key rule**: Violations don't necessarily make predictions wrong, but they make *inference* (p-values, confidence intervals, coefficient interpretation) unreliable.

---

## 9. What is Gradient Descent and how does it relate to Linear Regression?

`sklearn.linear_model.LinearRegression` uses the **Normal Equation**:

$$\hat{\beta} = (X^T X)^{-1} X^T y$$

This gives the exact closed-form solution in one step. However, for **very large datasets**, the Normal Equation is computationally expensive (O(n³)).

In such cases, **Gradient Descent** is used:
- Start with random weights
- Iteratively adjust weights in the direction that minimises the cost function (MSE)
- Use `SGDRegressor` in sklearn for stochastic gradient descent

---

## 10. What is Regularisation in regression?

Regularisation adds a penalty to the loss function to prevent overfitting by discouraging overly large coefficients.

| Method | Penalty | Effect | sklearn class |
|---|---|---|---|
| **Ridge (L2)** | `λ Σβ²` | Shrinks all coefficients; handles multicollinearity | `Ridge` |
| **Lasso (L1)** | `λ Σ\|β\|` | Shrinks some to exactly zero; automatic feature selection | `Lasso` |
| **ElasticNet** | L1 + L2 combined | Balance of Ridge and Lasso | `ElasticNet` |

> Use **Ridge** when many features are useful. Use **Lasso** for automatic feature selection. Use **ElasticNet** for the best of both.
