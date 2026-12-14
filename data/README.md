# Data

`loan_risk_prediction_dataset.csv` — the **public** Kaggle *Loan Risk Prediction* set:

<https://www.kaggle.com/datasets/sohailkhan05/loan-risk-prediction>

It is public and freely downloadable, but it is still not committed to this repository: the `.gitignore` excludes `data/*.csv`, so the raw file stays local and every clone downloads it once. Download it from Kaggle and place it at:

```
data/loan_risk_prediction_dataset.csv
```

## Schema — 5,000 rows × 10 columns

| Column | Type | Notes |
|---|---|---|
| `Age` | int | 18–69, no gaps |
| `Income` | float | ≈$0–99k; 196 missing, plus 3 negative values in the raw file |
| `LoanAmount` | float | ≈$0–48k, mean ≈$20k; 28 negative values in the raw file |
| `CreditScore` | float | 300–849; 194 missing (≈3.9%) |
| `YearsExperience` | int | 0–39 |
| `Gender` | str | Female / Male |
| `Education` | str | 198 missing (≈4.0%) |
| `City` | str | Houston, New York, Chicago, San Francisco, … |
| `EmploymentType` | str | Salaried / Self-Employed / Unemployed |
| `LoanApproved` | int (0/1) | **target** — 1,151 approved (23.0%) / 3,849 rejected |

## Read this before using the target

`LoanApproved` is a record of a **past human decision**, not of whether the loan was **repaid**. Two consequences:

1. A model trained on it learns to reproduce the incumbent bank's approval behaviour, including whatever bias that behaviour contains. High accuracy means faithful imitation, not credit skill.
2. The data cannot tell you who *would have repaid*. The notebook therefore constructs a repayment outcome (Section 8) under stated assumptions before making any profit claim — those numbers show feasibility under the assumptions, not a forecast.

Negative incomes and negative loan amounts are impossible values and are set to `NaN` in the notebook, then imputed inside the scikit-learn pipeline so the fill is learned from training data only.
