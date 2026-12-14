# Lending in the Incumbent's Blind Spot

**A challenger-bank credit-decision audit and risk model — reverse-engineering an incumbent's approval rule from 5,000 past decisions, then testing whether the applicants it rejects would actually have repaid.**

MSc Business Analytics group coursework (SMM284, Bayes Business School) — a 4-person team project. The analysis, modelling and write-up are the team's; the dataset is the public Kaggle *Loan Risk Prediction* set.

---

## TL;DR

- The incumbent approves **23.0%** of 5,000 applicants, and its rule is simpler than its market position suggests: **be employed AND score above ~600**. Everything else sits at a 2–3% approval rate.
- That rigidity creates an addressable market: **433 applicants (≈9% of the book)** rejected on rule-bluntness rather than risk — **311 near-misses** (employed, score 550–600) and **122 thin-files** (employed, no score on file).
- Six model families were built to reproduce the decision. They **tie at the top** (test ROC-AUC **0.93**, stacking 0.933 / random forest 0.939). On a near-deterministic target, the ensemble of ensembles buys nothing over a single tree — that is the honest result, not a failure.
- The audit, not the accuracy, is the deliverable: **38 applicants were rejected despite a mean score of 719 and 100% employment** — they pass the incumbent's own rule — and **117 approvals look too generous** against its own pattern.
- The model **amplifies a gender gap that is absent in the raw data**: disparate-impact ratio 0.94 in the bank's decisions, **0.83 in the model's**. Fairness has to be tested at model level, not assumed from clean labels.
- Because no repayment field exists, a repayment outcome was **constructed** and documented. Under stated economics, scoring the rejected pool and lending at a 0.55 threshold turns ≈$294k net on 377 loans — **a feasibility test, not a forecast**. Hence: pilot, don't roll out.

---

## The business question

A new digital lender wants to enter a market held by an incumbent bank whose loan book we can see (5,000 applications, each with the bank's yes/no). The decision to inform is strategic, not technical:

> *Which segment of rejected applicants, if any, can the challenger profitably serve — and how should it underwrite them?*

Success is not a high accuracy score. It is a defensible answer to three questions a founder asks: how rigid is the incumbent's rule and who does it exclude; can those excluded applicants be scored well enough to lend to the good ones at controlled risk; and does the strategy survive contact with a repayment outcome, a fairness audit, and the limits of the data.

**The decision-maker** is the challenger's chief risk officer. **The output** is a target segment, a scoring model they can interrogate, and an honest account of what we do not know.

## Data

| Field | Detail |
|---|---|
| Source | Kaggle — [Loan Risk Prediction](https://www.kaggle.com/datasets/sohailkhan05/loan-risk-prediction) (public) |
| Shape | 5,000 rows × 10 columns |
| Numeric | `Age`, `Income`, `LoanAmount`, `CreditScore`, `YearsExperience` |
| Categorical | `Gender`, `Education`, `City`, `EmploymentType` |
| Target | `LoanApproved` — 1,151 approved (23.0%) / 3,849 rejected |
| Missing | `Education` 198, `Income` 196, `CreditScore` 194 (each <4%; 11.4% of rows have one gap) |

**The provenance point that shapes everything:** `LoanApproved` records a past *human decision*, not whether a loan was *repaid*. A model trained on it learns to imitate the bank's approval behaviour, bias included. We treat that as the central analytical fact rather than a footnote — which is why Section 8 builds a repayment outcome before making any profit claim.

The CSV is public, but it is not committed here (see [`data/README.md`](data/README.md)); the notebook runs if you drop it in `data/`.

## Method

1. **Cleaning, kept short because there is little to clean.** No duplicates; ages 18–69 and scores 300–849 are plausible; 3 negative incomes and 28 negative loan amounts are impossible, so they are set to `NaN` and imputed *inside the pipeline*. Median imputation for numeric fields, mode for categorical, fitted on training data only.
2. **EDA aimed at one question:** what drives the incumbent's decision, and is it applied consistently across groups? Employment × credit band, the full rule as a heatmap, missing-score behaviour, correlations, gender parity, feature distributions.
3. **Leakage-safe pipeline.** One stratified 80/20 split; every transformer inside a `Pipeline`, so no fill value or scaling constant ever sees the test set. 5-fold CV on train for comparison and tuning; the test set is touched once, at the end.
4. **Metric choice, argued as a business decision.** The book is 77% rejections, so accuracy is disqualified (reject-everyone scores 77%). **ROC-AUC** is the headline because the audit needs a *ranking*, not a threshold — it must survive the bank later moving its cut-off. The **confusion matrix** makes the two error types concrete, and **average precision** handles the rare positive class.
5. **Model ladder:** logistic regression → random forest → MLP → HistGradientBoosting / XGBoost → a stacking ensemble of the four. Same pipeline, same folds, same seed for every rung.
6. **Then the audit, not just the score.** Out-of-fold predictions over the whole book (nobody is scored by a model that trained on them) flag confident disagreements with the bank; permutation importance and SHAP explain *why*.
7. **Repayment and profit.** A constructed 0/1 repayment outcome, a second model family trained on it, then a threshold sweep with explicit unit economics.

## The rule, recovered

![The incumbent's decision rule](figures/02_incumbent_rule_heatmap.png)

Approval concentrates in one corner — employed **and** above 600 — at 70–73%. Below 600, or unemployed at any score, it is 2–3%. Two conditions joined by a logical AND, which is why a linear model cannot express it and why tree-based models should win.

![Employment × credit interaction](figures/01_approval_rate_employment_credit.png)

The score lift is not additive, it compounds: for salaried and self-employed applicants a score above 600 takes approval from ~3% to over 70%, while unemployed applicants stay near 3% whatever their score. Credit score correlates with the decision at 0.47, income at 0.19, and age, loan amount and experience at essentially zero.

One more edge: **a missing credit score behaves like a bad one** — 2% approval. Median-imputing those scores would quietly turn near-certain rejections into borderline cases, and in business terms it excludes thin-file applicants (often young or recently arrived) on a data gap rather than on evidence of risk. That is the second half of the blind spot.

![Applicants with no score on file](figures/03_missing_credit_score.png)

**The addressable market, sized:** 311 near-miss applicants (employed, score 550–600, mean income ≈$51.9k) and 122 thin-file applicants (employed, no score, ≈$50.7k) — 433 people, about 9% of the book, turned away on rule-bluntness.

## Results: the models tie

![Model scoreboard on the approval target](figures/08_model_scoreboard_approval.png)

| Model | CV ROC-AUC | Test ROC-AUC | Test AP |
|---|---|---|---|
| Stacking (ensemble of ensembles) | 0.9570 | 0.9334 | 0.8888 |
| Random Forest | 0.9563 | **0.9387** | **0.9036** |
| XGBoost | 0.9537 | 0.9206 | 0.8790 |
| HistGradientBoosting | 0.9516 | 0.9150 | 0.8867 |
| Neural Network (MLP) | 0.9367 | 0.9269 | 0.8614 |
| Logistic Regression | 0.9249 | 0.9113 | 0.8129 |
| Baseline (majority class) | 0.5000 | 0.5000 | 0.2300 |

On the 1,000 held-out applicants the final model reproduces the bank's decision with test ROC-AUC **0.933**, average precision 0.889 and 96% accuracy; of 230 approvable applicants it rejects 26 (false rejects), and of 770 rejectable it waves through 10.

**The honest reading:** every model from logistic regression upward recovers almost the same boundary, because the target is close to deterministic. The stacking ensemble tops the CV scoreboard by 0.0007 — inside the noise. Hyperparameter tuning moved CV AUC by a negligible amount, which confirms defaults were already near-optimal. Complexity has to be justified by results, and here a single gradient-boosted model would serve nearly as well at a fraction of the cost.

## What the audit finds

Using out-of-fold scores across the whole book and a deliberately strict definition of disagreement (>0.7 probability where the bank rejected, <0.3 where it approved):

| Disagreement | Count | Profile |
|---|---|---|
| Rejected by the bank, model would approve | **38** | mean score **719**, mean income **$54,245**, **100% employed** |
| Approved by the bank, model would reject | **117** | the approvals that look too generous against the bank's own pattern |

By the incumbent's *own* stated logic the 38 should have been approved — something outside the recorded data drove their rejection (underwriter discretion, process error, an unrecorded factor). These are precisely the files a compliance review should pull, and for the challenger a ready-made target list of creditworthy applicants, already scored and named rather than hypothetical.

## Fairness: clean labels, an unclean model

| Group | Model approval rate | TPR among bank-approved | N |
|---|---|---|---|
| Female | 19.4% | 86.4% | 510 |
| Male | 23.5% | 90.8% | 490 |

The bank's raw decisions were near-parity (22.3% vs 23.7%, disparate-impact ratio **0.942**), and mean credit score and income are near-identical across gender. The model makes it worse: **0.826**, just above the 0.80 adverse-impact floor, with a 4.4-point equal-opportunity gap — even though permutation importance puts `Gender` at ~0 and SHAP shows no direct weight on it.

That is the textbook route for bias to enter: not through the protected attribute, but through small correlations the model exploits to squeeze out accuracy. Deployment consequences go straight into the recommendation — drop `Gender` (and `City`) from a production model, and monitor fairness on live outcomes rather than trusting a clean training set. For a challenger the fairness risk and the commercial risk point the same way: a model that quietly under-approves women is turning away exactly the creditworthy applicants the strategy exists to capture.

![Permutation importance](figures/11_permutation_importance.png)

![SHAP summary](figures/12_shap_summary.png)

Permutation importance and SHAP agree, which is stronger evidence than either alone: credit score and employment carry the model, income is a distant third, and gender sits at zero.

## Closing the loop: repayment and profit

The data has no default field, so a repayment outcome is **constructed** — a logistic function of score, income, employment and experience, with a genuine noise term before the 0/1 draw, so the label *diverges* from the approval rule on purpose. Assumptions are stated in the notebook (Section 8 and Appendix B), including the load-bearing one: thin-file applicants are judged on their other features rather than condemned for a missing score.

| Pool | Repayment rate |
|---|---|
| Whole rejected pool | 22.8% |
| Near-miss (employed, score 550–600) | **31.2%** |
| Thin-file (employed, no score) | **30.3%** |
| Bank-approved pool | 63.2% |

Both target segments repay well above the pool they came from — that lift is the business case in one table.

![Repayment scoreboard](figures/13_model_scoreboard_repayment.png)

On this noisier target the models finally separate (logistic regression 0.8337 CV / 0.8443 test leads; stacking 0.8323 / 0.8438) — the comparison carries real information here, where on the approval task it carried none. Reading that ranking, instead of assuming the heaviest model wins, is the judgement that separates a useful comparison from a box-ticking one.

![Profit against the lending threshold](figures/14_profit_threshold_curve.png)

With illustrative unit economics — ≈$20k average principal, 30% net margin on a repaid loan, 50% loss given default — the profit curve peaks in the middle: **$294k net on 377 loans at a 0.55 threshold**, against **−$1.38M** if the threshold is dropped to 0.30. Lending too freely pulls in the risky end; lending too tightly leaves the book too small to matter. The magnitude is only as trustworthy as the constructed outcome, which is exactly why the recommendation is a pilot.

## Recommendation

1. **Enter through the near-miss and thin-file segments**, underwriting them with a calibrated repayment-probability model rather than a hard cut-off, and **pricing for risk instead of gating on it**.
2. **Start as a controlled pilot.** The repayment outcome is constructed, so the strategy must be validated against real default data at small size before any roll-out at the threshold the curve happens to favour.
3. **Train production on repayment, not on the incumbent's decision** — otherwise the model inherits the bias it was built to escape.
4. **Drop `Gender` and `City`**, keep SHAP explanations for every decision (the right-to-explanation asset), and re-audit fairness on the pilot's real outcomes.
5. **Set the threshold from the cost ratio, not from 0.5.** A false approval costs principal; a false rejection costs margin plus lifetime value. They are not symmetric.

The differentiation is honest and defensible: *we do not reject you for being a point under an arbitrary line, or for having no credit history — we price your risk.*

## Limitations

- **The target is a decision, not an outcome.** The deepest limitation: a high accuracy score here means we copied the bank's behaviour precisely, including any bias in it.
- **The repayment outcome is constructed**, so every profit figure is conditional on our assumptions. The second model recovers only the structure we built in.
- **The data is unusually clean** — near-independent features, a near-deterministic rule — so the modelling discipline transfers but the numbers are not forecasts for a live portfolio.
- **Thin-file exclusion is a fairness issue in its own right**: treating "no record" as "bad risk" can discriminate indirectly even without naming a protected attribute, and a challenger selling inclusion must not import the same logic.
- **GDPR and deployment**: lawful basis, data minimisation, and a route to explanation for rejected applicants would all be prerequisites in production.

## Repository structure

```
challenger-credit-decision-audit/
├── notebooks/
│   └── SMM284_loan_report_v4.ipynb   # full analysis and report, outputs included
├── figures/                          # key charts exported for this README
├── data/
│   └── README.md                     # data source, schema, access notes
├── requirements.txt
└── README.md
```

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# place loan_risk_prediction_dataset.csv in data/
jupyter lab notebooks/SMM284_loan_report_v4.ipynb
```

The notebook reads `../data/loan_risk_prediction_dataset.csv` and runs top to bottom, no manual steps, seed fixed at 42 (including the repayment-outcome construction). Runtime is a few minutes on CPU; the SHAP KernelExplainer section is the slow part. Every figure in this README is exported from the notebook's own outputs.

## Credits

Group 8, SMM284 coursework, MSc Business Analytics, Bayes Business School (City, University of London):

- Ben Crowe
- Samuel Matisonn
- Nigel Siam Yang Sim
- Idil Birsu Balaban

Dataset: public Kaggle *Loan Risk Prediction* set, not redistributed here.

*Maintainer's note: add one line stating your own contribution before linking this from a CV — e.g. "My contribution: EDA, the model comparison and the fairness audit."*
