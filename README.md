# AI Lending Decision Engine

Decides whether to approve, decline or refer a loan application. Work in progress.

## Two models, two risks

A lender can lose money in two different ways, so each one gets its own model:

- **Credit model:** the applicant is genuine but might not pay the loan back. Trained on Lending Club loans, it estimates the probability of default.
- **Fraud model:** the application itself might be fake. Trained on the Bank Account Fraud (BAF) dataset, it estimates the probability of fraud (target: `fraud_bool`).

A decision policy combines the two scores into one outcome.

## Roadmap

- [x] Credit model
- [ ] Fraud model
- [ ] Decision policy
- [ ] AI agent that runs a test application from start to finish: collects the applicant's details, runs a mock KYC (identity) check, scores the application with both models and returns the decision with its reasons

## Using the credit model

The `credit_model` package in `src/` loads the saved models (`models/credit-v1`) and scores applicants. It doesn't need the data.

```python
import credit_model

model = credit_model.load()  # credit-v1

# One applicant, with the WoE scorecard's 15 inputs (see credit_model.FORM)
result = model.score_applicant({
    "fico_range_low": 700, "annual_inc": 65_000, "loan_amnt": 12_000, "dti": 18.5,
    "revol_bal": 9_500, "tot_hi_cred_lim": 120_000, "bc_open_to_buy": 6_000,
    "percent_bc_gt_75": 33, "num_actv_rev_tl": 5, "acc_open_past_24mths": 3,
    "mths_since_recent_inq": None, "mo_sin_rcnt_tl": 8, "mths_since_recent_bc": 20,
    "mo_sin_old_rev_tl_op": 180, "mo_sin_old_il_acct": 120,
})
result["PD"], result["points"], result["reasons"]  # 0.084, 559.7, the inputs that cost the most points

# Many loans, with any of the three models: add the derived features to raw Lending Club columns first
pd_ = model.predict_pd(credit_model.add_features(loans), "LightGBM")

# Expected profit per dollar lent, at the 3% cost of funds the model was built with
model.expected_value(pd_, rate=0.12)
```

- **PDs are recalibrated** on Jan–Jun 2015 loans.
- **Bad input raises `ValueError`:** a missing required input, a negative or non-numeric value, or an income of 0.
- **Rebuilding the models:** `notebooks/credit_model.ipynb` trains them and saves them through the same package, so training and scoring share the feature code.
- **The calculator page:** `app/index.html` runs the same scorecard in the browser from `app/scorecard.js`.

```bash
uv run pytest
```

## Data

Data isn't committed. Download [Lending Club](https://www.kaggle.com/datasets/wordsforthewise/lending-club) and [Bank Account Fraud](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022) from Kaggle into `data/`.

```bash
uv sync
uv run jupyter lab
```
