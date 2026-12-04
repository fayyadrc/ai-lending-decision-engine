# AI Lending Decision Engine

Decides whether to approve, decline or refer a loan application. Work in progress.

## Two models, two risks

A lender can lose money in two different ways, so each one gets its own model:

- **Credit model:** the applicant is genuine but might not pay the loan back. Trained on Lending Club loans, it estimates the probability of default.
- **Fraud model:** the application itself might be fake. Trained on the Bank Account Fraud (BAF) dataset, it estimates the probability of fraud (target: `fraud_bool`).

A decision policy combines the two scores into one outcome.

## Roadmap

- [ ] Credit model
- [ ] Fraud model
- [ ] Decision policy
- [ ] AI agent that runs a test application from start to finish: collects the applicant's details, runs a mock KYC (identity) check, scores the application with both models and returns the decision with its reasons

Data isn't committed. Download [Lending Club](https://www.kaggle.com/datasets/wordsforthewise/lending-club) and [Bank Account Fraud](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022) from Kaggle into `data/`.

```bash
uv sync
uv run jupyter lab
```
