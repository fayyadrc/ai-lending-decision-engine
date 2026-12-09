"""Load the saved credit models and score applicants."""

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# shortcut: assumes the repo layout (src/credit_model -> models/), pass a folder to load() if installed elsewhere
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"

# The WoE scorecard's inputs: name -> (label, required). loan_to_income is calculated from loan_amnt.
FORM = {
    "fico_range_low": ("FICO score (low end of range)", True),
    "annual_inc": ("Annual income ($)", True),
    "loan_amnt": ("Loan amount ($)", True),
    "dti": ("Debt-to-income ratio (%)", True),
    "revol_bal": ("Revolving balance ($)", True),
    "tot_hi_cred_lim": ("Total credit limit ($)", True),
    "bc_open_to_buy": ("Unused bankcard credit ($)", False),
    "percent_bc_gt_75": ("Bankcards more than 75% used (%)", False),
    "num_actv_rev_tl": ("Active revolving accounts", True),
    "acc_open_past_24mths": ("Accounts opened in the last 24 months", True),
    "mths_since_recent_inq": ("Months since the last credit inquiry", False),
    "mo_sin_rcnt_tl": ("Months since the newest account was opened", True),
    "mths_since_recent_bc": ("Months since the newest bankcard was opened", False),
    "mo_sin_old_rev_tl_op": (
        "Months since the oldest revolving account was opened",
        True,
    ),
    "mo_sin_old_il_acct": ("Months since the oldest instalment loan was opened", False),
}


def log_odds(p):
    p = np.asarray(p, dtype=float)
    return np.log(p / (1 - p)).reshape(-1, 1)


def expected_value(
    pd_, rate, *, cost_of_funds, lgd, years_repaid, years_default, exposure_share
):
    """Expected profit per dollar lent over the loan's life. rate and cost_of_funds are yearly fractions.

    years_* are dollar-years per dollar lent; exposure_share is the share of the loan still owed at default.
    """
    # shortcut: ignores late fees and the funding cost of a defaulted balance while it's being recovered
    margin = np.asarray(rate) - cost_of_funds
    return (1 - pd_) * margin * years_repaid + pd_ * (
        margin * years_default - lgd * exposure_share
    )


@dataclass
class CreditModel:
    models: (
        dict  # name -> fitted model: "LightGBM", "logistic regression", "WoE scorecard"
    )
    platt: dict  # name -> recalibration fitted on Jan-Jun 2015
    inputs: dict  # name -> input columns
    lightgbm_categories: dict
    version: str
    metadata: dict = field(default_factory=dict)

    def predict_pd(self, data: pd.DataFrame, model: str = "LightGBM") -> np.ndarray:
        """Recalibrated PD for each row. data needs the model's inputs (see features.add_features)."""
        X = data[self.inputs[model]]
        if model == "LightGBM":
            X = X.astype(self.lightgbm_categories)
        raw = self.models[model].predict_proba(X)[:, 1]
        return self.platt[model].predict_proba(log_odds(raw))[:, 1]

    def score_applicant(self, values: dict, reasons: int = 4) -> dict:
        """One applicant's details (keys of FORM) -> scorecard PD, points and the inputs that cost the most points."""
        row = {}
        for name, (label, required) in FORM.items():
            v = values.get(name)
            if (
                v is None
                or v is pd.NA
                or (isinstance(v, (float, np.floating)) and np.isnan(v))
            ):
                if required:
                    raise ValueError(f"{label} is required")
                v = np.nan
            elif (
                isinstance(v, bool)
                or not isinstance(v, (int, float, np.number))
                or not np.isfinite(v)
                or v < 0
            ):
                raise ValueError(f"{label} must be a number of 0 or more")
            row[name] = float(v)
        if row["annual_inc"] == 0:
            raise ValueError("Annual income must be above 0")
        row["loan_to_income"] = row["loan_amnt"] / row["annual_inc"]

        X = pd.DataFrame([row])[self.inputs["WoE scorecard"]]
        got, lost = 0.0, {}
        for name, t in self.points_tables.items():
            x = X[name].iloc[0]
            p = (
                t["missing"]
                if np.isnan(x)
                else t["points"][np.searchsorted(t["splits"], x, side="right")]
            )
            got, lost[name] = got + p, t["best"] - p
        points = float(self.models["WoE scorecard"].score(X)[0])
        assert abs(got - points) < 1e-6, (
            "reason-code points don't add up to the scorecard's total"
        )
        top = sorted(
            # same rule as app/index.html: under half a point rounds to 0 on the page
            ((n, p) for n, p in lost.items() if p >= 0.5),
            key=lambda item: -item[1],
        )[:reasons]
        return {
            "PD": float(self.predict_pd(X, "WoE scorecard")[0]),
            "points": points,
            "reasons": [{"input": n, "points_lost": round(p, 2)} for n, p in top],
        }

    @cached_property
    def points_tables(self) -> dict:
        """Each scorecard input's bin edges and points (also exported to app/scorecard.js).

        Bin i covers splits[i-1] <= x < splits[i]; missing values get their own points.
        """
        scorecard = self.models["WoE scorecard"]
        table = scorecard.table(style="detailed")
        tables = {}
        for name in self.inputs["WoE scorecard"]:
            rows = table[table["Variable"] == name]
            splits = scorecard.binning_process_.get_binned_variable(name).splits
            points = rows.loc[~rows["Bin"].isin(["Special", "Missing"]), "Points"]
            missing = float(rows.loc[rows["Bin"] == "Missing", "Points"].iloc[0])
            assert len(points) == len(splits) + 1, name
            tables[name] = {
                "name": name,
                "splits": [float(s) for s in splits],
                "points": points.astype(float).tolist(),
                "missing": missing,
                "best": float(max(points.astype(float).max(), missing)),
            }
        return tables

    def expected_value(self, pd_, rate, cost_of_funds=None):
        """expected_value() with the LGD and margin inputs measured when the model was built."""
        m = self.metadata["margin"]
        return expected_value(
            pd_,
            rate,
            cost_of_funds=m["cost_of_funds"]
            if cost_of_funds is None
            else cost_of_funds,
            lgd=self.metadata["lgd"],
            years_repaid=m["years_repaid"],
            years_default=m["years_default"],
            exposure_share=m["exposure_share"],
        )

    def save(self, folder: Path, metadata: dict) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        bundle = {
            k: getattr(self, k)
            for k in ["version", "models", "platt", "inputs", "lightgbm_categories"]
        }
        joblib.dump(bundle, folder / "models.joblib")
        (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def load(version: str = "credit-v1", folder: Path | None = None) -> CreditModel:
    """Load a saved model version, built by notebooks/credit_model.ipynb."""
    folder = Path(folder) if folder else MODELS_DIR / version
    if not (folder / "models.joblib").exists():
        raise FileNotFoundError(
            f"No models in {folder}: run notebooks/credit_model.ipynb to build them"
        )
    bundle = joblib.load(folder / "models.joblib")
    metadata = json.loads((folder / "metadata.json").read_text())
    if bundle["version"] != metadata["version"]:
        raise ValueError(
            f"{folder}: models.joblib and metadata.json are from different versions"
        )
    return CreditModel(**bundle, metadata=metadata)
