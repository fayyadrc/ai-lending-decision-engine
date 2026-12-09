import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import credit_model
from credit_model import FEATURES, FORM, add_features

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def model():
    return credit_model.load()


@pytest.fixture(scope="module")
def page():
    """The scorecard export the web page uses, with the notebook's expected answers."""
    text = (ROOT / "app" / "scorecard.js").read_text()
    return json.loads(text.split("=", 1)[1].strip().rstrip(";"))


def test_add_features():
    raw = pd.DataFrame(
        {
            "emp_length": ["< 1 year", "1 year", "10+ years", None],
            "earliest_cr_line": ["Jan-2000", "Dec-2012", "Mar-2013", None],
            "issue_d": ["Mar-2013"] * 4,
            "loan_amnt": [10_000, 5_000, 1_000, 2_000],
            "annual_inc": [50_000, 0, 100_000, 40_000],
        }
    )
    out = add_features(raw)
    assert out["emp_years"].tolist()[:3] == [0, 1, 10] and np.isnan(
        out["emp_years"].iloc[3]
    )
    assert out["credit_history_months"].tolist()[:3] == [158, 3, 0] and np.isnan(
        out["credit_history_months"].iloc[3]
    )
    assert out["loan_to_income"].iloc[0] == 0.2 and np.isnan(
        out["loan_to_income"].iloc[1]
    )
    assert "emp_years" not in raw  # the input frame is left alone


def test_matches_web_page_examples(model, page):
    assert page["version"] == model.version
    for name, ex in page["examples"].items():
        result = model.score_applicant(ex["values"])
        assert result["PD"] == pytest.approx(ex["PD"], abs=1e-9), name
        assert result["points"] == pytest.approx(ex["points"], abs=1e-6), name


def test_points_tables_match_web_page(model, page):
    assert [model.points_tables[f["name"]] for f in page["features"]] == page[
        "features"
    ]


def test_riskier_applicant_gets_higher_pd(model, page):
    typical = page["examples"]["typical"]["values"]
    safer = model.score_applicant(typical | {"fico_range_low": 780, "dti": 5})["PD"]
    riskier = model.score_applicant(typical | {"fico_range_low": 660, "dti": 35})["PD"]
    assert safer < model.score_applicant(typical)["PD"] < riskier


def test_reason_codes(model, page):
    result = model.score_applicant(page["examples"]["riskier"]["values"])
    lost = [r["points_lost"] for r in result["reasons"]]
    assert 0 < len(lost) <= 4 and lost == sorted(lost, reverse=True) and min(lost) > 0
    assert result["reasons"][0]["input"] == "fico_range_low"


@pytest.mark.parametrize(
    "change, message",
    [
        ({"fico_range_low": None}, "FICO score (low end of range) is required"),
        ({"dti": -1}, "must be a number of 0 or more"),
        ({"dti": float("inf")}, "must be a number of 0 or more"),
        ({"loan_amnt": "12000"}, "must be a number of 0 or more"),
        ({"annual_inc": 0}, "Annual income must be above 0"),
    ],
)
def test_rejects_bad_input(model, page, change, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        model.score_applicant(page["examples"]["typical"]["values"] | change)


@pytest.mark.parametrize("blank", [None, float("nan"), np.float32("nan"), pd.NA])
def test_optional_inputs_can_be_missing(model, page, blank):
    optional = [k for k, (_, required) in FORM.items() if not required]
    values = page["examples"]["typical"]["values"] | dict.fromkeys(optional, blank)
    assert 0 < model.score_applicant(values)["PD"] < 1


@pytest.mark.parametrize("name", ["LightGBM", "logistic regression"])
def test_full_models_score_a_sparse_row(model, name):
    row = pd.DataFrame(
        [
            {f: np.nan for f in FEATURES}
            | {
                "purpose": "debt_consolidation",
                "home_ownership": "RENT",
                "verification_status": "Verified",
                "fico_range_low": 700,
                "annual_inc": 65_000,
                "loan_amnt": 12_000,
                "loan_to_income": 12_000 / 65_000,
                "dti": 18.5,
            }
        ]
    )
    pd_ = model.predict_pd(row, name)
    assert pd_.shape == (1,) and 0 < pd_[0] < 1


def test_expected_value(model):
    m = model.metadata["margin"]
    # a loan that can't default earns the margin for as long as the money is out
    assert model.expected_value(0.0, 0.12) == pytest.approx(
        (0.12 - m["cost_of_funds"]) * m["years_repaid"]
    )
    # a higher PD or a higher cost of funds can only lower the expected value
    assert model.expected_value(0.3, 0.12) < model.expected_value(0.1, 0.12)
    assert model.expected_value(0.1, 0.12, cost_of_funds=0.05) < model.expected_value(
        0.1, 0.12
    )
