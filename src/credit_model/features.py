"""Feature code shared by training (notebooks/credit_model.ipynb) and scoring."""

import numpy as np
import pandas as pd

# Lending Club columns known when someone applies, used as model inputs as they are
RAW_COLUMNS = [
    # the loan and the applicant
    "loan_amnt",
    "purpose",
    "annual_inc",
    "dti",
    "home_ownership",
    "verification_status",
    # credit history
    "fico_range_low",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "collections_12_mths_ex_med",
    "acc_now_delinq",
    "chargeoff_within_12_mths",
    "delinq_amnt",
    "pub_rec_bankruptcies",
    "tax_liens",
    # months since an event: null means it never happened, so keep the nulls
    "mths_since_last_delinq",
    "mths_since_last_record",
    "mths_since_last_major_derog",
    "mths_since_recent_bc_dlq",
    "mths_since_recent_revol_delinq",
    "mths_since_recent_bc",
    "mths_since_recent_inq",
    # balances and limits
    "tot_coll_amt",
    "tot_cur_bal",
    "total_rev_hi_lim",
    "tot_hi_cred_lim",
    "total_bal_ex_mort",
    "total_bc_limit",
    "total_il_high_credit_limit",
    "avg_cur_bal",
    "bc_open_to_buy",
    "bc_util",
    "percent_bc_gt_75",
    "pct_tl_nvr_dlq",
    "mort_acc",
    "acc_open_past_24mths",
    "mo_sin_old_il_acct",
    "mo_sin_old_rev_tl_op",
    "mo_sin_rcnt_rev_tl_op",
    "mo_sin_rcnt_tl",
    "num_accts_ever_120_pd",
    "num_actv_bc_tl",
    "num_actv_rev_tl",
    "num_bc_sats",
    "num_bc_tl",
    "num_il_tl",
    "num_op_rev_tl",
    "num_rev_accts",
    "num_rev_tl_bal_gt_0",
    "num_sats",
    "num_tl_120dpd_2m",
    "num_tl_30dpd",
    "num_tl_90g_dpd_24m",
    "num_tl_op_past_12m",
]
CATEGORICAL = ["purpose", "home_ownership", "verification_status"]
DERIVED = ["emp_years", "credit_history_months", "loan_to_income"]
FEATURES = (
    RAW_COLUMNS + DERIVED
)  # the 62 inputs of LightGBM and the logistic regression


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the derived features to a frame of raw Lending Club columns.

    Needs emp_length ("< 1 year", "10+ years", ...), earliest_cr_line and issue_d ("Aug-2003"),
    loan_amnt and annual_inc. The application date stands in for issue_d when scoring a new applicant.
    """
    out = df.copy()
    emp = out["emp_length"]
    out["emp_years"] = np.where(
        emp == "< 1 year", 0, emp.str.extract(r"(\d+)", expand=False).astype(float)
    )
    opened = pd.to_datetime(out["earliest_cr_line"], format="%b-%Y")
    issued = pd.to_datetime(out["issue_d"], format="%b-%Y")
    out["credit_history_months"] = (issued.dt.year - opened.dt.year) * 12 + (
        issued.dt.month - opened.dt.month
    )
    out["loan_to_income"] = out["loan_amnt"] / out["annual_inc"].replace(0, np.nan)
    return out
