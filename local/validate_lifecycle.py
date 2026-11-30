"""
Local dry run of the full lifecycle (pandas + scikit-learn + xgboost), so the
numbers are known before running it in Snowflake. Mirrors snowflake/ scripts.

  train v1 : 2025-01 .. 2025-12
  test v1  : 2026-01 .. 2026-03   (holdout, pre-drift)
  serve    : 2026-04 .. 2026-10   (monthly monitoring; drift from 2026-07)
  train v2 : 2025-01 .. 2026-08   (includes 2 drifted months)
  compare  : 2026-09 .. 2026-10   (champion v1 vs challenger v2)

Usage: python validate_lifecycle.py --data ../data/appointments.csv
"""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss
from xgboost import XGBClassifier

CALLS_PER_CLINIC_DAY = 6   # front-desk capacity for reminder calls

NUMERIC = ["LEAD_TIME_DAYS", "APPT_HOUR", "DAY_OF_WEEK", "PRIOR_APPOINTMENTS", "PRIOR_NO_SHOWS",
           "PRIOR_NO_SHOW_RATE", "DISTANCE_MILES", "REMINDER_SENT", "NEW_PATIENT"]
CATEGORICAL = ["SPECIALTY", "VISIT_TYPE", "AGE_BAND"]
# PAYER is intentionally excluded from features (used only for fairness checks).


def prep(df):
    df = df.copy()
    df.columns = [c.upper() for c in df.columns]
    df["APPOINTMENT_DATE"] = pd.to_datetime(df["APPOINTMENT_DATE"])
    df["PRIOR_NO_SHOW_RATE"] = np.where(df.PRIOR_APPOINTMENTS > 0,
                                        df.PRIOR_NO_SHOWS / df.PRIOR_APPOINTMENTS.clip(lower=1), -1.0)
    df["REMINDER_SENT"] = df.REMINDER_SENT.astype(int)
    df["NEW_PATIENT"] = df.NEW_PATIENT.astype(int)
    return df


def features(df, cols=None):
    X = pd.get_dummies(df[NUMERIC + CATEGORICAL], columns=CATEGORICAL, dtype=float)
    if cols is not None:
        X = X.reindex(columns=cols, fill_value=0.0)
    return X


def capture_at_capacity(df, score_col):
    """Share of no-shows caught if each clinic calls its top-N riskiest appointments per day."""
    ranked = df.sort_values(score_col, ascending=False).groupby(["APPOINTMENT_DATE", "CLINIC_ID"]).head(CALLS_PER_CLINIC_DAY)
    return {
        "calls": int(len(ranked)),
        "precision": round(ranked.NO_SHOW.mean(), 3),
        "recall": round(ranked.NO_SHOW.sum() / df.NO_SHOW.sum(), 3),
        "random_precision": round(df.NO_SHOW.mean(), 3),
    }


def psi(expected, actual, bins=10):
    qs = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    e = np.histogram(expected, qs)[0] / len(expected)
    a = np.histogram(np.clip(actual, qs[0], qs[-1]), qs)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/appointments.csv")
    args = ap.parse_args()
    df = prep(pd.read_csv(args.data))
    d = df.APPOINTMENT_DATE

    train = df[d < "2026-01-01"]
    test = df[(d >= "2026-01-01") & (d < "2026-04-01")]
    serve = df[d >= "2026-04-01"].copy()

    Xtr = features(train)
    cols = list(Xtr.columns)
    params = dict(n_estimators=300, max_depth=4, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9,
                  eval_metric="logloss", random_state=7)
    v1 = XGBClassifier(**params).fit(Xtr, train.NO_SHOW)

    out = {}
    # --- 1. baseline vs model on holdout ------------------------------------
    test = test.assign(RULE=test.PRIOR_NO_SHOWS * 1000 + test.LEAD_TIME_DAYS,
                       V1=v1.predict_proba(features(test, cols))[:, 1])
    out["holdout"] = {
        "rows": len(test),
        "no_show_rate": round(test.NO_SHOW.mean(), 3),
        "auc_rule": round(roc_auc_score(test.NO_SHOW, test.RULE), 3),
        "auc_v1": round(roc_auc_score(test.NO_SHOW, test.V1), 3),
        "brier_v1": round(brier_score_loss(test.NO_SHOW, test.V1), 4),
        "capacity_rule": capture_at_capacity(test, "RULE"),
        "capacity_v1": capture_at_capacity(test, "V1"),
    }
    # --- 2. fairness by payer (not a feature) -------------------------------
    fair = {}
    for p, g in test.groupby("PAYER"):
        fair[p] = {"n": len(g), "no_show_rate": round(g.NO_SHOW.mean(), 3),
                   "mean_score": round(g.V1.mean(), 3), "auc": round(roc_auc_score(g.NO_SHOW, g.V1), 3)}
    out["fairness_by_payer"] = fair

    # --- 3. monitoring: monthly drift + performance -------------------------
    serve["V1"] = v1.predict_proba(features(serve, cols))[:, 1]
    serve["MONTH"] = serve.APPOINTMENT_DATE.dt.to_period("M").astype(str)
    mon = []
    for m, g in serve.groupby("MONTH"):
        mon.append({
            "month": m,
            "actual_rate": round(g.NO_SHOW.mean(), 3),
            "predicted_rate": round(g.V1.mean(), 3),
            "auc": round(roc_auc_score(g.NO_SHOW, g.V1), 3),
            "psi_lead_time": round(psi(train.LEAD_TIME_DAYS, g.LEAD_TIME_DAYS), 3),
            "psi_reminder": round(psi(train.REMINDER_SENT + np.random.default_rng(0).random(len(train)) * 0.01,
                                      g.REMINDER_SENT + np.random.default_rng(1).random(len(g)) * 0.01), 3),
            "psi_score": round(psi(v1.predict_proba(Xtr)[:, 1], g.V1), 3),
            "capacity_precision": capture_at_capacity(g, "V1")["precision"],
        })
    out["monitoring"] = mon

    # --- 4. retrain v2 and champion/challenger ------------------------------
    tr2 = df[d < "2026-09-01"]
    v2 = XGBClassifier(**params).fit(features(tr2, cols), tr2.NO_SHOW)
    cmp_ = df[d >= "2026-09-01"].copy()
    cmp_["V1"] = v1.predict_proba(features(cmp_, cols))[:, 1]
    cmp_["V2"] = v2.predict_proba(features(cmp_, cols))[:, 1]
    out["champion_challenger"] = {
        "rows": len(cmp_),
        "actual_rate": round(cmp_.NO_SHOW.mean(), 3),
        "v1": {"predicted_rate": round(cmp_.V1.mean(), 3), "auc": round(roc_auc_score(cmp_.NO_SHOW, cmp_.V1), 3),
               "brier": round(brier_score_loss(cmp_.NO_SHOW, cmp_.V1), 4), **capture_at_capacity(cmp_, "V1")},
        "v2": {"predicted_rate": round(cmp_.V2.mean(), 3), "auc": round(roc_auc_score(cmp_.NO_SHOW, cmp_.V2), 3),
               "brier": round(brier_score_loss(cmp_.NO_SHOW, cmp_.V2), 4), **capture_at_capacity(cmp_, "V2")},
    }
    imp = pd.Series(v1.feature_importances_, index=cols).sort_values(ascending=False).head(8).round(3)
    out["top_features_v1"] = imp.to_dict()
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
