# Clinic No-Show Predictor: training, registry, scoring, retraining
#
# Run as a Snowflake Notebook (Snowsight > Projects > Notebooks > + Notebook):
#   database CLINIC_ML, schema ML, warehouse ML_WH.
#   Packages (Packages menu): snowflake-ml-python, xgboost, scikit-learn, pandas
# Each "# %%" block below is one notebook cell. Run them in order.
# Requires 01_setup_and_load.sql and 02_features.sql to have run first.

# %% 1. Setup -----------------------------------------------------------------
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss
from snowflake.ml.registry import Registry
from snowflake.snowpark.context import get_active_session
from xgboost import XGBClassifier

session = get_active_session()
session.use_warehouse("ML_WH")
session.use_database("CLINIC_ML")   # Workspace notebooks start with no current database
session.use_schema("ML")
reg = Registry(session=session, database_name="CLINIC_ML", schema_name="ML")

NUMERIC = ["LEAD_TIME_DAYS", "APPT_HOUR", "DAY_OF_WEEK", "PRIOR_APPOINTMENTS", "PRIOR_NO_SHOWS",
           "PRIOR_NO_SHOW_RATE", "DISTANCE_MILES", "REMINDER_SENT", "NEW_PATIENT"]
CATEGORICAL = ["SPECIALTY", "VISIT_TYPE", "AGE_BAND"]   # PAYER is deliberately NOT a feature
CALLS_PER_CLINIC_DAY = 6                                # front-desk call capacity
PARAMS = dict(n_estimators=300, max_depth=4, learning_rate=0.08, subsample=0.9,
              colsample_bytree=0.9, eval_metric="logloss", random_state=7)


def load(where):
    df = session.sql(f"SELECT * FROM CLINIC_ML.FEATURES.APPOINTMENT_FEATURES WHERE {where}").to_pandas()
    # Snowpark returns small NUMBER columns as int8/int16; widen them so arithmetic can't overflow.
    for c in NUMERIC + ["NO_SHOW"]:
        df[c] = pd.to_numeric(df[c]).astype("float64")
    return df


def features(df, cols=None):
    X = pd.get_dummies(df[NUMERIC + CATEGORICAL], columns=CATEGORICAL, dtype=float)
    X.columns = [re.sub(r"[^A-Za-z0-9_]", "_", c).upper() for c in X.columns]   # Snowflake-safe names
    X = X.astype(float)
    return X if cols is None else X.reindex(columns=cols, fill_value=0.0)


def capacity(df, score):
    """Precision/recall if each clinic calls its top-N riskiest appointments each day."""
    top = df.sort_values(score, ascending=False).groupby(["APPOINTMENT_DATE", "CLINIC_ID"]).head(CALLS_PER_CLINIC_DAY)
    return float(round(top.NO_SHOW.mean(), 3)), float(round(top.NO_SHOW.sum() / df.NO_SHOW.sum(), 3))


# %% 2. Train v1 and beat a simple baseline -----------------------------------
train = load("SPLIT = 'TRAIN_V1'")
holdout = load("SPLIT = 'HOLDOUT'")
Xtr = features(train)
COLS = list(Xtr.columns)
v1 = XGBClassifier(**PARAMS).fit(Xtr, train.NO_SHOW)

holdout["RULE"] = holdout.PRIOR_NO_SHOWS * 1000 + holdout.LEAD_TIME_DAYS     # baseline: past no-shows first
holdout["V1"] = v1.predict_proba(features(holdout, COLS))[:, 1]
rule_p, rule_r = capacity(holdout, "RULE")
v1_p, v1_r = capacity(holdout, "V1")
metrics_v1 = {
    "train_window": "2025-01..2025-12",
    "holdout_window": "2026-01..2026-03",
    "holdout_auc": float(round(roc_auc_score(holdout.NO_SHOW, holdout.V1), 3)),
    "holdout_auc_baseline_rule": float(round(roc_auc_score(holdout.NO_SHOW, holdout.RULE), 3)),
    "holdout_brier": float(round(brier_score_loss(holdout.NO_SHOW, holdout.V1), 4)),
    "calls_precision": v1_p, "calls_recall": v1_r,
    "calls_precision_baseline_rule": rule_p, "calls_recall_baseline_rule": rule_r,
}
metrics_v1

# %% 3. Fairness check by payer (payer is not a model input) -------------------
fair = (holdout.groupby("PAYER")
        .apply(lambda g: pd.Series({"n": len(g), "actual_rate": g.NO_SHOW.mean(), "mean_score": g.V1.mean(),
                                    "auc": roc_auc_score(g.NO_SHOW, g.V1)}))
        .round(3)
        .reset_index())
fair

# %% 4. Register v1 ------------------------------------------------------------
mv1 = reg.log_model(
    v1, model_name="NO_SHOW_MODEL", version_name="V1",
    sample_input_data=Xtr.head(200),
    metrics=metrics_v1,
    comment="XGBoost no-show risk. Features exclude payer. Trained 2025-01..2025-12.",
)
m = reg.get_model("NO_SHOW_MODEL")
m.default = "V1"
reg.show_models()

# %% 5. Daily batch scoring with the registered model -> ML.SCORES ------------
def score(df, mv, version):
    preds = mv.run(features(df, COLS), function_name="predict_proba")
    out = df[["APPOINTMENT_ID", "APPOINTMENT_DATE", "MONTH", "CLINIC_ID", "VISIT_TYPE", "PAYER",
              "LEAD_TIME_DAYS", "REMINDER_SENT", "NO_SHOW"]].copy()
    out["MODEL_VERSION"] = version
    out["SCORE"] = preds.iloc[:, -1].astype(float).values        # probability of class 1 (no-show)
    return out

serve = load("SPLIT = 'SERVE'")
scores_v1 = score(serve, mv1, "V1")
session.write_pandas(scores_v1, "SCORES", database="CLINIC_ML", schema="ML",
                     auto_create_table=True, overwrite=True)
scores_v1.groupby("MONTH")[["NO_SHOW", "SCORE"]].mean().round(3).reset_index()

# %% 6. Monthly performance (AUC needs Python) -> MONITOR.MONTHLY_PERFORMANCE --
perf = (scores_v1.groupby("MONTH")
        .apply(lambda g: pd.Series({"MODEL_VERSION": "V1", "N": len(g),
                                    "ACTUAL_RATE": g.NO_SHOW.mean(), "PREDICTED_RATE": g.SCORE.mean(),
                                    "AUC": roc_auc_score(g.NO_SHOW, g.SCORE),
                                    "CALLS_PRECISION": capacity(g.assign(APPOINTMENT_DATE=g.APPOINTMENT_DATE), "SCORE")[0]}))
        .reset_index())
session.write_pandas(perf, "MONTHLY_PERFORMANCE", database="CLINIC_ML", schema="MONITOR",
                     auto_create_table=True, overwrite=True)
perf.round(3)
# Now run 04_monitoring.sql to see drift and the segment calibration alert.

# %% 7. Retrain v2 after the drift alert, then champion vs challenger ----------
train2 = load("APPOINTMENT_DATE < '2026-09-01'")
v2 = XGBClassifier(**PARAMS).fit(features(train2, COLS), train2.NO_SHOW)

cmp_ = load("APPOINTMENT_DATE >= '2026-09-01'")
cmp_["V1"] = v1.predict_proba(features(cmp_, COLS))[:, 1]
cmp_["V2"] = v2.predict_proba(features(cmp_, COLS))[:, 1]

def summarize(col):
    p, r = capacity(cmp_, col)
    tele = cmp_[cmp_.VISIT_TYPE == "telehealth"]
    return {"auc": float(round(roc_auc_score(cmp_.NO_SHOW, cmp_[col]), 3)),
            "brier": float(round(brier_score_loss(cmp_.NO_SHOW, cmp_[col]), 4)),
            "calls_precision": p, "calls_recall": r,
            "telehealth_gap": float(round(tele[col].mean() - tele.NO_SHOW.mean(), 3))}

champion, challenger = summarize("V1"), summarize("V2")
pd.DataFrame({"V1 (champion)": champion, "V2 (challenger)": challenger}).rename_axis("METRIC").reset_index()

# %% 8. Promote only if the challenger wins on the agreed rule ----------------
# Rule (decided before looking at results): higher AUC AND a smaller telehealth
# calibration gap. Otherwise keep V1 and investigate.
mv2 = reg.log_model(
    v2, model_name="NO_SHOW_MODEL", version_name="V2",
    sample_input_data=features(train2, COLS).head(200),
    metrics={"train_window": "2025-01..2026-08", "compare_window": "2026-09..2026-10",
             **{f"compare_{k}": v for k, v in challenger.items()},
             **{f"champion_{k}": v for k, v in champion.items()}},
    comment="Retrained after the Jul 2026 scheduling change; includes 2 drifted months.",
)
promote = challenger["auc"] > champion["auc"] and abs(challenger["telehealth_gap"]) < abs(champion["telehealth_gap"])
if promote:
    m.default = "V2"
print("Promoted V2" if promote else "Kept V1", "| default version:", m.default.version_name)
