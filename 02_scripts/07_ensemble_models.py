from pathlib import Path
import json
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, accuracy_score, precision_recall_curve
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "01_data"
RESULTS = ROOT / "04_results"
RESULTS.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA / "final_train.csv"
TEST_PATH = DATA / "final_test.csv"
SEL_PATH = RESULTS / "selected_features.json"
METRICS_OUT = RESULTS / "ensemble_metrics.csv"
PREDS_OUT = RESULTS / "ensemble_test_predictions.csv"

Y_TARGETS = ["y_all", "y_food", "y_services", "y_goods"]
CAT_COLS = [
    "Sector", "State", "District", "NCO_2015_Code", "NIC_2008_Code",
    "Max_Income_Activity", "Household_Type", "Religion_of_HH_Head",
    "Social_Group_of_HH_Head", "Type_of_Land_Owned", "Type_of_Dwelling_Unit",
    "Energy_Source_Cooking", "Energy_Source_Lighting", "Ration_Card_Type",
    "TV_Facility_Type",
]


def prep_data(train_df, test_df, feature_cols):
    X_tr_cat = train_df[feature_cols].copy()
    X_te_cat = test_df[feature_cols].copy()
    X_tr_cb = train_df[feature_cols].copy()
    X_te_cb = test_df[feature_cols].copy()

    for col in CAT_COLS:
        if col in feature_cols:
            tr_int = X_tr_cat[col].fillna(-999).astype(int)
            te_int = X_te_cat[col].fillna(-999).astype(int)
            tr_cat = tr_int.astype("category")
            te_cat = pd.Categorical(te_int, categories=tr_cat.cat.categories)
            X_tr_cat[col] = tr_cat
            X_te_cat[col] = te_cat
            X_tr_cb[col] = tr_int
            X_te_cb[col] = te_int

    return X_tr_cat, X_te_cat, X_tr_cb, X_te_cb


def best_f1_thresh(y_true, y_prob):
    p, r, t = precision_recall_curve(y_true, y_prob)
    f1s = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    idx = int(np.argmax(f1s))
    return float(t[idx]), float(f1s[idx])


def eval_metrics(y_true, y_prob, thresh, sample_weight=None):
    y_pred = (y_prob >= thresh).astype(int)
    return {
        "Threshold": round(thresh, 4),
        "ROC_AUC": roc_auc_score(y_true, y_prob, sample_weight=sample_weight),
        "PR_AUC": average_precision_score(y_true, y_prob, sample_weight=sample_weight),
        "F1": f1_score(y_true, y_pred, sample_weight=sample_weight),
        "Precision": precision_score(y_true, y_pred, sample_weight=sample_weight, zero_division=0),
        "Recall": recall_score(y_true, y_pred, sample_weight=sample_weight, zero_division=0),
        "Accuracy": accuracy_score(y_true, y_pred, sample_weight=sample_weight),
    }


def main():
    train_df = pd.read_csv(TRAIN_PATH, low_memory=False)
    test_df = pd.read_csv(TEST_PATH, low_memory=False)
    with open(SEL_PATH) as f:
        feature_cols = json.load(f)["features"]

    best_params_path = RESULTS / "optuna_best_params.json"
    xgb_params_map = json.loads(best_params_path.read_text()) if best_params_path.exists() else {}

    groups = train_df["FSU_Serial_No"].values
    w_test = test_df["Multiplier"].values
    X_tr_cat, X_te_cat, X_tr_cb, X_te_cb = prep_data(train_df, test_df, feature_cols)
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)

    results = []
    preds_df = test_df[["FSU_Serial_No", "Sector", "State", "Sample_Household_No", "Multiplier"] + Y_TARGETS].copy()

    for y_col in Y_TARGETS:
        t0 = time.time()
        y_tr = train_df[y_col].values
        y_te = test_df[y_col].values

        oof_xgb = np.zeros(len(y_tr))
        oof_lgb = np.zeros(len(y_tr))
        oof_cb = np.zeros(len(y_tr))
        te_xgb = np.zeros(len(y_te))
        te_lgb = np.zeros(len(y_te))
        te_cb = np.zeros(len(y_te))

        xp = xgb_params_map.get(y_col, {
            "n_estimators": 450, "learning_rate": 0.04, "max_depth": 8,
            "min_child_weight": 50, "subsample": 0.9, "colsample_bytree": 0.7,
            "reg_alpha": 3.0, "reg_lambda": 5.0
        })

        for fold, (tr_i, val_i) in enumerate(cv.split(X_tr_cat, y_tr, groups=groups), 1):
            m_xgb = XGBClassifier(
                **xp, tree_method="hist", enable_categorical=True, max_cat_to_onehot=10,
                eval_metric="logloss", n_jobs=-1, random_state=42 + fold,
            )
            m_xgb.fit(X_tr_cat.iloc[tr_i], y_tr[tr_i])
            oof_xgb[val_i] = m_xgb.predict_proba(X_tr_cat.iloc[val_i])[:, 1]
            te_xgb += m_xgb.predict_proba(X_te_cat)[:, 1] / 3.0

            m_lgb = LGBMClassifier(
                n_estimators=500, learning_rate=0.04, num_leaves=63,
                min_child_samples=60, subsample=0.85, subsample_freq=1,
                colsample_bytree=0.7, reg_alpha=2.0, reg_lambda=5.0,
                n_jobs=-1, random_state=42 + fold, verbose=-1,
            )
            m_lgb.fit(X_tr_cat.iloc[tr_i], y_tr[tr_i])
            oof_lgb[val_i] = m_lgb.predict_proba(X_tr_cat.iloc[val_i])[:, 1]
            te_lgb += m_lgb.predict_proba(X_te_cat)[:, 1] / 3.0

            m_cb = CatBoostClassifier(
                iterations=500, learning_rate=0.06, depth=6,
                l2_leaf_reg=5.0, thread_count=-1, random_seed=42 + fold, verbose=0,
            )
            m_cb.fit(X_tr_cb.iloc[tr_i], y_tr[tr_i])
            oof_cb[val_i] = m_cb.predict_proba(X_tr_cb.iloc[val_i])[:, 1]
            te_cb += m_cb.predict_proba(X_te_cb)[:, 1] / 3.0

        oof_ens = (oof_xgb + oof_lgb + oof_cb) / 3.0
        te_ens = (te_xgb + te_lgb + te_cb) / 3.0

        for name, oof_p, te_p in [
            ("XGBoost_3F", oof_xgb, te_xgb),
            ("LightGBM_3F", oof_lgb, te_lgb),
            ("CatBoost_3F", oof_cb, te_cb),
            ("Ensemble_XGB_LGB_CB", oof_ens, te_ens),
        ]:
            th, oof_f1 = best_f1_thresh(y_tr, oof_p)
            for w_label, w_arr in [("unweighted", None), ("weighted", w_test)]:
                m = eval_metrics(y_te, te_p, th, sample_weight=w_arr)
                m.update({"Target": y_col, "Model": name, "Weighting": w_label, "OOF_F1": round(oof_f1, 4), "Sec": round(time.time() - t0, 1)})
                results.append(m)

        th_ens, _ = best_f1_thresh(y_tr, oof_ens)
        preds_df[f"{y_col}_ens_prob"] = np.round(te_ens, 4)
        preds_df[f"{y_col}_ens_pred"] = (te_ens >= th_ens).astype(int)

    res_df = pd.DataFrame(results)[
        ["Target", "Model", "Weighting", "Threshold", "OOF_F1", "ROC_AUC", "PR_AUC", "F1", "Precision", "Recall", "Accuracy", "Sec"]
    ]
    res_df.to_csv(METRICS_OUT, index=False)
    preds_df.to_csv(PREDS_OUT, index=False)
    print(f"Saved {METRICS_OUT} and {PREDS_OUT}")


if __name__ == "__main__":
    main()
