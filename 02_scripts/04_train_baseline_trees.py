from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, accuracy_score
)
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "01_data"
RESULTS = ROOT / "04_results"
RESULTS.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA / "final_train.csv"
TEST_PATH = DATA / "final_test.csv"
METRICS_OUT = RESULTS / "model_comparison_metrics.csv"
PREDS_OUT = RESULTS / "baseline_test_predictions.csv"

Y_TARGETS = ["y_all", "y_food", "y_services", "y_goods"]
DROP_COLS = [
    "FSU_Serial_No", "Sample_SU_No", "Sample_Sub_Division_No",
    "Second_Stage_Stratum_No", "Sample_Household_No", "Multiplier",
    "person_count", "hh_size_l15",
    "y_all", "y_food", "y_services", "y_goods",
]


def evaluate(y_true, y_prob, sample_weight=None, thresh=0.5):
    y_pred = (y_prob >= thresh).astype(int)
    return {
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
    feature_cols = [c for c in train_df.columns if c not in DROP_COLS]
    w_test = test_df["Multiplier"].values

    X_train_raw = train_df[feature_cols]
    X_test_raw = test_df[feature_cols]

    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train_raw)
    X_test_imp = imputer.transform(X_test_raw)

    results = []
    preds_df = test_df[["FSU_Serial_No", "Sector", "State", "Sample_Household_No", "Multiplier"] + Y_TARGETS].copy()

    for y_col in Y_TARGETS:
        y_train = train_df[y_col].values
        y_test = test_df[y_col].values
        pos_rate = y_train.mean()
        spw = (1 - pos_rate) / pos_rate if pos_rate < 0.35 else 1.0

        models = [
            ("RandomForest", RandomForestClassifier(
                n_estimators=100, max_depth=16, min_samples_leaf=20,
                class_weight="balanced_subsample" if pos_rate < 0.35 else None,
                n_jobs=-1, random_state=42), X_train_imp, X_test_imp),
            ("AdaBoost", AdaBoostClassifier(
                n_estimators=100, learning_rate=0.5, random_state=42), X_train_imp, X_test_imp),
            ("XGBoost", XGBClassifier(
                n_estimators=300, max_depth=6, learning_rate=0.08,
                subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
                tree_method="hist", eval_metric="logloss", n_jobs=-1, random_state=42), X_train_raw, X_test_raw),
        ]

        for name, model, X_tr, X_te in models:
            t0 = time.time()
            model.fit(X_tr, y_train)
            prob = model.predict_proba(X_te)[:, 1]
            sec = round(time.time() - t0, 1)
            for w_label, w_arr in [("unweighted", None), ("weighted", w_test)]:
                m = evaluate(y_test, prob, sample_weight=w_arr)
                m.update({"Target": y_col, "Model": name, "Weighting": w_label, "Train_Sec": sec})
                results.append(m)
            if name == "XGBoost":
                preds_df[f"{y_col}_xgb_prob"] = np.round(prob, 4)

    res_df = pd.DataFrame(results)[
        ["Target", "Model", "Weighting", "ROC_AUC", "PR_AUC", "F1", "Precision", "Recall", "Accuracy", "Train_Sec"]
    ]
    res_df.to_csv(METRICS_OUT, index=False)
    preds_df.to_csv(PREDS_OUT, index=False)
    print(f"Saved {METRICS_OUT} and {PREDS_OUT}")


if __name__ == "__main__":
    main()
