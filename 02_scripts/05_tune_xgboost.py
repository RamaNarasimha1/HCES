import json
from pathlib import Path
import time
import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, accuracy_score, precision_recall_curve
)
from xgboost import XGBClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "01_data"
RESULTS = ROOT / "04_results"
RESULTS.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA / "final_train.csv"
TEST_PATH = DATA / "final_test.csv"
SEL_PATH = RESULTS / "selected_features.json"
METRICS_OUT = RESULTS / "tuned_model_metrics.csv"
PREDS_OUT = RESULTS / "tuned_test_predictions.csv"
BEST_PARAMS_OUT = RESULTS / "optuna_best_params.json"

Y_TARGETS = ["y_all", "y_food", "y_services", "y_goods"]
CAT_COLS = [
    "Sector", "State", "District", "NCO_2015_Code", "NIC_2008_Code",
    "Max_Income_Activity", "Household_Type", "Religion_of_HH_Head",
    "Social_Group_of_HH_Head", "Type_of_Land_Owned", "Type_of_Dwelling_Unit",
    "Energy_Source_Cooking", "Energy_Source_Lighting", "Ration_Card_Type",
    "TV_Facility_Type",
]


def prep_categoricals(train_df: pd.DataFrame, test_df: pd.DataFrame, feature_cols):
    X_tr = train_df[feature_cols].copy()
    X_te = test_df[feature_cols].copy()
    for col in CAT_COLS:
        if col in X_tr.columns:
            tr_vals = X_tr[col].fillna(-999).astype(int).astype("category")
            te_vals = pd.Categorical(
                X_te[col].fillna(-999).astype(int),
                categories=tr_vals.cat.categories,
            )
            X_tr[col] = tr_vals
            X_te[col] = te_vals
    return X_tr, X_te


def find_best_f1_threshold(y_true, y_prob):
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1s = 2 * precisions[:-1] * recalls[:-1] / np.maximum(precisions[:-1] + recalls[:-1], 1e-12)
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx]), float(f1s[best_idx])


def compute_metrics(y_true, y_prob, thresh, sample_weight=None):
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
    with open(SEL_PATH) as f:
        feature_cols = json.load(f)["features"]

    print(f"Tuning XGBoost with Optuna (25 trials/target) on {len(feature_cols)} selected features...")
    groups = train_df["FSU_Serial_No"].values
    w_test = test_df["Multiplier"].values
    X_train, X_test = prep_categoricals(train_df, test_df, feature_cols)
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)

    results = []
    best_params_all = {}
    preds_df = test_df[["FSU_Serial_No", "Sector", "State", "Sample_Household_No", "Multiplier"] + Y_TARGETS].copy()

    for y_col in Y_TARGETS:
        t0 = time.time()
        y_train = train_df[y_col].values
        y_test = test_df[y_col].values
        splits = list(cv.split(X_train, y_train, groups=groups))

        tr_0, val_0 = splits[0]

        def objective(trial):
            params = {
                "max_depth": trial.suggest_int("max_depth", 4, 10),
                "min_child_weight": trial.suggest_int("min_child_weight", 15, 100),
                "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.14, log=True),
                "subsample": trial.suggest_float("subsample", 0.65, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.95),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 20.0, log=True),
            }
            m = XGBClassifier(
                **params,
                n_estimators=1000,
                early_stopping_rounds=25,
                tree_method="hist",
                max_bin=128,
                enable_categorical=True,
                max_cat_to_onehot=10,
                eval_metric="aucpr",
                n_jobs=-1,
                random_state=42,
            )
            m.fit(
                X_train.iloc[tr_0], y_train[tr_0],
                eval_set=[(X_train.iloc[val_0], y_train[val_0])],
                verbose=False,
            )
            prob = m.predict_proba(X_train.iloc[val_0])[:, 1]
            score = float(average_precision_score(y_train[val_0], prob))
            trial.set_user_attr("mean_best_iter", int(m.best_iteration + 1))
            if (trial.number + 1) % 5 == 0:
                print(f"  [{y_col}] Trial {trial.number + 1}/25 | Val PR-AUC={score:.4f}")
            return score

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=25, show_progress_bar=False)

        best_params = study.best_params.copy()
        best_params["n_estimators"] = study.best_trial.user_attrs["mean_best_iter"]
        best_params_all[y_col] = best_params
        print(f"\n[{y_col}] Best CV PR-AUC={study.best_value:.4f} | n_estimators={best_params['n_estimators']} | {best_params}")

        # Out-of-fold probabilities on train for threshold selection (zero test leakage)
        oof_probs = np.zeros(len(y_train))
        for tr_i, val_i in splits:
            fm = XGBClassifier(
                **best_params,
                tree_method="hist",
                max_bin=128,
                enable_categorical=True,
                max_cat_to_onehot=10,
                eval_metric="logloss",
                n_jobs=-1,
                random_state=42,
            )
            fm.fit(X_train.iloc[tr_i], y_train[tr_i])
            oof_probs[val_i] = fm.predict_proba(X_train.iloc[val_i])[:, 1]

        best_thresh, oof_f1 = find_best_f1_threshold(y_train, oof_probs)
        print(f"[{y_col}] OOF Threshold={best_thresh:.4f} (OOF F1={oof_f1:.4f})")

        # Final model fit on full train, scored once on test
        final_model = XGBClassifier(
            **best_params,
            tree_method="hist",
            max_bin=128,
            enable_categorical=True,
            max_cat_to_onehot=10,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=42,
        )
        final_model.fit(X_train, y_train)
        test_prob = final_model.predict_proba(X_test)[:, 1]
        test_pred = (test_prob >= best_thresh).astype(int)

        sec = round(time.time() - t0, 1)
        for w_label, w_arr in [("unweighted", None), ("weighted", w_test)]:
            m = compute_metrics(y_test, test_prob, best_thresh, sample_weight=w_arr)
            m.update({
                "Target": y_col,
                "Weighting": w_label,
                "Best_Threshold": round(best_thresh, 4),
                "OOF_F1": round(oof_f1, 4),
                "Tune_Sec": sec,
            })
            results.append(m)
            print(
                f"  TEST ({w_label:10s}) -> F1={m['F1']:.4f} | ROC_AUC={m['ROC_AUC']:.4f} "
                f"| PR_AUC={m['PR_AUC']:.4f} | Acc={m['Accuracy']:.4f}"
            )

        preds_df[f"{y_col}_prob"] = np.round(test_prob, 4)
        preds_df[f"{y_col}_pred"] = test_pred
        preds_df[f"{y_col}_oof_prob"] = np.nan  # placeholder not needed; OOF saved separately if needed

    # Save OOF + Test predictions cleanly
    preds_df = preds_df[[c for c in preds_df.columns if not c.endswith("_oof_prob")]]
    res_df = pd.DataFrame(results)[
        ["Target", "Weighting", "Best_Threshold", "OOF_F1", "ROC_AUC", "PR_AUC", "F1", "Precision", "Recall", "Accuracy", "Tune_Sec"]
    ]
    res_df.to_csv(METRICS_OUT, index=False)
    preds_df.to_csv(PREDS_OUT, index=False)
    with open(BEST_PARAMS_OUT, "w") as f:
        json.dump(best_params_all, f, indent=2)
    print(f"\nSaved {METRICS_OUT}, {PREDS_OUT}, and {BEST_PARAMS_OUT}")


if __name__ == "__main__":
    main()
