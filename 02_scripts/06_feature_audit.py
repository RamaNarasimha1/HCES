import json
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, average_precision_score, roc_auc_score, precision_recall_curve
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "01_data"
RESULTS = ROOT / "04_results"
RESULTS.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA / "final_train.csv"
TEST_PATH = DATA / "final_test.csv"

Y_TARGETS = ["y_all", "y_food", "y_services", "y_goods"]
DROP_COLS = [
    "FSU_Serial_No", "Sample_SU_No", "Sample_Sub_Division_No",
    "Second_Stage_Stratum_No", "Sample_Household_No", "Multiplier",
    "person_count", "hh_size_l15",
    "y_all", "y_food", "y_services", "y_goods",
]
CAT_COLS = [
    "Sector", "State", "District", "NCO_2015_Code", "NIC_2008_Code",
    "Max_Income_Activity", "Household_Type", "Religion_of_HH_Head",
    "Social_Group_of_HH_Head", "Type_of_Land_Owned", "Type_of_Dwelling_Unit",
    "Energy_Source_Cooking", "Energy_Source_Lighting", "Ration_Card_Type",
    "TV_Facility_Type",
]

BASE_PARAMS = {
    "n_estimators": 250,
    "learning_rate": 0.05,
    "max_depth": 7,
    "min_child_weight": 40,
    "subsample": 0.85,
    "colsample_bytree": 0.75,
    "tree_method": "hist",
    "enable_categorical": True,
    "max_cat_to_onehot": 10,
    "eval_metric": "logloss",
    "n_jobs": -1,
    "random_state": 42,
}


def prep_cats(df: pd.DataFrame, cols):
    X = df[cols].copy()
    for col in CAT_COLS:
        if col in X.columns:
            X[col] = X[col].fillna(-999).astype(int).astype("category")
    return X


def best_f1_on_oof(y_true, y_prob):
    p, r, t = precision_recall_curve(y_true, y_prob)
    f1s = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    idx = int(np.argmax(f1s))
    return float(t[idx]), float(f1s[idx])


def cv_eval(X: pd.DataFrame, train_df: pd.DataFrame, groups: np.ndarray):
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    rows = []
    for y_col in Y_TARGETS:
        y = train_df[y_col].values
        f1_folds, pr_folds, roc_folds = [], [], []
        for tr_i, val_i in cv.split(X, y, groups=groups):
            m = XGBClassifier(**BASE_PARAMS)
            m.fit(X.iloc[tr_i], y[tr_i])
            prob = m.predict_proba(X.iloc[val_i])[:, 1]
            _, best_f1 = best_f1_on_oof(y[val_i], prob)
            f1_folds.append(best_f1)
            pr_folds.append(average_precision_score(y[val_i], prob))
            roc_folds.append(roc_auc_score(y[val_i], prob))
        rows.append({
            "Target": y_col,
            "CV_F1_mean": float(np.mean(f1_folds)),
            "CV_F1_std": float(np.std(f1_folds)),
            "CV_PR_AUC_mean": float(np.mean(pr_folds)),
            "CV_PR_AUC_std": float(np.std(pr_folds)),
            "CV_ROC_AUC_mean": float(np.mean(roc_folds)),
            "CV_ROC_AUC_std": float(np.std(roc_folds)),
        })
    return pd.DataFrame(rows)


def main():
    print("Loading final_train.csv (train-only feature selection)...")
    train_df = pd.read_csv(TRAIN_PATH, low_memory=False)
    feature_cols = [c for c in train_df.columns if c not in DROP_COLS]
    groups = train_df["FSU_Serial_No"].values
    X_all = prep_cats(train_df, feature_cols)

    # 1. Rank all 60 features by mean |SHAP| on a random 15k train validation sample
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    tr_i, val_i = next(cv.split(X_all, train_df["y_all"].values, groups=groups))
    rng = np.random.RandomState(42)
    val_sub = rng.choice(val_i, size=min(15000, len(val_i)), replace=False)

    shap_scores = pd.DataFrame({"feature": feature_cols})
    dval_sub = xgb.DMatrix(X_all.iloc[val_sub], enable_categorical=True)
    for y_col in Y_TARGETS:
        m = XGBClassifier(**BASE_PARAMS)
        m.fit(X_all.iloc[tr_i], train_df[y_col].values[tr_i])
        contribs = m.get_booster().predict(dval_sub, pred_contribs=True)
        sv = contribs[:, :-1]
        shap_scores[f"shap_{y_col}"] = np.abs(sv).mean(axis=0)

    shap_scores["mean_abs_shap"] = shap_scores[[f"shap_{y}" for y in Y_TARGETS]].mean(axis=1)
    shap_scores = shap_scores.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_scores.to_csv(RESULTS / "shap_feature_ranking_train.csv", index=False)

    # 2. Remove lower-ranked member of redundant pairs before subset selection
    score_map = dict(zip(shap_scores["feature"], shap_scores["mean_abs_shap"]))
    redundant_pairs = [
        ("max_years_edu", "mean_years_edu"),
        ("mean_monthly_exp", "per_capita_exp"),
        ("any_internet_user", "pct_internet_users"),
    ]
    dropped_redundant = []
    for a, b in redundant_pairs:
        loser = b if score_map.get(a, 0) >= score_map.get(b, 0) else a
        dropped_redundant.append(loser)
        print(f"Redundant pair ({a} vs {b}) -> keeping {a if loser == b else b}, dropping {loser}")

    # Check total_assets_count vs individual Possess_* columns
    possess_cols = [c for c in feature_cols if c.startswith("Possess_")]
    top_possess = max(score_map[c] for c in possess_cols)
    if top_possess >= score_map.get("total_assets_count", 0):
        dropped_redundant.append("total_assets_count")
        print(f"Redundant (total_assets_count={score_map['total_assets_count']:.4f} < top Possess_*={top_possess:.4f}) -> dropping total_assets_count")

    non_redundant_ranked = [f for f in shap_scores["feature"] if f not in dropped_redundant]

    # 3. Compare 60 vs 40 vs 30 vs 20 features via 3-fold StratifiedGroupKFold on train
    subsets = {
        60: feature_cols,
        40: non_redundant_ranked[:40],
        30: non_redundant_ranked[:30],
        20: non_redundant_ranked[:20],
    }
    cv_results = []
    for k, cols in subsets.items():
        print(f"\nEvaluating {len(cols)}-feature subset on 3-fold train CV...")
        df_k = cv_eval(prep_cats(train_df, cols), train_df, groups)
        df_k["n_features"] = len(cols)
        cv_results.append(df_k)
        print(df_k.round(4).to_string(index=False))

    cv_all = pd.concat(cv_results, ignore_index=True)
    cv_all.to_csv(RESULTS / "feature_selection_cv.csv", index=False)

    # Choose smallest set whose y_food CV F1 is within 0.005 of the best y_food CV F1
    best_food_f1 = cv_all[cv_all["Target"] == "y_food"]["CV_F1_mean"].max()
    eligible = cv_all[(cv_all["Target"] == "y_food") & (cv_all["CV_F1_mean"] >= best_food_f1 - 0.005)]
    chosen_k = int(eligible["n_features"].min())
    chosen_features = subsets[chosen_k]
    print(f"\nSelected smallest feature set within 0.005 of best y_food CV F1 ({best_food_f1:.4f}): {chosen_k} features")

    with open(RESULTS / "selected_features.json", "w") as f:
        json.dump({"chosen_k": chosen_k, "dropped_redundant": dropped_redundant, "features": chosen_features}, f, indent=2)

    # Save pruned train and test datasets using chosen features
    test_df = pd.read_csv(TEST_PATH, low_memory=False)
    keep_cols = ["FSU_Serial_No", "Multiplier"] + chosen_features + Y_TARGETS
    train_df[keep_cols].to_csv(DATA / f"final_train_pruned_{chosen_k}.csv", index=False)
    test_df[keep_cols].to_csv(DATA / f"final_test_pruned_{chosen_k}.csv", index=False)
    print(f"Saved final_train_pruned_{chosen_k}.csv and final_test_pruned_{chosen_k}.csv ({len(chosen_features)} features)")

    # 4. Step 3: Expenditure Leakage Check (with vs without mean_monthly_exp / per_capita_exp)
    no_exp_features = [c for c in chosen_features if c not in ("mean_monthly_exp", "per_capita_exp")]
    print(f"\nRunning Expenditure Leakage Check ({len(chosen_features)} feats vs {len(no_exp_features)} feats without exp)...")
    df_with_exp = cv_eval(prep_cats(train_df, chosen_features), train_df, groups)
    df_no_exp = cv_eval(prep_cats(train_df, no_exp_features), train_df, groups)

    leak_df = df_with_exp[["Target", "CV_ROC_AUC_mean", "CV_PR_AUC_mean", "CV_F1_mean"]].merge(
        df_no_exp[["Target", "CV_ROC_AUC_mean", "CV_PR_AUC_mean", "CV_F1_mean"]],
        on="Target", suffixes=("_with_exp", "_no_exp")
    )
    leak_df["ROC_AUC_drop"] = leak_df["CV_ROC_AUC_mean_with_exp"] - leak_df["CV_ROC_AUC_mean_no_exp"]
    leak_df["PR_AUC_drop"] = leak_df["CV_PR_AUC_mean_with_exp"] - leak_df["CV_PR_AUC_mean_no_exp"]
    leak_df.to_csv(RESULTS / "expenditure_leakage_check.csv", index=False)
    print("\n=== EXPENDITURE LEAKAGE CHECK ===")
    print(leak_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
