import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import xgboost as xgb
from xgboost import XGBClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "01_data"
EDA_DIR = ROOT / "03_eda"
RESULTS = ROOT / "04_results"
EDA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA / "final_train.csv"
TEST_PATH = DATA / "final_test.csv"
SEL_PATH = RESULTS / "selected_features.json"
BEST_PARAMS_PATH = RESULTS / "optuna_best_params.json"
PREDS_PATH = RESULTS / "tuned_test_predictions.csv"

Y_TARGETS = ["y_all", "y_food", "y_services", "y_goods"]
STATE_NAMES = {
    1: "Jammu & Kashmir", 2: "Himachal Pradesh", 3: "Punjab", 4: "Chandigarh",
    5: "Uttarakhand", 6: "Haryana", 7: "Delhi", 8: "Rajasthan", 9: "Uttar Pradesh",
    10: "Bihar", 11: "Sikkim", 12: "Arunachal Pradesh", 13: "Nagaland", 14: "Manipur",
    15: "Mizoram", 16: "Tripura", 17: "Meghalaya", 18: "Assam", 19: "West Bengal",
    20: "Jharkhand", 21: "Odisha", 22: "Chhattisgarh", 23: "Madhya Pradesh", 24: "Gujarat",
    25: "DNH & DD", 27: "Maharashtra", 28: "Andhra Pradesh", 29: "Karnataka",
    30: "Goa", 31: "Lakshadweep", 32: "Kerala", 33: "Tamil Nadu", 34: "Puducherry",
    35: "Andaman & Nicobar", 36: "Telangana", 37: "Ladakh",
}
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


def main():
    train_df = pd.read_csv(TRAIN_PATH, low_memory=False)
    test_df = pd.read_csv(TEST_PATH, low_memory=False)
    preds_df = pd.read_csv(PREDS_PATH, low_memory=False)
    with open(SEL_PATH) as f:
        feature_cols = json.load(f)["features"]
    with open(BEST_PARAMS_PATH) as f:
        best_params_all = json.load(f)

    X_train, X_test = prep_categoricals(train_df, test_df, feature_cols)

    # Sample 4,000 test rows for crisp, fast SHAP plots
    rng = np.random.RandomState(42)
    sample_idx = rng.choice(len(X_test), size=min(4000, len(X_test)), replace=False)
    X_shap_cat = X_test.iloc[sample_idx]
    X_shap_num = test_df[feature_cols].iloc[sample_idx].copy()
    dtest_shap = xgb.DMatrix(X_shap_cat, enable_categorical=True)

    mean_shap_dict = {}
    sv_dict = {}

    print("1/3 Running SHAP analysis across all 4 targets...")
    for y_col in Y_TARGETS:
        bp = best_params_all[y_col]
        model = XGBClassifier(
            **bp, tree_method="hist", enable_categorical=True,
            max_cat_to_onehot=10, eval_metric="logloss", n_jobs=-1, random_state=42,
        )
        model.fit(X_train, train_df[y_col].values)
        contribs = model.get_booster().predict(dtest_shap, pred_contribs=True)
        sv = contribs[:, :-1]
        sv_dict[y_col] = sv
        mean_shap_dict[y_col] = pd.Series(np.abs(sv).mean(axis=0), index=feature_cols)

        plt.figure(figsize=(9, 6))
        shap.summary_plot(sv, X_shap_num, max_display=15, show=False)
        plt.title(f"SHAP Summary — {y_col}")
        plt.tight_layout()
        plt.savefig(EDA_DIR / f"shap_summary_{y_col}.png", dpi=150, bbox_inches="tight")
        plt.close()

    # Side-by-side comparison: y_food vs y_services
    comp = pd.DataFrame({
        "y_food": mean_shap_dict["y_food"],
        "y_services": mean_shap_dict["y_services"],
    })
    top_union = comp.max(axis=1).sort_values(ascending=False).head(12).index
    comp_top = comp.loc[top_union].iloc[::-1]
    ax = comp_top.plot(kind="barh", figsize=(9, 5.5), color=["#D97706", "#0D7377"])
    ax.set_title("Mean |SHAP| Comparison: y_food vs. y_services")
    ax.set_xlabel("Mean |SHAP value| (log-odds impact)")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "shap_food_vs_services.png", dpi=150)
    plt.close()

    # Dependence plot for max_years_edu on y_all (or mean_monthly_exp if max_years_edu wasn't selected)
    dep_feat = "max_years_edu" if "max_years_edu" in feature_cols else "mean_monthly_exp"
    plt.figure(figsize=(8, 5))
    shap.dependence_plot(dep_feat, sv_dict["y_all"], X_shap_num, show=False)
    plt.title(f"SHAP Dependence Plot — {dep_feat} (y_all)")
    plt.tight_layout()
    plt.savefig(EDA_DIR / f"shap_dependence_{dep_feat}.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Digitally Ready Non-Adopters (y_all_prob > 0.80 and actual y_all == 0)
    print("2/3 Extracting Digitally Ready Non-Adopters segment...")
    merged_test = test_df.copy()
    merged_test["y_all_prob"] = preds_df["y_all_prob"].values
    ready_non = merged_test[(merged_test["y_all_prob"] > 0.80) & (merged_test["y_all"] == 0)].copy()
    true_pos = merged_test[(merged_test["y_all_prob"] > 0.80) & (merged_test["y_all"] == 1)].copy()

    ready_non["pct_urban"] = (ready_non["Sector"] == 2).astype(int) * 100
    true_pos["pct_urban"] = (true_pos["Sector"] == 2).astype(int) * 100
    ready_non["State_Name"] = ready_non["State"].map(STATE_NAMES).fillna(ready_non["State"].astype(str))

    ready_non.to_csv(RESULTS / "ready_non_adopters.csv", index=False)
    print(f"  Digitally Ready Non-Adopters (prob > 0.80, actual=0): {len(ready_non):,} / {len(merged_test):,} ({len(ready_non)/len(merged_test)*100:.2f}%)")
    print(f"  True Positives (prob > 0.80, actual=1):               {len(true_pos):,}")
    sec_counts = ready_non["Sector"].value_counts().to_dict()
    print(f"  Sector split (Ready Non-Adopters): Urban={sec_counts.get(2, 0)}, Rural={sec_counts.get(1, 0)}")
    print("  Top 5 States (Ready Non-Adopters):", ready_non["State_Name"].value_counts().head(5).to_dict())

    compare_cols = [c for c in ["pct_urban", "mean_monthly_exp", "max_years_edu", "Possess_Laptop", "Possess_Refrigerator", "pct_internet_users"] if c in merged_test.columns]
    seg_summary = pd.DataFrame({
        "Ready_Non_Adopters_mean": ready_non[compare_cols].mean(),
        "True_Positives_mean": true_pos[compare_cols].mean(),
    }).round(3)
    seg_summary.to_csv(RESULTS / "ready_non_adopters_summary.csv")
    print("\nFeature comparison (Ready Non-Adopters vs True Positives):")
    print(seg_summary.to_string())

    # 3. Calibration: Reliability Curves + Brier Score (raw vs OOF Isotonic)
    print("\n3/3 Computing calibration curves and Brier scores...")
    groups = train_df["FSU_Serial_No"].values
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    cal_rows = []

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.ravel()

    for idx, y_col in enumerate(Y_TARGETS):
        y_tr = train_df[y_col].values
        y_te = test_df[y_col].values
        raw_prob = preds_df[f"{y_col}_prob"].values
        brier_raw = brier_score_loss(y_te, raw_prob)

        # Fit OOF isotonic calibrator on train
        bp = best_params_all[y_col]
        oof_p = np.zeros(len(y_tr))
        for tr_i, val_i in cv.split(X_train, y_tr, groups=groups):
            fm = XGBClassifier(
                **bp, tree_method="hist", enable_categorical=True,
                max_cat_to_onehot=10, eval_metric="logloss", n_jobs=-1, random_state=42,
            )
            fm.fit(X_train.iloc[tr_i], y_tr[tr_i])
            oof_p[val_i] = fm.predict_proba(X_train.iloc[val_i])[:, 1]

        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(oof_p, y_tr)
        cal_prob = iso.transform(raw_prob)
        brier_iso = brier_score_loss(y_te, cal_prob)

        cal_rows.append({
            "Target": y_col,
            "Brier_Raw": round(brier_raw, 5),
            "Brier_Isotonic": round(brier_iso, 5),
            "Delta": round(brier_iso - brier_raw, 5),
        })

        prob_true_raw, prob_pred_raw = calibration_curve(y_te, raw_prob, n_bins=10, strategy="uniform")
        prob_true_iso, prob_pred_iso = calibration_curve(y_te, cal_prob, n_bins=10, strategy="uniform")

        ax = axes[idx]
        ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
        ax.plot(prob_pred_raw, prob_true_raw, "s-", label=f"Raw XGB (Brier={brier_raw:.4f})")
        ax.plot(prob_pred_iso, prob_true_iso, "o-", label=f"Isotonic (Brier={brier_iso:.4f})")
        ax.set_title(f"Reliability Curve — {y_col}")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(EDA_DIR / "calibration_curves.png", dpi=150)
    plt.close()

    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(RESULTS / "calibration_metrics.csv", index=False)
    print("\n=== CALIBRATION METRICS (Brier Score) ===")
    print(cal_df.to_string(index=False))


if __name__ == "__main__":
    main()
