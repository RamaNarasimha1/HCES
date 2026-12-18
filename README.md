# HCES 2023–24: Household Online Adoption Classification Project

An end-to-end, **leakage-audited** Machine Learning project predicting **e-commerce and digital adoption** across **261,953 Indian households** from India's **Household Consumption Expenditure Survey (HCES 2023–24)** across four targets: `y_all`, `y_food`, `y_services`, and `y_goods`.

---

## 1. Project Folder Structure & Execution Order

Run the scripts in this order: **`01 → 02 → 03 → 06 (feature selection) → 05 (Optuna tuning) → 04 (baselines) → 07 (ensemble, optional) → 08 (SHAP, segmentation, calibration)`**.

```text
HCES_Online_Adoption_Project/
├── HCES_Data_Logic_Guide.pdf                  # Plain-English guide to the 15 raw HCES CSVs
├── README.md                                  # Complete documentation (this file)
├── requirements.txt                           # Exact pinned dependencies
├── 01_data/
│   ├── final_train.csv                        # 80% train split (209,520 rows x 72 cols)
│   ├── final_test.csv                         # 20% test split (52,433 rows x 72 cols)
│   ├── final_train_pruned_30.csv              # Final 30-feature train set (209,520 x 36 cols)
│   └── final_test_pruned_30.csv               # Final 30-feature test set (52,433 x 36 cols)
├── 02_scripts/
│   ├── 01_build_final_table.py                # Merges 5 kept HCES levels -> final_table.csv
│   ├── 02_split_train_test.py                 # StratifiedGroupKFold 80:20 split
│   ├── 03_run_eda.py                          # Train-only EDA charts
│   ├── 04_train_baseline_trees.py             # Baseline RF, AdaBoost, XGBoost (4 targets)
│   ├── 05_tune_xgboost.py                     # Optuna tuning + OOF F1 threshold + weighted eval
│   ├── 06_feature_audit.py                    # CV SHAP ranking, 60/40/30/20 ablation, exp leakage check
│   ├── 07_ensemble_models.py                  # Optional 3-fold XGBoost + LightGBM + CatBoost ensemble
│   └── 08_explain_segment_calibrate.py        # SHAP plots, Ready Non-Adopters, Calibration
├── 03_eda/
│   ├── eda_sector_education.png               # Adoption by Sector (Rural/Urban) & Education
│   ├── eda_expenditure_age.png                # Adoption by Expenditure Quartile & Mean Age
│   ├── shap_summary_y_all.png                 # SHAP summary for y_all
│   ├── shap_summary_y_food.png                # SHAP summary for y_food
│   ├── shap_summary_y_services.png            # SHAP summary for y_services
│   ├── shap_summary_y_goods.png               # SHAP summary for y_goods
│   ├── shap_food_vs_services.png              # Side-by-side SHAP: y_food vs y_services
│   ├── shap_dependence_max_years_edu.png      # SHAP dependence plot for max_years_edu
│   └── calibration_curves.png                 # Reliability curves & Brier scores (4 targets)
└── 04_results/
    ├── shap_feature_ranking_train.csv         # Mean |SHAP| ranking on random 15k train sample
    ├── feature_selection_cv.csv               # 3-fold CV comparison (60 vs 40 vs 30 vs 20)
    ├── selected_features.json                 # Final 30 selected features
    ├── expenditure_leakage_check.csv          # CV comparison with vs without expenditure
    ├── optuna_best_params.json                # Per-target Optuna hyperparameters
    ├── model_comparison_metrics.csv           # Baseline RF / AdaBoost / XGBoost (4 targets)
    ├── baseline_test_predictions.csv          # Baseline XGBoost predictions
    ├── tuned_model_metrics.csv                # Final Optuna-tuned unweighted & weighted metrics
    ├── tuned_test_predictions.csv             # Tuned XGBoost predictions (52,433 rows)
    ├── ensemble_metrics.csv                   # 3-model ensemble metrics (4 targets)
    ├── ensemble_test_predictions.csv          # Ensemble test predictions
    ├── ready_non_adopters.csv                 # Digitally Ready Non-Adopters (1,288 rows)
    ├── ready_non_adopters_summary.csv         # Feature comparison vs True Positives
    └── calibration_metrics.csv                # Raw vs Isotonic Brier scores
```

---

## 2. Source Data Logic & Train/Test Split

* **Kept (5 tables):** `LEVEL - 03` (HH profile), `LEVEL - 02` (person demographics aggregated to HH), `LEVEL - 07` (subsidies/school/health, `Online_purchase_*` dropped), `LEVEL - 11` (durable assets, `Online_*` dropped), and `LEVEL - 15` (total monthly spending + `ONLINE_EXPENDITURE > 0` targets across `A2`, `B2`, `C2`; `SECTION = '11'` filtered out).
* **Discarded (10 tables):** `LEVEL - 01` (survey admin), `LEVEL - 04` (redundant ration + leaking online food flags), and 8 itemized shopping receipt files (`LEVEL - 05, 06, 08, 09, 10, 12, 13, 14` — ~3.2 GB / 43M rows).
* **Split:** `StratifiedGroupKFold(n_splits=5)` grouped by `FSU_Serial_No` (0 neighborhood overlap) and stratified across all 4 `y` targets:
  * `final_train.csv`: **209,520 rows (79.98%)** | `final_test.csv`: **52,433 rows (20.02%)**
  * Targets: `y_all` (49.52% train / 49.96% test), `y_food` (9.25% / 9.83%), `y_services` (42.32% / 42.72%), `y_goods` (26.46% / 27.18%).

---

## 3. CV-Only Feature Selection (60 → 30) & Expenditure Leakage Check

Using 3-fold `StratifiedGroupKFold` strictly on `final_train.csv`, we ranked features by **mean |SHAP|** on a random 15,000-row validation sample, removed the lower-ranked member of redundant pairs (`max_years_edu` > `mean_years_edu`, `mean_monthly_exp` > `per_capita_exp`, `pct_internet_users` > `any_internet_user`), and compared `60` vs `40` vs `30` vs `20` features:

| Features | `y_all` F1 (CV) | `y_food` F1 (CV) | `y_food` PR-AUC (CV) | `y_services` F1 (CV) | `y_goods` F1 (CV) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **60** | 0.7993 ± 0.0013 | 0.5522 ± 0.0109 | 0.5809 ± 0.0121 | 0.7566 ± 0.0008 | 0.6654 ± 0.0064 |
| **40** | 0.7991 ± 0.0016 | 0.5519 ± 0.0129 | 0.5816 ± 0.0121 | 0.7570 ± 0.0012 | 0.6651 ± 0.0062 |
| **30 (Selected)** | **0.7989 ± 0.0010** | **0.5505 ± 0.0133** | **0.5785 ± 0.0135** | **0.7558 ± 0.0008** | **0.6646 ± 0.0061** |
| **20** | 0.7982 ± 0.0014 | 0.5454 ± 0.0120 | 0.5706 ± 0.0118 | 0.7536 ± 0.0013 | 0.6632 ± 0.0064 |

* **Selection rule:** Smallest `k` whose `y_food` CV F1 stays within `0.005` of the best (`0.5522`). At `20` features, `y_food` F1 drops `-0.0068` (`0.5454`), failing the cutoff, whereas **30 features** passes (`0.5505`, `-0.0017`).
* **Expenditure Leakage Check (`04_results/expenditure_leakage_check.csv`):** Retraining 30-feature CV without `mean_monthly_exp` reduced ROC-AUC by `0.0018` (`y_all`), `0.0032` (`y_food`), `0.0019` (`y_services`), and `0.0022` (`y_goods`). For **`y_food`**, **PR-AUC dropped `0.0099` and F1 dropped `0.0087`** (`0.5505` → `0.5418`)—showing that total spending helps the food model in a measurable way, though it does not drive the overall results.

---

## 4. The 30-Feature Dictionary (`final_train_pruned_30.csv`)

| Group | Features | What They Represent & Say |
| :--- | :--- | :--- |
| **Geography & Infrastructure (4)** | `State`, `District`, `Sector`, `Energy_Source_Cooking` | `Sector` (Rural=1, Urban=2) is the #1 gate for `y_food` (4.6× higher in urban areas). `State`/`District` capture regional delivery & digital ecosystems. |
| **Education & Digital Access (3)** | `max_years_edu`, `pct_internet_users`, `TV_Facility_Type` | `max_years_edu` (+0.427 corr) and `pct_internet_users` (+0.417 corr) are top drivers of `y_all` and `y_services`. |
| **Assets & Spending (8)** | `total_assets_count`, `mean_monthly_exp`, `Possess_Laptop`, `Possess_Refrigerator`, `Possess_WashingMachine`, `Possess_Scooter`, `Possess_Television`, `Possess_AirCooler` | Wealth & lifestyle proxies. `Possess_Laptop` (92.8% `y_all`), `Possess_Refrigerator`, and `Possess_WashingMachine` (strong for `y_food`) separate modern urban buyers. |
| **Demographics & Lifestyle (5)** | `min_age`, `mean_age`, `share_age_18_35`, `any_meals_on_payment`, `Social_Group_of_HH_Head` | `any_meals_on_payment` captures eating-out habits (top `y_food` driver); younger/working-age households adopt faster than `55+`. |
| **Work & Land (3)** | `NCO_2015_Code`, `NIC_2008_Code`, `Total_Area_Land_Owned_Acres` | Occupation/industry codes separate white-collar/service workers from agriculture/manual labor. |
| **Welfare, Schooling & Subsidies (7)** | `LPG_subsidy_received`, `LPG_subsidized_cylinders`, `Ration_Card_Type`, `Benefitted_From_PMGKY`, `Ayushman_beneficiary`, `Num_private_school_attended`, `Num_govt_school_attended` | Private schooling correlates with higher online goods adoption; subsidy/PMGKY indicators help stratify lower-income segments. |

---

## 5. Model Progression & Final Test Results

### A. Baseline-to-Tuned Progression (Unweighted `final_test.csv`, 52,433 Rows)
*(Note: For speed, Optuna evaluated each of the 25 trials per target on fold 0 of `StratifiedGroupKFold` with early stopping, then ran full 3-fold OOF on the winning parameters to select the F1 threshold. `max_depth=10` was the range cap for `y_all`, `y_services`, and `y_goods`; early stopping and `min_child_weight` limit overfitting.)*

| Target | Model | **ROC-AUC** | **PR-AUC** | **F1** | **Accuracy** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`y_all`** | Baseline RandomForest | 0.8484 | 0.8480 | 0.7650 | 76.24% |
| **`y_all`** | Baseline AdaBoost | 0.8302 | 0.8286 | 0.7485 | 74.74% |
| **`y_all`** | Baseline XGBoost | 0.8718 | 0.8732 | 0.7864 | 78.51% |
| **`y_all`** | **Optuna Tuned XGBoost** (`th=0.4014`) | **0.8821** | **0.8827** | **0.8028** | **78.88%** |
| **`y_food`** | Baseline RandomForest | 0.8758 | 0.5340 | 0.4737 | 84.50% |
| **`y_food`** | Baseline AdaBoost *(accuracy trap)* | 0.8358 | 0.4361 | **0.1942** | 90.94% |
| **`y_food`** | Baseline XGBoost | 0.8987 | 0.5981 | 0.4965 | 84.42% |
| **`y_food`** | **Optuna Tuned XGBoost** (`th=0.2675`) | **0.9105** | **0.6264** | **0.5904** | **91.44%** |
| **`y_services`** | Baseline RandomForest | 0.8345 | 0.7869 | 0.7050 | 75.39% |
| **`y_services`** | Baseline AdaBoost | 0.8031 | 0.7439 | 0.6756 | 72.59% |
| **`y_services`** | Baseline XGBoost | 0.8629 | 0.8250 | 0.7408 | **78.22%** |
| **`y_services`** | **Optuna Tuned XGBoost** (`th=0.3629`) | **0.8751** | **0.8384** | **0.7643** | 77.83% |
| **`y_goods`** | Baseline RandomForest | 0.8479 | 0.6843 | 0.6384 | 76.79% |
| **`y_goods`** | Baseline AdaBoost | 0.8281 | 0.6519 | 0.5471 | 79.45% |
| **`y_goods`** | Baseline XGBoost | 0.8718 | 0.7321 | 0.6640 | 78.18% |
| **`y_goods`** | **Optuna Tuned XGBoost** (`th=0.3311`) | **0.8764** | **0.7386** | **0.6742** | **80.72%** |

*(Baselines: 60 features; Optuna-tuned XGBoost: 30 features. The AdaBoost `y_food` result—90.94% Accuracy with only 0.1942 F1 and 11.10% Recall—illustrates why Accuracy is misleading on imbalanced targets.)*

### B. Unweighted vs. Population-Weighted Final Results (`tuned_model_metrics.csv`)
HCES uses a stratified sample design, so the `Multiplier`-weighted numbers estimate performance for India as a whole:

| Target | Weighting | Threshold | **ROC-AUC** | **PR-AUC** | **F1** | Precision | Recall | **Accuracy** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`y_all`** | Unweighted | 0.4014 | 0.8821 | **0.8827** | **0.8028** | 75.22% | 86.07% | 78.88% |
| **`y_all`** | Weighted (`Multiplier`) | 0.4014 | **0.8844** | 0.8709 | 0.7901 | 74.58% | 84.00% | **79.30%** |
| **`y_food`** | Unweighted | 0.2675 | 0.9105 | 0.6264 | 0.5904 | 55.74% | 62.77% | 91.44% |
| **`y_food`** | Weighted (`Multiplier`) | 0.2675 | **0.9186** | **0.6405** | **0.6107** | 58.32% | 64.09% | **92.45%** |
| **`y_services`** | Unweighted | 0.3629 | 0.8751 | **0.8384** | **0.7643** | 70.01% | 84.15% | 77.83% |
| **`y_services`** | Weighted (`Multiplier`) | 0.3629 | **0.8787** | 0.8316 | 0.7579 | 69.97% | 82.66% | **78.70%** |
| **`y_goods`** | Unweighted | 0.3311 | 0.8764 | **0.7386** | **0.6742** | 62.33% | 73.42% | 80.72% |
| **`y_goods`** | Weighted (`Multiplier`) | 0.3311 | **0.8812** | 0.7216 | 0.6518 | 61.47% | 69.38% | **82.44%** |

*(Model selection was decided on training out-of-fold F1 rather than test scores: Tuned XGBoost outperformed the 3-model ensemble [XGBoost + LightGBM + CatBoost] on OOF F1 across all four targets—`y_all` 0.8026 vs 0.8020, `y_food` 0.5581 vs 0.5566, `y_services` 0.7618 vs 0.7597, and `y_goods` 0.6689 vs 0.6687.)*

---

## 6. SHAP Explainability, Segmentation & Calibration

1. **SHAP Infrastructure Gate (`03_eda/shap_food_vs_services.png`):**
   * Side-by-side SHAP plots confirm that `Sector` and `Possess_WashingMachine` carry much higher importance for **`y_food`** than **`y_services`**, turning the "urban delivery infrastructure gate" hypothesis into direct model evidence.

![SHAP Food vs Services](03_eda/shap_food_vs_services.png)

![SHAP Dependence Max Years Education](03_eda/shap_dependence_max_years_edu.png)

2. **Digitally Ready Non-Adopters (`04_results/ready_non_adopters.csv`):**
   * **1,288 / 52,433 test households (`2.46%`)** have predicted probability `> 0.80` for `y_all` yet spent ₹0 online (`y_all == 0`), compared to **13,466** true positives.
   * Split: **828 Urban (`64.3%`)** and **460 Rural (`35.7%`)**; top 5 states are **Maharashtra (176)**, **Karnataka (78)**, **Uttar Pradesh (75)**, **Telangana (70)**, and **Tamil Nadu (65)**.
   * Compared to True Positives, they have high internet usage (`77.0%` vs `80.6%` household share) and education (`14.79` vs `15.33` yrs), but lower monthly expenditure (`₹16,193` vs `₹19,023`) and laptop ownership (`13.1%` vs `26.5%`)—making them a strong candidate segment for mobile-first e-commerce onboarding (subject to the recall-window caveat below).
3. **Calibration (`04_results/calibration_metrics.csv` & `03_eda/calibration_curves.png`):**
   * Keeping `scale_pos_weight=1` yields naturally well-calibrated probabilities: Raw Brier scores (`0.1398` `y_all`, `0.0554` `y_food`, `0.1421` `y_services`, `0.1221` `y_goods`) change by `< 0.0001` after OOF isotonic calibration.

![Calibration Reliability Curves](03_eda/calibration_curves.png)

---

## 7. Performance Plateau & Limitations

* **Performance Plateau with Available Features:** Across three distinct GBDT families (XGBoost, LightGBM, CatBoost), `y_all` consistently plateaus around `~0.88` ROC-AUC / `~78.9%` unweighted Accuracy. Without online behavioral/clickstream history, personal preference between two demographically identical households is hard to separate further with offline survey features alone.
* **Limitations:**
  1. **Expenditure-leakage check:** `mean_monthly_exp` includes total household consumption (which mathematically includes online spend); removing it drops CV ROC-AUC by `<= 0.0032` across all 4 targets, though `y_food` PR-AUC drops `0.0099` and F1 drops `0.0087`.
  2. **Single cross-sectional survey:** HCES 2023–24 is a one-time snapshot, not a longitudinal panel—associations cannot establish causality.
  3. **Simultaneous measurement:** `Used_Internet_Last_30_Days` is measured in the same 30-day window as the online expenditure target rather than strictly prior to purchase.
  4. **Short recall window on Ready Non-Adopters:** HCES asks about online spending over a short recall window, so some of the 1,288 "ready non-adopter" households likely do shop online occasionally and simply had ₹0 online spend during that specific recall period.
