import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "01_data"
DATA.mkdir(parents=True, exist_ok=True)

# Only setting someone else needs to change if raw HCES CSVs live elsewhere:
RAW_DATA_DIR = Path(os.environ.get("HCES_RAW_DIR", str(ROOT.parent)))
OUT_PATH = DATA / "final_table.csv"

HH_KEYS = [
    "FSU_Serial_No",
    "Sector",
    "State",
    "Sample_SU_No",
    "Sample_Sub_Division_No",
    "Second_Stage_Stratum_No",
    "Sample_Household_No",
]


def prep_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Fill NaNs in Sample_Sub_Division_No so merges are exact and deterministic."""
    df = df.copy()
    df["Sample_Sub_Division_No"] = df["Sample_Sub_Division_No"].fillna(-1)
    return df


def main():
    print("1/5 Loading LEVEL - 03 (base household profile)...")
    l3_cols = HH_KEYS + [
        "District", "Multiplier", "HH_Size_FDQ", "Engaged_in_Economic_Activity_Las",
        "NCO_2015_Code", "NIC_2008_Code", "Max_Income_Activity",
        "Self_Employment_Source_Sector", "Regular_Wage_Source_Sector",
        "Casual_Labour_Source_Sector", "Household_Type", "Religion_of_HH_Head",
        "Social_Group_of_HH_Head", "Land_Ownership", "Type_of_Land_Owned",
        "Total_Area_Land_Owned_Acres", "Dwelling_Unit_Exists", "Type_of_Dwelling_Unit",
        "Energy_Source_Cooking", "Energy_Source_Lighting", "Ration_Card_Type",
        "Benefitted_From_PMGKY",
    ]
    df_l3 = prep_keys(pd.read_csv(RAW_DATA_DIR / "LEVEL - 03.csv", usecols=l3_cols))
    n_hh = len(df_l3)
    print(f"    Base rows: {n_hh:,}")

    print("2/5 Loading & aggregating LEVEL - 02 (person demographics -> household)...")
    l2_cols = HH_KEYS + [
        "Person_Serial_No", "Gender", "Age", "Years_of_Education",
        "Used_Internet_Last_30_Days", "Meals_On_Payment",
    ]
    df_l2 = prep_keys(pd.read_csv(RAW_DATA_DIR / "LEVEL - 02 (Section 3).csv", usecols=l2_cols))
    df_l2["is_internet_user"] = (df_l2["Used_Internet_Last_30_Days"] == 1).astype(int)
    df_l2["is_age_18_35"] = ((df_l2["Age"] >= 18) & (df_l2["Age"] <= 35)).astype(int)
    df_l2["is_female"] = (df_l2["Gender"] == 2).astype(int)
    df_l2["is_eating_out"] = (df_l2["Meals_On_Payment"].fillna(0) > 0).astype(int)

    df_l2_agg = (
        df_l2.groupby(HH_KEYS, as_index=False)
        .agg(
            person_count=("Person_Serial_No", "count"),
            any_internet_user=("is_internet_user", "max"),
            pct_internet_users=("is_internet_user", "mean"),
            mean_age=("Age", "mean"),
            min_age=("Age", "min"),
            max_age=("Age", "max"),
            share_age_18_35=("is_age_18_35", "mean"),
            pct_female=("is_female", "mean"),
            max_years_edu=("Years_of_Education", "max"),
            mean_years_edu=("Years_of_Education", "mean"),
            any_meals_on_payment=("is_eating_out", "max"),
        )
    )
    del df_l2

    print("3/5 Loading LEVEL - 07 (subsidies, schooling, health; dropping Online_* cols)...")
    l7_cols = HH_KEYS + [
        "Kerosene_ration_card", "LPG_subsidy_received", "LPG_subsidized_cylinders",
        "Free_electricity", "Any_member_attended_school", "Num_govt_school_attended",
        "Num_private_school_attended", "Fee_waiver_received", "Ayushman_beneficiary",
        "Hospitalization_case", "Medical_benefit_received",
    ]
    df_l7 = prep_keys(pd.read_csv(RAW_DATA_DIR / "LEVEL - 07 (Section 4_2).csv", usecols=l7_cols))

    print("4/5 Loading LEVEL - 11 (durable assets; dropping Online_* & Free_* cols)...")
    possess_cols = [
        "Possess_Television", "Possess_Radio", "Possess_Laptop", "Possess_Mobile",
        "Possess_Bicycle", "Possess_Scooter", "Possess_Car", "Possess_Truck",
        "Possess_AnimalCart", "Possess_Refrigerator", "Possess_WashingMachine",
        "Possess_AirCooler",
    ]
    l11_cols = HH_KEYS + possess_cols + ["TV_Facility_Type"]
    df_l11 = prep_keys(pd.read_csv(RAW_DATA_DIR / "LEVEL - 11 (Section 4_3).csv", usecols=l11_cols))
    for col in possess_cols:
        df_l11[col] = df_l11[col].fillna(0).astype(int)
    df_l11["total_assets_count"] = df_l11[possess_cols].sum(axis=1)

    print("5/5 Loading & pivoting LEVEL - 15 (expenditure & y targets)...")
    l15_cols = HH_KEYS + ["SECTION", "MONTHLY_CONSUMPTION_EXP", "ONLINE_EXPENDITURE", "HOUSEHOLD_SIZE"]
    df_l15 = prep_keys(pd.read_csv(RAW_DATA_DIR / "LEVEL - 15 (Section 1_1, A2,B2  C2).csv", usecols=l15_cols))
    df_l15 = df_l15[df_l15["SECTION"].isin(["A2", "B2", "C2"])].copy()

    df_l15_exp = (
        df_l15.groupby(HH_KEYS, as_index=False)
        .agg(
            mean_monthly_exp=("MONTHLY_CONSUMPTION_EXP", "mean"),
            hh_size_l15=("HOUSEHOLD_SIZE", "first"),
        )
    )
    df_l15_exp["per_capita_exp"] = df_l15_exp["mean_monthly_exp"] / df_l15_exp["hh_size_l15"].replace(0, np.nan)

    online_piv = df_l15.pivot(index=HH_KEYS, columns="SECTION", values="ONLINE_EXPENDITURE").fillna(0).reset_index()
    online_piv["y_all"] = ((online_piv["A2"] + online_piv["B2"] + online_piv["C2"]) > 0).astype(int)
    online_piv["y_food"] = (online_piv["A2"] > 0).astype(int)
    online_piv["y_services"] = (online_piv["B2"] > 0).astype(int)
    online_piv["y_goods"] = (online_piv["C2"] > 0).astype(int)
    online_targets = online_piv[HH_KEYS + ["y_all", "y_food", "y_services", "y_goods"]]
    del df_l15, online_piv

    final_df = df_l3.merge(df_l2_agg, on=HH_KEYS, how="inner")
    assert len(final_df) == n_hh
    final_df = final_df.merge(df_l7, on=HH_KEYS, how="inner")
    assert len(final_df) == n_hh
    final_df = final_df.merge(df_l11, on=HH_KEYS, how="inner")
    assert len(final_df) == n_hh
    final_df = final_df.merge(df_l15_exp, on=HH_KEYS, how="inner")
    assert len(final_df) == n_hh
    final_df = final_df.merge(online_targets, on=HH_KEYS, how="inner")
    assert len(final_df) == n_hh

    final_df.to_csv(OUT_PATH, index=False)
    print(f"Done! Saved {OUT_PATH} ({final_df.shape[0]:,} x {final_df.shape[1]})")


if __name__ == "__main__":
    main()
