from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "01_data"
RESULTS = ROOT / "04_results"
CHART_DIR = ROOT / "03_eda"
CHART_DIR.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA / "final_train.csv"
Y_COLS = ["y_all", "y_food", "y_services", "y_goods"]
DROP_ID_COLS = [
    "FSU_Serial_No", "Sample_SU_No", "Sample_Sub_Division_No",
    "Second_Stage_Stratum_No", "Sample_Household_No", "Multiplier"
]


def main():
    df = pd.read_csv(TRAIN_PATH, low_memory=False)
    print(f"Loaded final_train.csv: {df.shape[0]:,} rows x {df.shape[1]} cols\n")

    edu_bin = pd.cut(
        df["max_years_edu"].fillna(-1),
        bins=[-2, 0, 5, 10, 12, 25],
        labels=["Missing/0", "1-5 yrs", "6-10 yrs", "11-12 yrs", "13+ (Grad+)"]
    )
    edu_summary = df.groupby(edu_bin, observed=False)[Y_COLS].mean().mul(100).round(2)

    age_bin = pd.cut(
        df["mean_age"],
        bins=[0, 25, 35, 45, 55, 120],
        labels=["<25", "25-35", "35-45", "45-55", "55+"]
    )
    age_summary = df.groupby(age_bin, observed=False)[Y_COLS].mean().mul(100).round(2)

    plt.style.use("seaborn-v0_8-whitegrid")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sec_rates = df.groupby("Sector")[Y_COLS].mean().mul(100)
    sec_rates.index = ["Rural (1)", "Urban (2)"]
    sec_rates.plot(kind="bar", ax=axes[0], rot=0, colormap="viridis")
    axes[0].set_title("Online Adoption (%) by Sector (Train)")
    axes[0].set_ylabel("Adoption Rate (%)")
    axes[0].set_ylim(0, 80)

    edu_summary.plot(kind="bar", ax=axes[1], rot=20, colormap="viridis")
    axes[1].set_title("Online Adoption (%) by Max Education in Household")
    axes[1].set_ylabel("Adoption Rate (%)")
    axes[1].set_ylim(0, 85)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "eda_sector_education.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    exp_q = pd.qcut(df["mean_monthly_exp"], q=4, labels=["Q1 (Low)", "Q2", "Q3", "Q4 (High)"])
    exp_rates = df.groupby(exp_q, observed=False)[Y_COLS].mean().mul(100)
    exp_rates.plot(kind="bar", ax=axes[0], rot=0, colormap="plasma")
    axes[0].set_title("Online Adoption (%) by Monthly Expenditure Quartile")
    axes[0].set_ylabel("Adoption Rate (%)")
    axes[0].set_ylim(0, 90)

    age_summary.plot(kind="line", marker="o", ax=axes[1], colormap="plasma")
    axes[1].set_title("Online Adoption (%) by Mean Household Age")
    axes[1].set_ylabel("Adoption Rate (%)")
    axes[1].set_ylim(0, 70)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "eda_expenditure_age.png", dpi=150)
    plt.close()
    print(f"Saved EDA charts to {CHART_DIR}")


if __name__ == "__main__":
    main()
