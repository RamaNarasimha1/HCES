from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "01_data"
RESULTS = ROOT / "04_results"

IN_PATH = DATA / "final_table.csv"
TRAIN_PATH = DATA / "final_train.csv"
TEST_PATH = DATA / "final_test.csv"

Y_COLS = ["y_all", "y_food", "y_services", "y_goods"]


def main():
    df = pd.read_csv(IN_PATH, low_memory=False)
    y_combo = (
        df["y_all"].astype(str)
        + "_" + df["y_food"].astype(str)
        + "_" + df["y_services"].astype(str)
        + "_" + df["y_goods"].astype(str)
    )

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(sgkf.split(df, y_combo, groups=df["FSU_Serial_No"]))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    assert len(train_df) + len(test_df) == len(df)
    assert len(set(train_df["FSU_Serial_No"]).intersection(set(test_df["FSU_Serial_No"]))) == 0

    train_df.to_csv(TRAIN_PATH, index=False)
    test_df.to_csv(TEST_PATH, index=False)
    print(f"Saved {TRAIN_PATH} ({len(train_df):,}) and {TEST_PATH} ({len(test_df):,})")


if __name__ == "__main__":
    main()
