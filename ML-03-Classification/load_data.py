import os
import pandas as pd
from config import CSV_DIR, DATA_FILE, LABEL

def load_ecg():
    return pd.read_csv(DATA_FILE)

def main():
    ecg = load_ecg()
    print(f"ข้อมูล {ecg.shape[0]:,} แถว x {ecg.shape[1]} คอลัมน์ | แถวซ้ำ {ecg.duplicated().sum()}")
    print("ชื่อคอลัมน์:", list(ecg.columns))
    print("\n3 แถวแรก:\n", ecg.head(3))
    print("\nชนิดข้อมูล:\n", ecg.dtypes.value_counts())
    print("\nจำนวนแต่ละโรค:", ecg[LABEL].value_counts().to_dict())
    print(f"ค่าที่หาย {ecg.isna().sum().sum():,} ช่อง ใน {(ecg.isna().sum() > 0).sum()} คอลัมน์")

    summary = ecg.drop(columns=LABEL).describe().T[["mean", "std", "min", "max"]].round(3)
    summary["missing"] = ecg.isna().sum()
    summary.to_csv(os.path.join(CSV_DIR, "01_data_summary.csv"))

if __name__ == "__main__":
    main()