import os
import numpy as np
import pandas as pd
from config import CSV_DIR, LABEL, N_FOLDS
from load_data import load_ecg
SEGMENTS = ["Pseg", "PQseg", "QRSseg", "QTseg", "STseg", "Tseg", "PTseg", "ECGseg"]

def sampling_rate(ecg):
    return ecg["RRmean"] * ecg["hbpermin"] / 60

def round_to(values, step):
    return (values / step).round() * step

def clean_features(ecg):
    clean = pd.DataFrame()
    clean["heart_rate"] = round_to(ecg["hbpermin"], 5)
    for name in SEGMENTS:
        clean[name] = ecg[name].round(2)
    clean["RR_variation"] = round_to(ecg["SDRR"] / ecg["RRmean"], 0.02)
    clean["RR_jump"] = round_to(ecg["SDSD"] / ecg["RRmean"], 0.02)
    clean["IBI_variation"] = round_to(ecg["IBISD"] / ecg["IBIM"], 0.02)
    return clean

def block_folds(label, n_folds):
    position = label.groupby(label).cumcount()
    size = label.groupby(label).transform("size")
    fold = (position * n_folds // size).to_numpy()
    return [(np.flatnonzero(fold != i), np.flatnonzero(fold == i)) for i in range(n_folds)]

def load_clean():
    ecg = load_ecg()
    return clean_features(ecg), ecg[LABEL]

def main():
    ecg = load_ecg()
    clean = clean_features(ecg)
    table = clean.assign(**{LABEL: ecg[LABEL], "fold": 0})
    for i, (_, test) in enumerate(block_folds(ecg[LABEL], N_FOLDS), start=1):
        table.loc[test, "fold"] = i
    table.to_csv(os.path.join(CSV_DIR, "03_clean_features.csv"), index=False)
    print(f"เหลือ {clean.shape[1]} feature: {list(clean.columns)}")
    print("ค่าที่หาย:", int(clean.isna().sum().sum()))

if __name__ == "__main__":
    main()