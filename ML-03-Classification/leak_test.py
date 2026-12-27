import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from config import CSV_DIR, LABEL, N_FOLDS, PLOT_DIR, SEED
from load_data import load_ecg
from preprocess import block_folds, clean_features, sampling_rate

def mean_accuracy(x, label, folds):
    tree = DecisionTreeClassifier(random_state=SEED)
    return np.mean([tree.fit(x.iloc[train], label.iloc[train]).score(x.iloc[test], label.iloc[test])
                    for train, test in folds])

def main():
    ecg = load_ecg()
    label = ecg[LABEL]

    experiments = {
        "A: 54 features + RECORD": ecg.drop(columns=LABEL),
        "B: 54 features": ecg.drop(columns=[LABEL, "RECORD"]),
        "C: sampling rate only": sampling_rate(ecg).to_frame("rate"),
        "D: exact heart rate only": ecg[["hbpermin"]],
        "E: rounded heart rate only": clean_features(ecg)[["heart_rate"]],
        "F: 12 clean features": clean_features(ecg),
    }

    shuffled = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(ecg, label))
    blocks = block_folds(label, N_FOLDS)
    table = pd.DataFrame([{"experiment": name, "n_features": x.shape[1],
                           "random_split": mean_accuracy(x, label, shuffled),
                           "block_split": mean_accuracy(x, label, blocks)}
                          for name, x in experiments.items()]).round(3)
    table.to_csv(os.path.join(CSV_DIR, "04_leak_test.csv"), index=False)
    print(table.to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 4.2))
    colors = ["#D85A30"] * 4 + ["#1D9E75"] * 2
    bars = ax.barh(table["experiment"], table["block_split"], color=colors)
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.axvline(0.25, color="gray", linestyle="--")
    ax.text(0.26, 5.75, "random guess = 0.25", color="gray", fontsize=8, va="center")
    ax.set(title="Accuracy of each feature set (orange = contains a leak)",
           xlabel="Accuracy (block split)", xlim=(0, 1.05), ylim=(-0.6, 6.1))
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "04_leak_test.png"), dpi=130)
    plt.close(fig)

if __name__ == "__main__":
    main()