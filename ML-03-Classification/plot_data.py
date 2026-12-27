import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from config import CLASSES, COLORS, CSV_DIR, LABEL, PLOT_DIR, SEED
from load_data import load_ecg
from preprocess import clean_features, sampling_rate

def box_by_class(ax, values, label, title):
    boxes = ax.boxplot([values[label == c] for c in CLASSES], patch_artist=True, showfliers=False)
    ax.set_xticklabels(CLASSES)
    for box, color in zip(boxes["boxes"], COLORS):
        box.set(facecolor=color, alpha=0.6)
    ax.set_title(title)

def main():
    ecg = load_ecg()
    clean, label = clean_features(ecg), ecg[LABEL]

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))
    box_by_class(axes[0, 0], clean["heart_rate"], label, "Heart rate (beats/min)")
    box_by_class(axes[0, 1], clean["QRSseg"], label, "QRS duration (s)")
    box_by_class(axes[1, 0], clean["QTseg"], label, "QT duration (s)")
    box_by_class(axes[1, 1], clean["RR_variation"], label, "RR variation (SDRR / RRmean)")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "02_features.png"), dpi=130)
    plt.close(fig)

    rate = sampling_rate(ecg)
    rate.groupby(label).describe().loc[CLASSES].round(1).to_csv(os.path.join(CSV_DIR, "02_sampling_rate.csv"))
    rng = np.random.default_rng(SEED)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (name, color) in enumerate(zip(CLASSES, COLORS)):
        points = rate[label == name]
        ax.scatter(i + rng.uniform(-0.25, 0.25, len(points)), points, s=8, alpha=0.5, color=color)
        ax.text(i + 0.3, points.median(), f"{points.median():.0f}", va="center")
    ax.set(title="Sampling rate recovered from RRmean x hbpermin / 60", ylabel="Points per second",
           xticks=range(4), xlim=(-0.5, 3.7))
    ax.set_xticklabels(CLASSES)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "02_sampling_rate.png"), dpi=130)
    plt.close(fig)
    print("ค่ากลางของจำนวนจุดต่อวินาที:", rate.groupby(label).median().round(1).to_dict())

if __name__ == "__main__":
    main()