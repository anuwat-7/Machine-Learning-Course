import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# 1. โหลดข้อมูลทั้ง 2 ชุดจากโฟลเดอร์ย่อย
df_raw = pd.read_csv("dataset_features-raw/features_raw.csv")
X_raw = df_raw.drop(columns=["Unnamed: 32"], errors="ignore")

df_stress = pd.read_csv("dataset_eeg-emotion-stress/eeg_dataset.csv")
X_stress = df_stress[["eeg_mean", "eeg_std", "eeg_max", "eeg_min"]]

# 2. Scale และทำ PCA 2D
X_raw_s = StandardScaler().fit_transform(X_raw)
X_raw_pca = PCA(n_components=2).fit_transform(X_raw_s)

X_stress_s = StandardScaler().fit_transform(X_stress)
X_stress_pca = PCA(n_components=2).fit_transform(X_stress_s)

# 3. สร้างกราฟ 4 ช่อง (2 แถว × 2 คอลัมน์)
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle("EEG Cluster Visualization: PCA Comparison", fontsize=14, fontweight="bold")

configs = [
    (axes[0, 0], X_stress_s, X_stress_pca, 2, "STRESS | K-Means k=2 (StandardScaler)"),
    (axes[0, 1], X_stress_s, X_stress_pca, 3, "STRESS | K-Means k=3 (StandardScaler)"),
    (axes[1, 0], X_raw_s, X_raw_pca, 2, "RAW | K-Means k=2 (StandardScaler)"),
    (axes[1, 1], X_raw_s, X_raw_pca, 3, "RAW | K-Means k=3 (StandardScaler)"),
]

for ax, X_s, X_pca, k, title in configs:
    labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_s)
    for c in range(k):
        mask = labels == c
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1], s=8, alpha=0.6, label=f"Cluster {c}")
    ax.set_title(title)
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

plt.tight_layout()
plt.savefig("pca_comparison_4panel.png", dpi=150)
plt.close()
print("บันทึกรูป pca_comparison_4panel.png เรียบร้อยแล้ว!")
