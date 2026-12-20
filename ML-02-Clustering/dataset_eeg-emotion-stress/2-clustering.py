import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score

df = pd.read_csv("eeg_dataset.csv")
features = ["eeg_mean", "eeg_std", "eeg_max", "eeg_min"]
X = df[features]

print(f"ขนาดข้อมูลที่ใช้เทรน: {X.shape} | ค่าว่าง: {X.isna().sum().sum()}")

X_scaled = StandardScaler().fit_transform(X)

k_range = range(2, 8)
sse, sil_scores = [], []

print("\nคำนวณค่า k = 2 ถึง 7 (K-Means)")
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    sse.append(km.inertia_)
    sil = silhouette_score(X_scaled, labels)
    sil_scores.append(sil)
    print(f"k = {k} | SSE = {km.inertia_:.2f} | Silhouette = {sil:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(k_range, sse, marker="o")
axes[0].set_title("Elbow Method (SSE) - eeg_dataset")
axes[0].set_xlabel("k")
axes[0].set_ylabel("SSE (Inertia)")
axes[0].grid(True)

axes[1].plot(k_range, sil_scores, marker="o", color="orange")
axes[1].set_title("Silhouette Score - eeg_dataset")
axes[1].set_xlabel("k")
axes[1].set_ylabel("Silhouette")
axes[1].grid(True)

plt.tight_layout()
plt.savefig("elbow_silhouette.png", dpi=150)
plt.close()

k_best = 5
km_best = KMeans(n_clusters=k_best, random_state=42, n_init=10)
labels_best = km_best.fit_predict(X_scaled)

print(f"\nผลลัพธ์ K-Means (k = {k_best})")
print(f"Silhouette = {silhouette_score(X_scaled, labels_best):.4f}")
print(f"Davies-Bouldin = {davies_bouldin_score(X_scaled, labels_best):.4f}")

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(7, 5))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels_best, cmap="viridis", s=12, alpha=0.7)
plt.title(f"K-Means Clustering (k = {k_best}) - PCA 2D")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.tight_layout()
plt.savefig("kmeans_pca.png", dpi=150)
plt.close()
