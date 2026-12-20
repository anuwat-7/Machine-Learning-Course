import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

df = pd.read_csv("eeg_dataset.csv")
features = ["eeg_mean", "eeg_std", "eeg_max", "eeg_min"]
X_scaled = StandardScaler().fit_transform(df[features])

k_best = 5
km = KMeans(n_clusters=k_best, random_state=42, n_init=10)
labels = km.fit_predict(X_scaled)

sil = silhouette_score(X_scaled, labels)
dbi = davies_bouldin_score(X_scaled, labels)

eval_df = pd.DataFrame([
    {
        "Model": f"K-Means (k={k_best})",
        "Silhouette": round(sil, 4),
        "Davies-Bouldin": round(dbi, 4),
        "Inertia (SSE)": round(km.inertia_, 2),
    }
])

print("ผลการประเมิน K-Means")
print(eval_df.to_string(index=False))

eval_df.to_csv("evaluation.csv", index=False)
