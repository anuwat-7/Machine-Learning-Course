import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

df = pd.read_csv("eeg_dataset.csv")
features = ["eeg_mean", "eeg_std", "eeg_max", "eeg_min"]
X = df[features]

scalers = {
    "standard": StandardScaler(),
    "minmax": MinMaxScaler(),
    "robust": RobustScaler(),
}
k_range = [2, 3, 4, 5, 6]

rows_scaler_k = []
sil_plot = {name: [] for name in scalers}
dbi_plot = {name: [] for name in scalers}

print("1. ทดสอบ scaler และ n_clusters (k = 2-6)")
for name, scaler in scalers.items():
    X_s = scaler.fit_transform(X)
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_s)
        sil = silhouette_score(X_s, labels)
        dbi = davies_bouldin_score(X_s, labels)

        sil_plot[name].append(sil)
        dbi_plot[name].append(dbi)
        rows_scaler_k.append({
            "scaler": name,
            "k": k,
            "silhouette": round(sil, 4),
            "davies_bouldin": round(dbi, 4),
            "inertia": round(km.inertia_, 2),
        })
        print(f"scaler={name} | k={k} | Silhouette={sil:.4f} | Davies-Bouldin={dbi:.4f}")

pd.DataFrame(rows_scaler_k).to_csv("tuning_scaler_k.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for name in scalers:
    axes[0].plot(k_range, sil_plot[name], marker="o", label=name)
    axes[1].plot(k_range, dbi_plot[name], marker="o", label=name)

axes[0].set_title("Silhouette Score (higher is better)")
axes[0].set_xlabel("k")
axes[0].set_ylabel("Silhouette")
axes[0].legend()
axes[0].grid(True)

axes[1].set_title("Davies-Bouldin Index (lower is better)")
axes[1].set_xlabel("k")
axes[1].set_ylabel("Davies-Bouldin")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("tuning_scaler_k.png", dpi=150)
plt.close()

X_std = StandardScaler().fit_transform(X)
k_best = 5
rows_params = []

print(f"\n2. ทดสอบ n_init (k={k_best})")
for n_init in [1, 10, 20]:
    km = KMeans(n_clusters=k_best, n_init=n_init, random_state=42)
    labels = km.fit_predict(X_std)
    sil = silhouette_score(X_std, labels)
    dbi = davies_bouldin_score(X_std, labels)
    rows_params.append({
        "parameter": "n_init",
        "value": n_init,
        "inertia": round(km.inertia_, 2),
        "n_iter": km.n_iter_,
        "silhouette": round(sil, 4),
        "davies_bouldin": round(dbi, 4),
    })
    print(f"n_init={n_init} | Inertia={km.inertia_:.2f} | Silhouette={sil:.4f}")

print(f"\n3. ทดสอบ init (k={k_best})")
for init in ["k-means++", "random"]:
    km = KMeans(n_clusters=k_best, init=init, n_init=10, random_state=42)
    labels = km.fit_predict(X_std)
    sil = silhouette_score(X_std, labels)
    dbi = davies_bouldin_score(X_std, labels)
    rows_params.append({
        "parameter": "init",
        "value": init,
        "inertia": round(km.inertia_, 2),
        "n_iter": km.n_iter_,
        "silhouette": round(sil, 4),
        "davies_bouldin": round(dbi, 4),
    })
    print(f"init={init} | Iterations={km.n_iter_} | Silhouette={sil:.4f}")

print(f"\n4. ทดสอบ max_iter (k={k_best})")
for max_iter in [10, 100, 300]:
    km = KMeans(n_clusters=k_best, max_iter=max_iter, n_init=10, random_state=42)
    labels = km.fit_predict(X_std)
    sil = silhouette_score(X_std, labels)
    dbi = davies_bouldin_score(X_std, labels)
    rows_params.append({
        "parameter": "max_iter",
        "value": max_iter,
        "inertia": round(km.inertia_, 2),
        "n_iter": km.n_iter_,
        "silhouette": round(sil, 4),
        "davies_bouldin": round(dbi, 4),
    })
    print(f"max_iter={max_iter} | Iterations={km.n_iter_} | Silhouette={sil:.4f}")

print(f"\n5. ทดสอบ algorithm (k={k_best})")
for alg in ["lloyd", "elkan"]:
    km = KMeans(n_clusters=k_best, algorithm=alg, n_init=10, random_state=42)
    labels = km.fit_predict(X_std)
    sil = silhouette_score(X_std, labels)
    dbi = davies_bouldin_score(X_std, labels)
    rows_params.append({
        "parameter": "algorithm",
        "value": alg,
        "inertia": round(km.inertia_, 2),
        "n_iter": km.n_iter_,
        "silhouette": round(sil, 4),
        "davies_bouldin": round(dbi, 4),
    })
    print(f"algorithm={alg} | Inertia={km.inertia_:.2f} | Silhouette={sil:.4f}")

pd.DataFrame(rows_params).to_csv("tuning_params.csv", index=False)
