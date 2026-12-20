# Lab 2: K-Means Clustering (EEG Dataset)

ทำ Clustering เปรียบเทียบผล K-Means ระหว่างชุดข้อมูล EEG 2 ชุด

## โฟลเดอร์ข้างใน
- `dataset_features-raw/` : `features_raw.csv` (8,064 แถว, ใช้ 32 คอลัมน์)
- `dataset_eeg-emotion-stress/` : `eeg_dataset.csv` (2,000 แถว, ใช้ 4 คอลัมน์: `eeg_mean`, `eeg_std`, `eeg_max`, `eeg_min`)
# ML-02-Clustering

EEG Clustering is a Python project that uses **K-Means** to group EEG signals based on brain activity across two datasets. Each dataset includes data checking, preprocessing, clustering, performance evaluation, and parameter fine-tuning. The results are saved as `.csv` files and displayed using graphs.

## Dataset and Experiment Setup

| Setting | `dataset_features-raw` | `dataset_eeg-emotion-stress` |
| :--- | :--- | :--- |
| **File** | `features_raw.csv` | `eeg_dataset.csv` |
| **Shape / Features** | 8,064 rows × 32 columns (dropped `Unnamed: 32`) | 2,000 rows × 4 features (`eeg_mean`, `eeg_std`, `eeg_max`, `eeg_min`) |
| **Labels (reference)** | None | `valence`, `arousal`, `stress` |
| **Missing Values** | 0 | 0 |
| **Scaling** | `StandardScaler` | `StandardScaler` |
| **Algorithm** | K-Means, `n_init=10`, `random_state=42` | K-Means, `n_init=10`, `random_state=42` |
| **Model (`k`)** | `k = 3` | `k = 5` |
| **Choosing `k`** | Elbow method (SSE) + Silhouette score, `k = 2–7` | Elbow method (SSE) + Silhouette score, `k = 2–7` |
| **Visualization** | PCA to 2D | PCA to 2D |

## Project Structure

```text
ML-02-Clustering/
├── dataset_features-raw/
│   ├── 1-check_data.py        # ตรวจสอบโครงสร้างข้อมูลเบื้องต้น
│   ├── 2-clustering.py        # Preprocess + Elbow Method + K-Means + PCA
│   ├── 3-evaluation.py        # ประเมินผล K-Means -> evaluation.csv
│   ├── 4-finetune_kmeans.py   # Fine-tuning พารามิเตอร์ -> tuning_*.csv, tuning_scaler_k.png
│   ├── features_raw.csv       # ชุดข้อมูล EEG
│   ├── evaluation.csv         # ผลการประเมินโมเดลตั้งต้น
│   ├── tuning_scaler_k.csv    # ผลการทดสอบ Scaler และ k
│   ├── tuning_params.csv      # ผลการทดสอบพารามิเตอร์อื่น ๆ ของ K-Means
│   ├── elbow_silhouette.png   # กราฟหาค่า k ที่เหมาะสม
│   ├── kmeans_pca.png         # กราฟ PCA แสดงการจัดกลุ่ม
│   └── tuning_scaler_k.png    # กราฟเปรียบเทียบ Scaler และ k
├── dataset_eeg-emotion-stress/
│   ├── 1-check_data.py
│   ├── 2-clustering.py
│   ├── 3-evaluation.py
│   ├── 4-finetune_kmeans.py
│   ├── eeg_dataset.csv
│   ├── evaluation.csv
│   ├── tuning_scaler_k.csv
│   ├── tuning_params.csv
│   ├── elbow_silhouette.png
│   ├── kmeans_pca.png
│   └── tuning_scaler_k.png
└── README.md
```

## Clustering Performance

| Dataset | Model | Silhouette | Davies-Bouldin |
| :--- | :--- | ---: | ---: |
| `features_raw.csv` | K-Means, `k = 3` | 0.5536 | 0.8051 |
| `eeg_dataset.csv` | K-Means, `k = 5` | 0.1930 | 1.3534 |

**Summary:** `features_raw.csv` with `k = 3` achieves better clustering performance (Silhouette 0.5536, Davies-Bouldin 0.8051) compared to `eeg_dataset.csv` with `k = 5`.

| `features_raw.csv` (`k = 3`) | `eeg_dataset.csv` (`k = 5`) |
| :---: | :---: |
| ![K-Means PCA features_raw](dataset_features-raw/kmeans_pca.png) | ![K-Means PCA eeg_dataset](dataset_eeg-emotion-stress/kmeans_pca.png) |
| **PCA: K-Means (`k = 3`)** | **PCA: K-Means (`k = 5`)** |



## เทียบผลที่ได้

| หัวข้อ | features_raw.csv | eeg_dataset.csv |
| :--- | :---: | :---: |
| ข้อมูลที่ใช้เทรน | 8,064 × 32 | 2,000 × 4 |
| ค่าตั้งต้น (StandardScaler) | k = 3 | k = 5 |
| Silhouette (ก่อนจูน) | 0.5536 | 0.1930 |
| Davies-Bouldin (ก่อนจูน) | 0.8051 | 1.3534 |
| ตัวที่ดีสุดหลังจูน | RobustScaler (k = 3) | MinMaxScaler (k = 2) |
| Silhouette (หลังจูน) | 0.6123 | 0.1989 |

## สรุป

- **features_raw.csv** แบ่งกลุ่มได้ชัดกว่าเยอะ เพราะมี 32 ฟีเจอร์ พอเปลี่ยนจาก StandardScaler เป็น RobustScaler ค่า Silhouette ขยับจาก 0.5536 ไป 0.6123
- **eeg_dataset.csv** ข้อมูลมันทับกันเยอะเพราะมีแค่ 4 ค่าสถิติพื้นฐาน ลองจูน Scaler กับ k หลายแบบแล้วค่า Silhouette ก็อยู่แถว ๆ 0.17–0.19 ขึ้นมาสุดแค่ 0.1989

## กราฟเทียบ PCA
![PCA Comparison](pca_comparison_4panel.png)
