# Lab 2: K-Means Clustering (EEG Dataset)

ทำ Clustering เปรียบเทียบผล K-Means ระหว่างชุดข้อมูล EEG 2 ชุด

## โฟลเดอร์ข้างใน
- `dataset_features-raw/` : `features_raw.csv` (8,064 แถว, ใช้ 32 คอลัมน์)
- `dataset_eeg-emotion-stress/` : `eeg_dataset.csv` (2,000 แถว, ใช้ 4 คอลัมน์: `eeg_mean`, `eeg_std`, `eeg_max`, `eeg_min`)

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

---

## กราฟผลการทดลอง

### 1. `dataset_features-raw` (`k = 3`)

| Elbow Method & Silhouette Score | K-Means Clustering (PCA 2D) |
| :---: | :---: |
| ![Elbow & Silhouette (features_raw)](dataset_features-raw/elbow_silhouette.png) | ![K-Means PCA (features_raw)](dataset_features-raw/kmeans_pca.png) |

| Scaler and k |
| :---: |
| ![Tuning Scaler & k (features_raw)](dataset_features-raw/tuning_scaler_k.png) |

### 2. `dataset_eeg-emotion-stress` (`k = 5`)

| Elbow Method & Silhouette Score | K-Means Clustering (PCA 2D) |
| :---: | :---: |
| ![Elbow & Silhouette (eeg_dataset)](dataset_eeg-emotion-stress/elbow_silhouette.png) | ![K-Means PCA (eeg_dataset)](dataset_eeg-emotion-stress/kmeans_pca.png) |

| Scaler and k |
| :---: |
| ![Tuning Scaler & k (eeg_dataset)](dataset_eeg-emotion-stress/tuning_scaler_k.png) |

- **features_raw.csv** แบ่งกลุ่มได้ชัดกว่าเยอะ เพราะมี 32 ฟีเจอร์ พอเปลี่ยนจาก StandardScaler เป็น RobustScaler ค่า Silhouette ขยับจาก 0.5536 ไป 0.6123
- **eeg_dataset.csv** ข้อมูลมันทับกันเยอะเพราะมีแค่ 4 ค่าสถิติพื้นฐาน ลองจูน Scaler กับ k หลายแบบแล้วค่า Silhouette ก็อยู่แถว ๆ 0.17–0.19 ขึ้นมาสุดแค่ 0.1989

## กราฟเทียบ PCA
![PCA Comparison](pca_comparison_4panel.png)
