# Lab 2: K-Means Clustering (EEG Dataset)

ทำ Clustering เปรียบเทียบผล K-Means ระหว่างชุดข้อมูล EEG 2 ชุด

## โฟลเดอร์ข้างใน
- `dataset_features-raw/` : `features_raw.csv` (8,064 แถว, ใช้ 32 คอลัมน์)
- `dataset_eeg-emotion-stress/` : `eeg_dataset.csv` (2,000 แถว, ใช้ 4 คอลัมน์: `eeg_mean`, `eeg_std`, `eeg_max`, `eeg_min`)
# ML-02-Clustering

EEG Clustering ใช้อัลกอริทึม **K-Means** เพื่อจัดกลุ่มสัญญาณสมอง (EEG) ตามการทำงานของสมองจากชุดข้อมูล 2 ชุด โดยแต่ละชุดข้อมูลจะประกอบด้วยขั้นตอนการตรวจสอบข้อมูล การเตรียมข้อมูล (Preprocessing) การจัดกลุ่ม (Clustering) การประเมินผล และการปรับจูนพารามิเตอร์ (Fine-Tuning) ซึ่งผลลัพธ์จะถูกบันทึกเป็นไฟล์ `.csv` และแสดงผลผ่านกราฟ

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

## Clustering

| ชุดข้อมูล | โมเดล | Silhouette | Davies-Bouldin |
| :--- | :--- | ---: | ---: |
| `features_raw.csv` | K-Means, `k = 3` | 0.5536 | 0.8051 |
| `eeg_dataset.csv` | K-Means, `k = 5` | 0.1930 | 1.3534 |

**สรุป:** `features_raw.csv` ที่ `k = 3` แบ่งกลุ่มได้ดีกว่าชัดเจน (Silhouette 0.5536, Davies-Bouldin 0.8051) เมื่อเทียบกับ `eeg_dataset.csv` ที่ `k = 5`

| กราฟเปรียบเทียบ PCA (4 ช่อง) |
| :---: |
| ![PCA Comparison](pca_comparison_4panel.png) |
| **เปรียบเทียบผล K-Means ด้วย PCA (`StandardScaler`)** — ด้านบนคือ `eeg_dataset.csv` และด้านล่างคือ `features_raw.csv` (`k = 2` และ `k = 3`) |

## เทียบผลที่ได้

| หัวข้อ | features_raw.csv | eeg_dataset.csv |
| :--- | :---: | :---: |
| ข้อมูลที่ใช้เทรน | 8,064 × 32 | 2,000 × 4 |
| ค่าตั้งต้น (StandardScaler) | k = 3 | k = 5 |
| Silhouette (ก่อนจูน) | 0.5536 | 0.1930 |
| Davies-Bouldin (ก่อนจูน) | 0.8051 | 1.3534 |
| ตัวที่ดีสุดหลังจูน | RobustScaler (k = 3) | MinMaxScaler (k = 2) |
| Silhouette (หลังจูน) | 0.6123 | 0.1989 |

## Fine-Tuning K-Means

## การปรับจูนพารามิเตอร์ (Fine-Tuning K-Means)

| กราฟเปรียบเทียบ Scaler และ `k` (`features_raw.csv`) |
| :---: |
| ![Tuning Scaler & k (features_raw)](dataset_features-raw/tuning_scaler_k.png) |
| **`k = 3` ให้ผลดีที่สุดในทุก Scaler** (`RobustScaler` ได้ Silhouette สูงสุด ~0.61 และ Davies-Bouldin ต่ำสุด ~0.71) |

| กราฟเปรียบเทียบ Scaler และ `k` (`eeg_dataset.csv`) |
| :---: |
| ![Tuning Scaler & k (eeg_dataset)](dataset_eeg-emotion-stress/tuning_scaler_k.png) |
| **ค่าคะแนนค่อนข้างทับซ้อนกัน** โดย `StandardScaler` ที่ `k = 5` ให้ Silhouette ~0.193 และ Davies-Bouldin ~1.35 |

| พารามิเตอร์ | ค่าที่ทดสอบ | ผลต่อการทดลอง |
| :--- | :--- | :--- |
| `scaler` | `standard`, `minmax`, `robust` | `features_raw.csv` ได้ผลดีสุดเมื่อใช้ `RobustScaler` (`k = 3`, Silhouette 0.6123) ส่วน `eeg_dataset.csv` สูงสุดที่ `MinMaxScaler` (`k = 2`, Silhouette 0.1989) |
| `n_clusters` | `2, 3, 4, 5, 6` | `k = 3` เหมาะที่สุดสำหรับ `features_raw.csv` ส่วน `eeg_dataset.csv` ค่า `k = 5` สอดคล้องกับโมเดลตั้งต้น |
| `n_init` | `1, 10, 20` | การเพิ่มจำนวนรอบสุ่มจุดเริ่มต้นช่วยให้ผลการจัดกลุ่มเสถียรขึ้น |
| `init` | `k-means++`, `random` | `k-means++` ช่วยให้ลู่เข้าสู่จุดศูนย์กลางได้เร็วกว่า |
| `max_iter` | `10, 100, 300` | 100 รอบเพียงพอสำหรับการลู่เข้าในการทดลองนี้ |
| `algorithm` | `lloyd`, `elkan` | ทั้งสองอัลกอริทึมให้ผลลัพธ์เหมือนกัน |

**สรุป:** การเลือก `scaler` และค่า `k` ที่เหมาะสมส่งผลต่อค่า Silhouette และ Davies-Bouldin มากที่สุด ส่วนการปรับพารามิเตอร์อื่น ๆ ให้ผลลัพธ์ใกล้เคียงกับโมเดลตั้งต้น


## สรุป

## สรุปผล (Summary)

จากผลการทำ K-Means Clustering เปรียบเทียบระหว่างชุดข้อมูล EEG ทั้ง 2 ชุด พบว่า **`features_raw.csv`** (32 ฟีเจอร์) แบ่งกลุ่มได้ชัดเจนกว่ามาก โดยได้ค่า Silhouette สูงสุดที่ **0.6123** เมื่อใช้ `RobustScaler` (`k = 3`) ในขณะที่ **`eeg_dataset.csv`** (4 ฟีเจอร์สถิติพื้นฐาน) มีการทับซ้อนของข้อมูลสูง ทำให้ค่า Silhouette อยู่ที่ประมาณ **0.17–0.19** (สูงสุด **0.1989** ด้วย `MinMaxScaler`, `k = 2`) การคัดเลือกฟีเจอร์ที่เหมาะสมและการปรับค่า `scaler` กับ `k` จึงเป็นปัจจัยสำคัญที่ช่วยเพิ่มประสิทธิภาพการจัดกลุ่ม

## แหล่งอ้างอิง (References)

* **Dataset (`eeg_dataset.csv`):** [EEG Emotion and Stress Recognition Dataset — Kaggle](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset)
* **Dataset (`features_raw.csv`):** ชุดข้อมูลสัญญาณ EEG (8,064 แถว × 32 ฟีเจอร์) *(เติมลิงก์ที่ดาวน์โหลดมาได้เลยครับ)*
