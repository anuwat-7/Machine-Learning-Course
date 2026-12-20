# EEG Signal Clustering with K-Means (ML-02 Clustering)

โปรเจกต์การทำ Unsupervised Learning (Clustering) เพื่อจัดกลุ่มข้อมูลสัญญาณสมอง (EEG) ด้วยอัลกอริทึม **K-Means** พร้อมการประเมินผลและการปรับจูนพารามิเตอร์ (Fine-Tuning)

## Dataset
* **File:** `features_raw.csv`
* **Shape (after cleaning):** `8,064 rows × 32 columns` (ตัดคอลัมน์ว่าง `Unnamed: 32` ออก)
* **Missing Values:** `0`

## Project Structure
```text
dataset_features-raw/
├── 1-check_data.py        # ตรวจสอบโครงสร้างข้อมูลเบื้องต้น
├── 2-clustering.py        # Preprocess + Elbow Method + K-Means + PCA
├── 3-evaluation.py        # ประเมินผล K-Means -> evaluation.csv
├── 4-finetune_kmeans.py   # Fine-tuning พารามิเตอร์ -> tuning_*.csv, tuning_scaler_k.png
├── features_raw.csv       # ชุดข้อมูล EEG
├── evaluation.csv         # ผลการประเมินโมเดลตั้งต้น
├── tuning_scaler_k.csv    # ผลการทดสอบ Scaler และ k
├── tuning_params.csv      # ผลการทดสอบพารามิเตอร์อื่น ๆ ของ K-Means
├── elbow_silhouette.png   # กราฟหาค่า k ที่เหมาะสม
├── kmeans_pca.png         # กราฟ PCA แสดงการจัดกลุ่ม
├── tuning_scaler_k.png    # กราฟเปรียบเทียบ Scaler และ k
└── README.md
```
