import pandas as pd

f = "features_raw.csv"
print(f"ไฟล์: {f}")

df = pd.read_csv(f)
print(f"ขนาดข้อมูล (แถว, คอลัมน์): {df.shape}")
print(f"\nชื่อคอลัมน์ทั้งหมด ({len(df.columns)} คอลัมน์):")
print(list(df.columns))
print("\nข้อมูล 3 แถวแรก:")
print(df.head(3))
print(f"\nจำนวนค่าว่าง (Missing Values) ทั้งหมด: {df.isnull().sum().sum()}")
print("\nชนิดข้อมูล (Data Types):")
print(df.dtypes.value_counts())
