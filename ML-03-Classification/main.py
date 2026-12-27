import time

import decisiontree
import dt_test
import finetune
import leak_test
import load_data
import plot_data
import preprocess

STEPS = [("1 โหลดข้อมูล", load_data), ("2 วาดกราฟ", plot_data), ("3 เตรียม feature", preprocess),
         ("4 ตรวจข้อมูลรั่ว", leak_test), ("5 Decision Tree ค่าเริ่มต้น", decisiontree),
         ("6 จูน", finetune), ("7 ทดสอบและเทียบโมเดล", dt_test)]

if __name__ == "__main__":
    for title, step in STEPS:
        print(f"\n===== ขั้นที่ {title} =====")
        start = time.time()
        step.main()
        print(f"-> ใช้เวลา {time.time() - start:.1f} วินาที")
    print("\nเสร็จแล้ว ดูผลที่ result_csv/ และ result_plot/")