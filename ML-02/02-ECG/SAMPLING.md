# รายละเอียดการสุ่มตัวอย่าง

- MIT-BIH: อ่าน `mitbih_train.csv` แบบ chunk และสุ่มแถวผ่าน NumPy RNG seed=42 ด้วยโอกาส 0.3 จากนั้นเลือกได้สูงสุด 400 แถวต่อคลาสจากข้อมูลที่พบในแต่ละ chunk; ผลลัพธ์ 1,807 แถว (คลาส 3 ได้ 207 แถว)
- PTBDB: ใช้ `pandas.DataFrame.sample(n=1000, random_state=42)` จาก `ptbdb_normal.csv` และ `ptbdb_abnormal.csv` อย่างละ 1,000 แถว
- เก็บไฟล์ subset ที่ใช้จริงใน `data/` เพื่อรันซ้ำได้ โดยไฟล์ข้อมูลต้นฉบับขนาดใหญ่ไม่ได้บรรจุใน ZIP
- `mitbih_test.csv` ยังไม่ใช้ในผลทดลองนี้ เพราะการประเมิน Clustering ไม่ใช่การวัด Classification accuracy บน test set
