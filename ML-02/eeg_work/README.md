# ML-02 Clustering: การจัดกลุ่มสัญญาณไฟฟ้าสมอง EEG

## 1. ความสำคัญและวัตถุประสงค์
การจัดกลุ่ม (Clustering) เป็นการเรียนรู้แบบไม่มีผู้สอน (Unsupervised Learning) ใช้ค้นหารูปแบบความคล้ายคลึงในข้อมูลที่ยังไม่มีป้ายกำกับ โครงงานนี้ใช้ K-Means เพื่อจัดกลุ่มลักษณะสัญญาณ EEG โดยไม่สรุปว่ากลุ่มใดคืออารมณ์หรือโรคโดยตรง

**วัตถุประสงค์:** เตรียมข้อมูล EEG, ทดลองจำนวนกลุ่ม k, ประเมินด้วย SSE และ Silhouette Score, แสดงผล PCA และเปรียบเทียบกลุ่มกับตัวแปร stress ในชุดข้อมูลอีกชุดหนึ่ง

## 2. ชุดข้อมูล
- `data/features_raw.csv`: 8,064 แถว, 32 ช่องสัญญาณ EEG (เช่น Fp1, AF3, F3, O2) ไม่มีป้ายกำกับ ใช้เป็นการทดลองหลัก
- `data/eeg_dataset.csv`: 2,000 แถว มีสถิติ EEG (`eeg_mean`, `eeg_std`, `eeg_max`, `eeg_min`) และตัวแปร `stress` ใช้เป็นการทดลองเสริม **ไม่ใช่แถวเดียวกันกับข้อมูลชุดแรก**

## 3. หลักการทำงานของ K-Means
1. กำหนดจำนวนกลุ่ม k และเริ่มต้นจุดศูนย์กลาง (Centroids)
2. คำนวณ Euclidean distance จากข้อมูลแต่ละแถวไปยัง Centroid
3. กำหนดแถวข้อมูลให้อยู่กลุ่มที่มีระยะใกล้ที่สุด
4. คำนวณ Centroid ใหม่จากค่าเฉลี่ยของสมาชิกในกลุ่ม
5. ทำซ้ำจนค่ากลุ่ม/ศูนย์กลางคงที่หรือถึงเงื่อนไขหยุด

**การประเมิน:** Inertia/SSE ต่ำหมายถึงข้อมูลใกล้จุดศูนย์กลาง แต่ SSE มักลดลงเมื่อ k เพิ่ม จึงพิจารณา Silhouette Score ร่วมด้วย (ใกล้ 1 ดี, ใกล้ 0 กลุ่มทับซ้อน, ค่าลบอาจจัดผิดกลุ่ม) การทดลองหลักเลือก k จาก Silhouette Score สูงสุดในช่วง 2–8 และใช้ตัวอย่างสุ่มคงที่ 1,500 แถวเพื่อลดเวลา

## 4. ผังงาน (Flowchart)
```mermaid
flowchart TD
 A([Start]) --> B[Load EEG CSV]
 B --> C[Remove empty columns / convert numeric]
 C --> D[Impute missing values with median]
 D --> E[StandardScaler]
 E --> F[Train K-Means for k = 2..8]
 F --> G[Evaluate SSE and sampled Silhouette]
 G --> H[Choose best k by Silhouette]
 H --> I[Train final K-Means]
 I --> J[PCA 2D visualization]
 J --> K[Save labels, plots and summary]
 K --> L([End])
```

## 5. วิธีรันใน VS Code
1. เปิดโฟลเดอร์โปรเจกต์ `eeg_work` ด้วย **File > Open Folder**
2. เปิด **Terminal > New Terminal**
3. ติดตั้งไลบรารี:
   ```bash
   python -m pip install -r requirements.txt
   ```
4. รัน:
   ```bash
   python main.py
   ```
5. เปิดโฟลเดอร์ `results/` เพื่อดูผลลัพธ์

## 6. ไฟล์ผลลัพธ์
- `results/k_evaluation.csv`: ค่า SSE และ Silhouette สำหรับ k = 2..8
- `results/k_selection.png`: กราฟ Elbow และ Silhouette
- `results/raw_pca_clusters.png`: กราฟการจัดกลุ่มข้อมูล EEG บน PCA 2 มิติ
- `results/raw_clusters.csv`: EEG พร้อม Cluster และพิกัด PCA
- `results/stress_clusters.csv`: ชุดข้อมูลเสริมพร้อม Cluster
- `results/stress_crosstab.csv`: ตารางเทียบ Cluster กับ Stress
- `results/summary.json`: สรุปผลจริงจากการรัน

## 7. การวิเคราะห์ผลและข้อจำกัด
อ่านค่า `summary.json` ประกอบกราฟ `k_selection.png` เพื่อดูจำนวนกลุ่มที่เหมาะสมในช่วงที่ทดสอบ และดู `raw_pca_clusters.png` เพื่อดูแนวโน้มการแยกกลุ่ม **PCA เป็นภาพฉาย 2 มิติ ไม่ใช่พื้นที่ที่ K-Means ใช้ฝึก** หากกลุ่มซ้อนกันบนภาพ ไม่ได้แปลว่ากลุ่มซ้อนกันใน 32 มิติเสมอไป

การทดลองเสริมใช้เฉพาะสถิติ EEG 4 ตัวเป็น Feature; `stress` ไม่ถูกใช้ในการฝึก K-Means แต่ใช้ประเมินภายนอกด้วย Adjusted Rand Index (ARI) ซึ่งเท่ากับ 1 เมื่อการแบ่งกลุ่มตรงกันสมบูรณ์, ใกล้ 0 เมื่อใกล้เคียงการสุ่ม และอาจติดลบได้ หาก ARI ต่ำแสดงว่ากลุ่ม EEG ที่ได้ไม่สอดคล้องกับป้าย stress ในข้อมูลนี้ ไม่ควรอ้างว่าโมเดลตรวจจับความเครียดได้

ข้อจำกัด: สัญญาณ 32 ช่องยังไม่ผ่านการกรองสัญญาณรบกวนเชิงเวลา/ความถี่; ไม่มีข้อมูลอัตราสุ่มหรือคำอธิบาย label; K-Means สมมติกลุ่มค่อนข้างกลมและไวต่อ outlier; ไม่สามารถตีความกลุ่มเป็นพฤติกรรมจริงได้โดยไม่มีข้อมูลกำกับและการตรวจสอบจากผู้เชี่ยวชาญ

## 8. การเผยแพร่ GitHub
สร้างโฟลเดอร์ `ML-02-Clustering/EEG/` ใน Repository แล้วอัปโหลด `main.py`, `requirements.txt`, `README.md`, `data/`, `results/` โดยไม่ต้องอัปโหลดโฟลเดอร์ `.venv` หากข้อมูลมีข้อจำกัดสิทธิ์การเผยแพร่ ให้ตรวจสอบสิทธิ์ก่อนอัปโหลด

## 9. แหล่งอ้างอิง
- เอกสารประกอบการสอน `ML-02-Clustering.pdf` และใบงาน `ML-02.docx` ที่ผู้ใช้ให้มา
- https://scikit-learn.org/stable/modules/clustering.html
- https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html
- https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html
