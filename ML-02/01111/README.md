# ML-02-Clustering | EEG Dataset ของเรา

โครงสร้างโปรเจกต์จัดตามตัวอย่าง GitHub ของอาจารย์ โดยใช้ **features_raw.csv ของเราเอง** เป็นข้อมูลหลัก (8,064 แถว, EEG 32 channels) ไม่ใช้ Bonn EEG ของอาจารย์

## Project Structure
```text
ML-02-Clustering/
├── EEG-dataset/
│   ├── features_raw.csv
│   └── eeg_dataset.csv
├── figures/                # รูปกราฟ
├── results/                # ผล CSV
├── load_data.py            # 1. โหลดข้อมูล
├── preprocess.py           # 2. เตรียมข้อมูล + StandardScaler
├── k_mean.py               # 3. ทดลอง k=2..8 และ K-Means + PCA
├── evaluation.py           # 4. Silhouette, Davies-Bouldin, Calinski-Harabasz
├── tune_kmean.py           # 5. ทดลอง scaler / k / init
├── plot_result.py          # 6. วาดกราฟ
├── k_cluster_run.py        # เรียกทุกขั้นตอน
├── requirements.txt
└── README.md
```

## วิธีรันใน VS Code
เปิดโฟลเดอร์นี้ แล้วเปิด Terminal:
```bash
python -m pip install -r requirements.txt
python k_cluster_run.py
```

## Dataset & Method
- **ข้อมูลหลัก:** `features_raw.csv` มี 32 ช่อง EEG ไม่มี true labels
- `eeg_dataset.csv` เป็นข้อมูลเสริม 2,000 แถว **ไม่เชื่อมต่อเป็นแถวเดียวกันกับข้อมูลหลัก** จึงไม่ได้ใช้ฝึกหรือประเมินโมเดลหลัก
- ตัดคอลัมน์ว่าง, แปลงเป็นตัวเลข, เติม missing ด้วย median, StandardScaler
- K-Means `random_state=42`, `n_init=10`; เลือก k ที่ Silhouette สูงสุดใน 2–8 จาก sample 1,500 แถว
- ใช้ PCA 2D สำหรับแสดงภาพเท่านั้น (ฝึกบนข้อมูล 32 มิติ)

## ผลทดลองหลัก
- จำนวนกลุ่มที่เลือก: **k=3**
- Sample Silhouette Score: **0.5349**
- จำนวนสมาชิกกลุ่ม 0/1/2: **320 / 7,464 / 280**
- PCA 2D อธิบายความแปรปรวนรวม **81.78%**
- ดูค่า metrics เพิ่มเติมใน `results/evaluation.csv` และการทดลองปรับพารามิเตอร์ใน `results/tuning_kmean.csv`

## Flowchart
```mermaid
flowchart TD
 A[Load EEG CSV] --> B[Preprocess]
 B --> C[Scale features]
 C --> D[Compare k using SSE and Silhouette]
 D --> E[Train K-Means]
 E --> F[Evaluate clustering]
 F --> G[Tune scaler / k / init]
 G --> H[PCA and plots]
 H --> I[Save CSV and PNG]
```

## อภิปรายผลและข้อจำกัด
Silhouette บอกความชัดเจนของกลุ่มในเชิงเรขาคณิต ไม่ใช่ Accuracy ในการจำแนกโรคหรืออารมณ์ เพราะชุดนี้ไม่มี true labels จึง **ไม่สามารถคำนวณ ARI/NMI/Purity เทียบกับความจริงอย่างมีความหมายได้** ไม่ควรนำค่า ARI หรือ Purity จากตัวอย่าง Bonn EEG ของอาจารย์มาใช้กับ Dataset นี้ กลุ่ม 1 มีสมาชิกส่วนใหญ่ ซึ่งอาจเกิดจากโครงสร้างข้อมูลหรือ outliers และควรตรวจสอบเพิ่ม หากต้องการสรุปพฤติกรรมจริงต้องมี label และข้อมูลวิธีเก็บ EEG

## อ้างอิง
- ตัวอย่างโครงสร้าง: https://github.com/aproot-en/Machine-Learning/tree/main/ML-02-Clustering
- https://scikit-learn.org/stable/modules/clustering.html
- เอกสารใบงาน ML-02 ของรายวิชา
