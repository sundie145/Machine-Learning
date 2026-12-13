# ML-02 | Clustering (Machine Learning)

**ใบงานที่ 2**: การจัดกลุ่มข้อมูล EEG, ECG และ Electricity Consumption

โปรเจกต์นี้จัดเก็บใบงาน Clustering ทั้ง 3 หัวข้อในโฟลเดอร์เดียว โดย **EEG ได้ทดลองกับข้อมูลจริงแล้ว** ส่วน ECG และ Electricity เตรียมโครงสร้างไว้และยังรอ Dataset เพื่อทดลองจริง

## ภาพรวมโปรเจกต์ (Project Overview)

| Topic | Input | Algorithm | Status | Details |
|---|---|---|---|---|
| EEG | `features_raw.csv` and `eeg_dataset.csv` | K-Means | ✅ Completed with actual data | [EEG experiment](EEG/README.md) |
| ECG | Heartbeat / ECG | K-Means (planned) | ⏳ Dataset required | [ECG workspace](ECG/README.md) |
| Electricity | Power consumption | K-Means (planned) | ⏳ Dataset required | [Electricity workspace](Electricity/README.md) |

## 1. EEG: การจัดกลุ่มสัญญาณคลื่นไฟฟ้าสมอง

### ข้อมูลและการตั้งค่าการทดลอง (Dataset and Experiment Setup)

| Setting | Value |
|---|---|
| Raw data | 8,064 rows, 32 EEG channels |
| EEG summary data | 2,000 rows; 4 EEG numeric features used |
| Windowing | 128 rows/window for raw signals (63 windows) |
| Feature extraction | mean, std, RMS, range, line length |
| Scaling | Standard / MinMax / Robust |
| Clustering | K-Means, k=2–6, random_state=42 |
| Evaluation | Silhouette, Davies-Bouldin; ARI/NMI/Purity for labeled stress data |
| Visualization | PCA 2D and multi-panel tuning charts |

### การปรับพารามิเตอร์ (Fine-tuning): Scaler และจำนวนกลุ่ม

**ข้อมูล EEG ที่มีป้ายกำกับ stress:** รวมกราฟ 3 ช่องในรูปเดียว ได้แก่ Silhouette, ARI และ Purity

![EEG stress tuning: Silhouette, ARI, Purity](figures/stress_tuning_3panels.png)

**ข้อมูลสัญญาณ EEG ดิบ:** รวมกราฟ 3 ช่องในรูปเดียว ได้แก่ Silhouette, Davies-Bouldin และ Inertia เนื่องจากไม่มี label จึงไม่คำนวณ ARI/Purity

![Raw EEG tuning: Silhouette, Davies-Bouldin, Inertia](figures/raw_tuning_3panels.png)

### การแสดงผลด้วย PCA (PCA Visualization)

![EEG stress PCA comparison](figures/stress_pca_2panels.png)

![Raw EEG PCA comparison](figures/raw_pca_2panels.png)

### ผลการทดลองและอภิปรายผล (Results and Discussion)

- เปรียบเทียบ Scaler 3 วิธี และค่า k จำนวน 5 ค่า โดยคำนวณคะแนนจาก CSV จริง
- ค่า ARI เทียบกับ stress ใกล้ศูนย์ แสดงว่ากลุ่มที่ได้ **ยังไม่สอดคล้องกับป้ายกำกับ stress อย่างชัดเจน**
- ข้อมูลมี label `stress` ไม่ใช่ seizure/non-seizure จึงไม่ใช้คะแนน Purity ของอาจารย์มาแทนผลทดลอง
- แบ่งสัญญาณดิบช่วงละ 128 แถว โดยไม่ได้อ้างว่าเป็นช่วงเวลาที่ทราบแน่นอน
- ตารางคะแนนเต็ม: [EEG summary](EEG/results/stress_tuning.csv) และ [Raw EEG](EEG/results/raw_tuning.csv)

### ขั้นตอนการทำงาน (Workflow)
1. โหลดข้อมูล EEG ทั้งสองไฟล์แยกกัน
2. ทำ Data Cleaning เลือก Numeric Features และแบ่งสัญญาณดิบเป็นช่วง
3. ปรับมาตราส่วนด้วย StandardScaler, MinMaxScaler และ RobustScaler
4. ฝึก K-Means โดยทดสอบ k=2–6
5. ประเมินคุณภาพ Clustering และเทียบ label เฉพาะชุดที่มีป้ายกำกับ
6. ลดมิติด้วย PCA 2D แล้วบันทึกกราฟและตาราง

### โค้ดและรายงาน (Source Code and Report)
- [Source code](EEG/main.py)
- [Thai experiment report](EEG/รายงานผล_EEG.md)
- [Detailed EEG README](EEG/README.md)

## 2. ECG: การจัดกลุ่มสัญญาณไฟฟ้าหัวใจ

**สถานะ:** รอ Dataset ECG เพื่อทดลองจริง [ดูแผนการทดลอง](ECG/README.md)

แนวทางคือ Preprocessing สัญญาณ ECG, เลือกค่า k, ประเมิน Clustering และอภิปรายข้อจำกัด โดยไม่สร้างผลลัพธ์สมมติ

## 3. Electricity: การจัดกลุ่มพฤติกรรมการใช้ไฟฟ้า

**สถานะ:** รอ Dataset การใช้ไฟฟ้าเพื่อทดลองจริง [ดูแผนการทดลอง](Electricity/README.md)

แนวทางคือจัดการ Missing Values, เลือกคุณลักษณะการใช้ไฟฟ้า, Scaling, K-Means, Tuning และวิเคราะห์รูปแบบการใช้พลังงาน

## โครงสร้างโปรเจกต์ (Project Structure)

```text
ML-02/
├── README.md             # One-page GitHub overview of all 3 tasks
├── EEG/
│   ├── README.md
│   ├── main.py
│   ├── requirements.txt
│   ├── รายงานผล_EEG.md
│   ├── data/
│   ├── results/
│   └── figures/
├── ECG/
│   ├── README.md
│   ├── data/
│   ├── results/
│   └── figures/
└── Electricity/
    ├── README.md
    ├── data/
    ├── results/
    └── figures/
```

## วิธีติดตั้งและรัน (Installation, VS Code บน Windows)

```powershell
cd ML-02/EEG
py -m pip install -r requirements.txt
py main.py
```

เมื่อรันแล้ว ดูผลใน `EEG/results/` และ `EEG/figures/` ส่วน ECG/Electricity ยังไม่มีโค้ดทดลองจริง

## ข้อจำกัด (Limitations)
- Clustering is unsupervised; group IDs are not medical diagnoses or confirmed behaviors.
- Label-based scores are meaningful only for datasets with genuine labels.
- The two EEG datasets are analyzed independently and are not joined without a common key.
- The README intentionally combines Thai explanations with standard English ML terms for clarity.

## เอกสารอ้างอิง (References)
- [Instructor's ML-02-Clustering example](https://github.com/aproot-en/Machine-Learning/tree/main/ML-02-Clustering)

> **หมายเหตุการแสดงรูปบน GitHub:** รูปทั้ง 4 ไฟล์อยู่ที่ `ML-02/figures/` และ README นี้ใช้ path แบบ relative `figures/ชื่อไฟล์.png` ต้องอัปโหลดโฟลเดอร์ `figures` พร้อม README ไม่ใช่อัปโหลดเฉพาะ README
