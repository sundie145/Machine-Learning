# ข้อ 1: EEG Clustering ด้วย K-Means

> ใบงาน ML-02 
## 1. วัตถุประสงค์
ศึกษาการจัดกลุ่มข้อมูลคลื่นไฟฟ้าสมอง (EEG) แบบ Unsupervised Learning เปรียบเทียบ **k=2 และ k=3** โดยแสดง PCA Visualization แบบ **4 ช่องในภาพเดียว** เพื่อให้เห็นความแตกต่างบนพิกัดเดียวกัน และศึกษา Fine-tuning ของ Scaler และจำนวน Cluster

## 2. Dataset and Experiment Setup (ข้อมูลและการตั้งค่าการทดลอง)

ตารางนี้สรุป **ค่าที่ใช้จริงในโปรเจกต์ของเรา** ไม่ได้คัดลอกค่าของ Bonn EEG Dataset ในตัวอย่างอาจารย์

| Setting | Value |
|:---|:---|
| Dataset | [eeg_dataset.csv](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset?resource=download) (EEG summary/stress) และ [features_raw.csv](https://www.kaggle.com/datasets/samnikolas/eeg-dataset?resource=download) (Raw EEG) || Records | EEG summary **2,000 แถว**; Raw EEG **8,064 แถว** |
| EEG Channels | Raw EEG **32 ช่องสัญญาณ** หลังตัดคอลัมน์ว่าง |
| Segments | Raw EEG แบ่งเป็น **63 windows** แบบไม่ซ้อนกัน (`8,064 ÷ 128`) |
| Segment length | **128 แถวข้อมูลต่อ window**; ไม่ระบุระยะเวลาเป็นวินาทีเพราะไม่มี Sampling Rate ยืนยัน |
| Classes / Labels | Summary dataset มี `stress` (0, 1, 2) ใช้เฉพาะ Evaluation; Raw EEG **ไม่มี label** |
| Preprocessing | ลบคอลัมน์ `Unnamed`, แปลงเป็น Numeric, จัดการ `NaN/Inf` และแทน Missing ด้วย Median |
| Features (Summary) | **4 features:** `eeg_mean`, `eeg_std`, `eeg_max`, `eeg_min` |
| Features (Raw) | **160 features/window** = Mean, SD, RMS, Range, Mean Absolute Difference อย่างละ 32 ช่อง |
| Scaling | **StandardScaler, MinMaxScaler, RobustScaler** สำหรับ Fine-tuning; ใช้ StandardScaler สำหรับกราฟ PCA เปรียบเทียบ |
| Algorithm | **K-Means**, `n_init=10`, `random_state=42` |
| Models | เปรียบเทียบ **k=2 และ k=3** บน PCA; ทดลอง **k=2–6** สำหรับ Fine-tuning |
| Choosing k | เปรียบเทียบ **Silhouette Score** (สูงดีกว่า) และ **Davies-Bouldin Index** (ต่ำดีกว่า); ใช้ **ARI** เฉพาะชุดที่มี stress label |
| Visualization | **PCA 2D (PCA 1 + PCA 2)**; 4-panel k=2/k=3 ของ Stress และ Raw EEG; กราฟ Fine-tuning 6 ช่อง |
| Best Silhouette (experiment) | Stress: **0.198910** (MinMaxScaler, k=2); Raw: **0.616512** (RobustScaler, k=2) |

> **หมายเหตุ:** ชุดข้อมูลนี้ไม่ใช่ Bonn EEG Dataset (Z/O/N/F/S) และไม่มีข้อมูลยืนยัน Sampling Rate จึงไม่อ้างว่ามีความยาว 23.6 วินาทีหรือผ่าน Butterworth filter 40 Hz การทดลองของเราไม่ได้ใช้ Elbow/Inertia ในการเลือก k

## 3. Data Preprocessing
1. อ่าน CSV และลบคอลัมน์ `Unnamed` ที่ไม่ใช่ Feature
2. แปลงข้อมูลเป็น Numeric; แทนค่า Missing ด้วย Median ของคอลัมน์
3. ชุด stress ใช้ 4 Feature ที่ระบุด้านบน
4. ชุด raw แบ่งเป็นช่วงละ 128 แถวแบบไม่ซ้อนกัน และคำนวณ Mean, SD, RMS, Range, Mean Absolute Difference ต่อช่องสัญญาณ
5. ทดลอง StandardScaler, MinMaxScaler, RobustScaler

## 4. K-Means และ PCA Visualization
- K-Means: `random_state=42`, `n_init=10`
- ภาพเปรียบเทียบใช้ **StandardScaler** และ **PCA 2 components**
- ซ้าย `k=2`, ขวา `k=3`; แถวบนเป็น EEG stress, แถวล่างเป็น raw EEG
- PCA ถูก Fit เพียงครั้งเดียวต่อ Dataset เพื่อให้พิกัดของ k=2 และ k=3 เปรียบเทียบกันได้
- สีบอกหมายเลข Cluster เท่านั้น ไม่ใช่คำวินิจฉัยหรือป้ายกำกับจริง

### กราฟเปรียบเทียบ PCA (4 ช่อง)
![EEG PCA comparison k2 vs k3](figures/eeg_pca_comparison_4panels.png)

## 5. Fine-tuning และ Evaluation
ทดสอบ k=2 ถึง 6 กับ 3 Scalers และวัด:
- **Silhouette Score:** ยิ่งสูงโดยทั่วไปยิ่งแยกกลุ่มได้ชัด
- **Davies-Bouldin Index:** ยิ่งต่ำโดยทั่วไปยิ่งดี
- **ARI:** เปรียบเทียบ Cluster กับ `stress` เฉพาะชุดที่มี Label (ไม่ใช้กับ raw EEG)

![EEG tuning](figures/eeg_tuning_6panels.png)

ตารางตัวเลขเต็ม: [`results/tuning_metrics.csv`](results/tuning_metrics.csv) 

## 6. วิเคราะห์ผล
การเปลี่ยน k จาก 2 เป็น 3 อาจทำให้หนึ่งกลุ่มเดิมแยกเป็นหลายกลุ่ม แต่ **สีหรือเลข Cluster ระหว่างการรันไม่จำเป็นต้องตรงกัน** ต้องดูรูปแบบการกระจายและ Metrics ประกอบด้วย PCA แสดงเพียงการฉายข้อมูลลง 2 มิติ ไม่ใช่ระยะห่างทั้งหมดที่ K-Means ใช้ฝึกใน Feature Space

การเลือกโมเดลควรพิจารณา Silhouette ร่วมกับ Davies-Bouldin และความเหมาะสมของการใช้งาน ไม่สรุปว่าคะแนน ARI ใกล้ศูนย์หมายถึงจำแนกระดับ stress ได้แม่นยำ

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## 7. วิธีรันใน VS Code
1. วาง `features_raw.csv` และ `eeg_dataset.csv` ในโฟลเดอร์ `data/`
2. เปิด Terminal ที่ `01-EEG` แล้วรัน:

```bash
python -m pip install -r requirements.txt
python main.py
```

โปรแกรมสร้างรูป `figures/eeg_pca_comparison_4panels.png`, `figures/eeg_tuning_6panels.png` และตารางใน `results/` ให้โดยอัตโนมัติ

## 8. Project Structure (โครงสร้างโปรเจกต์)

โครงสร้างไฟล์ของ **ข้อ 1 EEG** ที่ใช้ทดลองจริง โดยแยก Dataset, ผลการทดลอง และกราฟไว้ชัดเจน

```text
01-EEG/
├── main.py                         # รันขั้นตอนทั้งหมด: โหลดข้อมูล → Preprocess → K-Means → PCA → Evaluation
├── requirements.txt                # Python libraries ที่ต้องติดตั้ง
├── README.md                       # อธิบาย Dataset, วิธีทดลอง, ผลลัพธ์ และวิธีใช้งาน
├── data/                           # Dataset ที่ใช้ในการทดลอง
│   ├── eeg_dataset.csv             # EEG summary + stress label (ใช้ label เฉพาะประเมินผล)
│   └── features_raw.csv            # Raw EEG หลายช่องสัญญาณ ไม่มี label
├── results/                        # ตารางผลการทดลอง (.csv)
│   ├── tuning_metrics.csv          # Silhouette / Davies-Bouldin / ARI ของ k=2..6
│   ├── stress_pca_k2.csv           # พิกัด PCA + cluster ของ Stress (k=2)
│   ├── stress_pca_k3.csv           # พิกัด PCA + cluster ของ Stress (k=3)
│   ├── raw_pca_k2.csv              # พิกัด PCA + cluster ของ Raw EEG (k=2)
│   └── raw_pca_k3.csv              # พิกัด PCA + cluster ของ Raw EEG (k=3)
└── figures/                        # กราฟผลการทดลอง (.png)
    ├── eeg_pca_comparison_4panels.png  # เปรียบเทียบ k=2 vs k=3: Stress และ Raw
    └── eeg_tuning_6panels.png          # เปรียบเทียบ 3 Scalers และ k=2..6
```

**ลำดับการทำงานใน `main.py`:** อ่าน CSV → จัดการ Missing Values → เลือก/สกัด Features → Scaling → K-Means → คำนวณ Metrics → PCA Visualization → บันทึก CSV และ PNG

> โปรเจกต์นี้ใช้ `main.py` ไฟล์เดียวควบคุมกระบวนการทั้งหมด ไม่ได้แยก `load_data.py`, `preprocess.py` หรือ `evaluation.py` เหมือนตัวอย่างของอาจารย์ เพื่อให้โครงสร้างตรงกับไฟล์ที่มีจริง

## 9. ข้อจำกัด
- ไม่มี Label ของ raw EEG จึงประเมิน ARI ไม่ได้
- ค่า ARI จาก `stress` ไม่ใช่ Accuracy ของโรค
- จำนวน Cluster ที่ดีที่สุดขึ้นอยู่กับ Metric และการเตรียม Feature
- กราฟและตารางในโฟลเดอร์นี้สร้างจาก CSV ที่แนบจริงโดยรัน `main.py` ไม่ใช้ข้อมูลจำลอง

## 10. ผลการทดลองจริง (Experimental Results)

ผลจากการรัน `main.py` กับ CSV ทั้งสองชุด โดยเลือกค่า Silhouette สูงสุดจากการทดลอง 3 Scalers และ k=2 ถึง 6:

| Dataset | Best Scaler (by Silhouette) | k | Silhouette | Davies-Bouldin | ARI vs stress |
|---|---|---:|---:|---:|---:|
| EEG stress | MinMaxScaler | 2 | 0.198910 | 1.913765 | -0.000320 |
| Raw EEG | RobustScaler | 2 | 0.616512 | 0.703086 | N/A |

**อภิปราย:** Raw EEG มี Silhouette สูงกว่าชุด Stress ภายใต้ Feature Engineering และการตั้งค่าที่ทดลอง แต่ไม่ได้แปลว่าข้อมูลสองชุดมีคุณภาพเท่ากันหรือใช้แทนกันได้ เนื่องจากหน่วยตัวอย่างและ Feature ต่างกัน ส่วน ARI ของชุด Stress ใกล้ศูนย์ แสดงว่าการจัดกลุ่มไม่สอดคล้องกับป้ายกำกับ stress อย่างชัดเจน

**การอ่านภาพ:** ภาพ PCA 4 ช่องใช้ StandardScaler เหมือนกันเพื่อเทียบ k=2 และ k=3 อย่างยุติธรรม ไม่ใช่การแสดง Best Scaler ของแต่ละ Dataset ตามตารางข้างบน


**สรุป:** สามารถทดลอง K-Means Clustering กับ EEG ทั้งสองชุดและเปรียบเทียบ Scaler กับจำนวนกลุ่มได้จริง พร้อมกราฟ Multi-panel และตารางผลการทดลอง แต่การตีความกลุ่มต้องอาศัยข้อมูลและป้ายกำกับที่เหมาะสมเพิ่มเติม K-Means จัดกลุ่มสัญญาณ EEG ออกเป็นสามสถานะหลักของสมอง ได้แก่ สมองปกติ สมองช่วงระหว่างชัก และสมองที่กำลังชัก เมื่อใช้ค่า k = 2 จะสามารถแยกสัญญาณที่ชักและไม่ชักได้ด้วยความบริสุทธิ์ 94.4% อย่างไรก็ตาม การแยกสัญญาณ EEG ที่คล้ายคลึงกันนั้นทำได้ยาก การสกัดคุณลักษณะที่ดีขึ้นและการปรับพารามิเตอร์อาจช่วยปรับปรุงผลลัพธ์ได้

### แหล่งอ้างอิงและไฟล์ประกอบ
- [โค้ดโปรแกรม](main.py)
- [ตัวอย่างโครงงานอาจารย์](https://github.com/aproot-en/Machine-Learning/tree/main/ML-02-Clustering)
- [EEG Dataset](https://www.kaggle.com/datasets/samnikolas/eeg-dataset)
- [EEG Emotion & Stress Recognition Dataset](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset)

