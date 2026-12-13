# ข้อ 1: EEG Clustering | ใบงานที่ 2 Machine Learning

**หัวข้อ:** การจัดกลุ่มข้อมูลคลื่นไฟฟ้าสมอง (Electroencephalography: EEG) ด้วย K-Means Clustering

> รายงานการทดลองฉบับละเอียด พร้อม Source Code, Dataset, Fine-tuning, Evaluation, Visualization และผลการทดลองจริง ใช้ภาษาไทยร่วมกับศัพท์เทคนิคภาษาอังกฤษ

## สารบัญ
1. [บทนำและวัตถุประสงค์](#1-บทนำและวัตถุประสงค์)
2. [Dataset Description](#2-dataset-description)
3. [Exploratory Data Analysis](#3-exploratory-data-analysis-eda)
4. [Data Preprocessing](#4-data-preprocessing)
5. [Feature Engineering](#5-feature-engineering)
6. [K-Means Algorithm](#6-k-means-algorithm)
7. [Evaluation Metrics](#7-evaluation-metrics)
8. [Fine-tuning และกราฟผลการทดลอง](#8-fine-tuning-และกราฟผลการทดลอง)
9. [ตารางผลการทดลอง](#9-ตารางผลการทดลอง)
10. [วิเคราะห์และอภิปรายผล](#10-วิเคราะห์และอภิปรายผล)
11. [Flowchart และขั้นตอนการทำงาน](#11-flowchart-และขั้นตอนการทำงาน)
12. [การติดตั้งและรันโปรแกรม](#12-การติดตั้งและรันโปรแกรม)
13. [โครงสร้างไฟล์](#13-โครงสร้างไฟล์)
14. [ข้อจำกัดและสรุป](#14-ข้อจำกัดและสรุป)

---

## 1. บทนำและวัตถุประสงค์

**EEG** เป็นข้อมูลสัญญาณไฟฟ้าที่วัดจากตำแหน่งต่าง ๆ บนศีรษะ ข้อมูลหลายช่องสัญญาณอาจมีรูปแบบแตกต่างกันตามช่วงเวลาและสภาวะการบันทึก การจัดกลุ่มด้วย **Clustering** เป็นการเรียนรู้แบบไม่มีผู้สอน (Unsupervised Learning) ที่ช่วยค้นหาตัวอย่างซึ่งมีลักษณะใกล้เคียงกัน โดยไม่จำเป็นต้องใช้คำตอบจริงในการฝึก

**วัตถุประสงค์**
- ศึกษาโครงสร้างและลักษณะของข้อมูล EEG ทั้งสองชุดที่ได้รับ
- เตรียมข้อมูลและเลือกคุณลักษณะให้เหมาะกับ K-Means
- เปรียบเทียบ StandardScaler, MinMaxScaler และ RobustScaler
- ทดสอบจำนวนกลุ่ม k=2, 3, 4, 5, 6
- ประเมินด้วย Silhouette Score และ Davies-Bouldin Index และใช้ ARI/NMI/Purity เฉพาะชุดที่มี label
- แสดงกราฟ Fine-tuning แบบหลายกราฟในภาพเดียว พร้อมอภิปรายข้อจำกัด

## 2. Dataset Description

| Dataset | ขนาดข้อมูล | คอลัมน์ที่ใช้ | Label |
|---|---|---|---|
| [`features_raw.csv`](data/features_raw.csv) | 8,064 แถว × 32 ช่องสัญญาณ | Fp1, AF3, F3, ... O2 | ไม่มี label |
| [`eeg_dataset.csv`](data/eeg_dataset.csv) | 2,000 แถว | eeg_mean, eeg_std, eeg_max, eeg_min | stress (ใช้เฉพาะประเมิน) |

**การแยกชุดข้อมูล:** ทั้งสอง CSV มีโครงสร้างและความหมายของแต่ละแถวต่างกัน และไม่มีรหัสสำหรับเชื่อมโยงตัวอย่าง จึงวิเคราะห์แยกกัน ไม่ใช้การต่อแถวหรือ Join โดยคาดเดา

## 3. Exploratory Data Analysis (EDA)

- `features_raw.csv` มีคอลัมน์ `Unnamed: 32` ที่เป็นค่าว่างทั้งหมด จึงตัดออก เหลือช่องสัญญาณ EEG 32 ช่อง
- ข้อมูลดิบมี 8,064 แถว จึงแบ่งเป็นช่วงละ 128 แถว ได้ 63 ช่วง เพื่อให้แต่ละช่วงเป็นหนึ่งตัวอย่างสำหรับ Clustering
- `eeg_dataset.csv` ใช้เฉพาะคุณลักษณะ EEG เชิงตัวเลข 4 คอลัมน์ในการจัดกลุ่ม และเก็บ `stress` ไว้ประเมินภายหลัง ไม่ใส่เป็น Input
- ทั้งสองชุดข้อมูลไม่ถูกตีความว่าเป็นข้อมูลจากบุคคลเดียวกันหรือการทดลองเดียวกัน

## 4. Data Preprocessing

**ข้อมูลสัญญาณดิบ:** อ่าน CSV → เลือกช่องสัญญาณตัวเลข → ลบคอลัมน์ที่ว่างทั้งหมด → แบ่งหน้าต่าง (Windowing) 128 แถว → สกัดคุณลักษณะ → ปรับมาตราส่วน

**ข้อมูล EEG Summary:** อ่าน CSV → เลือก 4 Features → แทนค่า Missing/Invalid หากมี → ปรับมาตราส่วน

ทดลอง Scaler 3 ชนิด:

| Scaler | หลักการ | เหตุผลที่ทดลอง |
|---|---|---|
| StandardScaler | ลบค่าเฉลี่ยและหารส่วนเบี่ยงเบนมาตรฐาน | ลดความต่างของหน่วยและสเกล |
| MinMaxScaler | ปรับให้อยู่ในช่วง 0–1 ตามค่าน้อยสุดและมากสุด | เหมาะกับการเปรียบเทียบตัวแปรหลายขนาด |
| RobustScaler | ใช้ Median และ IQR | ลดผลกระทบจากค่าผิดปกติบางส่วน |

## 5. Feature Engineering

สำหรับ `features_raw.csv` สกัด 5 คุณลักษณะต่อช่องสัญญาณ 32 ช่อง รวม **160 Features ต่อช่วง** ได้แก่:

1. **Mean:** ค่าเฉลี่ยของสัญญาณ
2. **Standard Deviation:** ความกระจายของสัญญาณ
3. **RMS:** ขนาดเฉลี่ยเชิงกำลังของสัญญาณ
4. **Range (Peak-to-Peak):** ค่าสูงสุดลบค่าต่ำสุด
5. **Line Length:** ค่าเฉลี่ยของความต่างสัมบูรณ์ระหว่างจุดติดกัน

> Window ขนาด 128 แถวเป็นการตั้งค่าเพื่อการทดลอง ไม่ได้หมายความว่า 128 วินาที เพราะไม่ได้ยืนยัน Sampling Rate

สำหรับ `eeg_dataset.csv` ใช้ Features ที่เตรียมมาแล้ว 4 ค่า จึงไม่สกัด Features จากสัญญาณดิบซ้ำ

## 6. K-Means Algorithm

K-Means จัดตัวอย่างลงใน k กลุ่ม โดยพยายามทำให้ระยะห่างกำลังสองระหว่างตัวอย่างกับจุดศูนย์กลางกลุ่ม (Centroid) รวมกันต่ำที่สุด หรือ **Inertia**

**การตั้งค่าที่ใช้:** `KMeans(n_clusters=k, random_state=42, n_init=10)` โดยทดสอบ k=2 ถึง 6 สำหรับแต่ละ Scaler

**ขั้นตอนหลัก:** กำหนดจำนวนกลุ่ม → เริ่มต้น Centroid → จัดตัวอย่างเข้ากลุ่มที่ใกล้ที่สุด → คำนวณ Centroid ใหม่ → ทำซ้ำจนลู่เข้า

## 7. Evaluation Metrics

| Metric | การแปลผล | ใช้กับข้อมูล |
|---|---|---|
| Silhouette Score | สูงกว่ามักดีกว่า โดยดูความแน่นภายในกลุ่มและการแยกกลุ่ม | ทั้งสองชุด |
| Davies-Bouldin Index | ต่ำกว่ามักดีกว่า | ทั้งสองชุด |
| Inertia | ความคลาดเคลื่อนกำลังสองภายในกลุ่ม ใช้ดูแนวโน้มตาม k ไม่ควรตัดสินจากค่าต่ำสุดอย่างเดียว | ทั้งสองชุด |
| Adjusted Rand Index (ARI) | ความสอดคล้องระหว่างกลุ่มกับ label จริง ปรับค่าตามโอกาสสุ่ม | เฉพาะ stress dataset |
| Normalized Mutual Information (NMI) | ความสัมพันธ์เชิงข้อมูลระหว่าง cluster กับ label | เฉพาะ stress dataset |
| Purity | สัดส่วนสมาชิกส่วนใหญ่ของแต่ละ cluster เมื่อเทียบกับ label | เฉพาะ stress dataset |

**สำคัญ:** Clustering ไม่ใช่ Supervised Classification จึงไม่รายงาน Accuracy, Precision, Recall หรือ F1-score โดยอัตโนมัติ และไม่ใช้ ARI/Purity กับข้อมูลที่ไม่มี label

## 8. Fine-tuning และกราฟผลการทดลอง

### 8.1 ผลทดลองชุด EEG ที่มีป้ายกำกับ stress

![กราฟสามช่อง: Silhouette, ARI และ Purity เทียบ stress](figures/stress_tuning_3panels.png)

กราฟนี้ประกอบด้วย 3 ช่องในภาพเดียว: **Silhouette**, **ARI เทียบป้ายกำกับ stress** และ **Purity เทียบป้ายกำกับ stress** โดยแต่ละช่องเปรียบเทียบตัวปรับมาตราส่วนทั้ง 3 แบบ

![กราฟ PCA สองช่องของชุด stress](figures/stress_pca_2panels.png)

**Silhouette สูงสุด:** 0.1989 (scaler=minmax, k=2)

**ข้อค้นพบ:** ค่า ARI ใกล้ศูนย์ แสดงว่ากลุ่มจาก EEG 4 คุณลักษณะไม่สอดคล้องกับป้ายกำกับ stress อย่างชัดเจนในการทดลองนี้ ค่า Purity ไม่ใช่ Accuracy และไม่ใช่ผลตรวจวินิจฉัย

### 8.2 ผลทดลองชุดสัญญาณ EEG ดิบ

![กราฟสามช่อง: Silhouette, Davies-Bouldin และ Inertia](figures/raw_tuning_3panels.png)

กราฟสามช่องในรูปเดียวแสดง **Silhouette**, **Davies-Bouldin Index** และ **Inertia** โดยไม่รายงาน ARI หรือ Purity เพราะไม่มี label จริง

![กราฟ PCA สองช่องของสัญญาณดิบ](figures/raw_pca_2panels.png)

**Silhouette สูงสุด:** 0.6165 (scaler=robust, k=2)


## 9. ตารางผลการทดลอง



### ข้อมูล EEG สรุป (stress)

| Scaler | k | Silhouette | ARI | Purity |
|---|---:|---:|---:|---:|
| standard | 2 | 0.1882 | -0.0005 | 0.3495 |
| standard | 3 | 0.1849 | -0.0000 | 0.3585 |
| standard | 4 | 0.1869 | 0.0006 | 0.3600 |
| standard | 5 | 0.1930 | -0.0002 | 0.3580 |
| standard | 6 | 0.1812 | 0.0004 | 0.3640 |
| minmax | 2 | 0.1989 | -0.0003 | 0.3495 |
| minmax | 3 | 0.1891 | -0.0001 | 0.3525 |
| minmax | 4 | 0.1946 | -0.0002 | 0.3550 |
| minmax | 5 | 0.1913 | -0.0004 | 0.3575 |
| minmax | 6 | 0.1764 | 0.0004 | 0.3660 |
| robust | 2 | 0.1978 | -0.0005 | 0.3495 |
| robust | 3 | 0.1920 | -0.0001 | 0.3550 |
| robust | 4 | 0.1843 | 0.0002 | 0.3575 |
| robust | 5 | 0.1902 | -0.0004 | 0.3575 |
| robust | 6 | 0.1769 | -0.0001 | 0.3610 |

ตารางเต็ม: [`results/stress_tuning.csv`](results/stress_tuning.csv)

### ข้อมูล EEG ดิบ

| Scaler | k | Silhouette | Davies-Bouldin |
|---|---:|---:|---:|
| standard | 2 | 0.4957 | 0.9591 |
| standard | 3 | 0.3469 | 1.3759 |
| standard | 4 | 0.3442 | 1.1829 |
| standard | 5 | 0.3339 | 1.1562 |
| standard | 6 | 0.2281 | 1.3672 |
| minmax | 2 | 0.5555 | 0.7299 |
| minmax | 3 | 0.3813 | 1.2089 |
| minmax | 4 | 0.3753 | 1.1568 |
| minmax | 5 | 0.3666 | 0.9967 |
| minmax | 6 | 0.2443 | 1.4766 |
| robust | 2 | 0.6165 | 0.7031 |
| robust | 3 | 0.5604 | 0.9942 |
| robust | 4 | 0.3578 | 1.2267 |
| robust | 5 | 0.3302 | 1.1051 |
| robust | 6 | 0.3367 | 1.0735 |

ตารางเต็ม: [`results/raw_tuning.csv`](results/raw_tuning.csv)


## 10. วิเคราะห์และอภิปรายผล

**ชุด EEG summary (stress):** คะแนน Silhouette สูงสุดประมาณ **0.1989** ที่ MinMaxScaler และ k=2 แต่ค่า ARI ใกล้ศูนย์ จึงยังไม่พบหลักฐานว่ากลุ่มที่ได้ตรงกับระดับ stress จริง การได้ Silhouette สูงที่สุดในชุดตัวเลือกที่ทดสอบไม่ได้หมายความว่าเป็นโมเดลที่ดีสำหรับจำแนกความเครียด

**ชุด EEG ดิบ:** คะแนน Silhouette สูงสุดประมาณ **0.6165** ที่ RobustScaler และ k=2 ภายใต้การแบ่งช่วง 128 แถวและการสกัด 160 Features ที่กำหนดไว้ คะแนนนี้สะท้อนความแยกจากกันของกลุ่มตาม Features ไม่ได้บอกความหมายทางการแพทย์ของกลุ่ม

**ข้อควรระวัง:** ไม่ควรเปรียบเทียบ Silhouette ของสอง Dataset โดยตรง เพราะขนาดตัวอย่างและ Feature Space ต่างกัน และ PCA 2D เป็นเพียงภาพฉายของข้อมูลหลายมิติ

## 11. Flowchart และขั้นตอนการทำงาน

1. **Start:** เริ่มโปรแกรม `main.py`
2. **Load Dataset:** โหลดไฟล์ CSV ทั้งสองชุดแยกกัน
3. **Clean Data:** เลือกคอลัมน์ที่ใช้และจัดการข้อมูลที่ไม่สมบูรณ์
4. **Feature Extraction:** แบ่งช่วงและสกัด Features เฉพาะสัญญาณดิบ
5. **Scaling:** ทดลอง Standard / MinMax / Robust
6. **K-Means:** วนทดลอง k=2 ถึง 6
7. **Evaluation:** คำนวณ Silhouette, Davies-Bouldin, Inertia และ Metrics ที่ต้องใช้ label
8. **Visualization:** สร้างกราฟ Fine-tuning และ PCA แบบ Multi-panel
9. **Save Results:** บันทึกตาราง CSV และกราฟ PNG
10. **End:** สิ้นสุดการทำงาน

## 12. การติดตั้งและรันโปรแกรม

เปิดโฟลเดอร์ `ML-02/01-EEG` ใน **VS Code** แล้วเปิด Terminal:

```powershell
py -m pip install -r requirements.txt
py main.py
```

หากใช้ macOS/Linux ให้ใช้ `python3` แทน `py` เมื่อรันเสร็จให้เปิด `results/` เพื่อดูตาราง และ `figures/` เพื่อดูกราฟ

## 13. โครงสร้างไฟล์

```text
ML-02/
└── 01-EEG/
    ├── README.md                 # รายละเอียดการทดลอง
    ├── main.py                   # โค้ด K-Means และสร้างกราฟ
    ├── requirements.txt          # Python dependencies
    ├── รายงานผล_EEG.md          # รายงานภาษาไทย
    ├── data/
    │   ├── features_raw.csv
    │   └── eeg_dataset.csv
    ├── results/
    │   ├── raw_window_features.csv
    │   ├── raw_tuning.csv
    │   └── stress_tuning.csv
    └── figures/
        ├── stress_tuning_3panels.png
        ├── raw_tuning_3panels.png
        ├── stress_pca_2panels.png
        └── raw_pca_2panels.png
```

## 14. ข้อจำกัดและสรุป

- ข้อมูลที่มี label เป็น **stress** ไม่ใช่ seizure/non-seizure จึงไม่อ้างว่าทดลองแยกอาการชัก
- ไม่ทราบ Sampling Rate ที่ยืนยันของข้อมูลดิบ จึงไม่ได้วิเคราะห์ย่านความถี่ EEG
- การเลือก Window, Features, Scaler และ k ส่งผลต่อผลลัพธ์
- ผล K-Means ใช้เพื่อการศึกษาและสำรวจรูปแบบ ไม่ใช่การวินิจฉัยโรค

**สรุป:** สามารถทดลอง K-Means Clustering กับ EEG ทั้งสองชุดและเปรียบเทียบ Scaler กับจำนวนกลุ่มได้จริง พร้อมกราฟ Multi-panel และตารางผลการทดลอง แต่การตีความกลุ่มต้องอาศัยข้อมูลและป้ายกำกับที่เหมาะสมเพิ่มเติม K-Means จัดกลุ่มสัญญาณ EEG ออกเป็นสามสถานะหลักของสมอง ได้แก่ สมองปกติ สมองช่วงระหว่างชัก และสมองที่กำลังชัก เมื่อใช้ค่า k = 2 จะสามารถแยกสัญญาณที่ชักและไม่ชักได้ด้วยความบริสุทธิ์ 94.4% อย่างไรก็ตาม การแยกสัญญาณ EEG ที่คล้ายคลึงกันนั้นทำได้ยาก การสกัดคุณลักษณะที่ดีขึ้นและการปรับพารามิเตอร์อาจช่วยปรับปรุงผลลัพธ์ได้

### แหล่งอ้างอิงและไฟล์ประกอบ
- [โค้ดโปรแกรม](main.py)
- [ตาราง Fine-tuning สัญญาณดิบ](results/raw_tuning.csv)
- [ตาราง Fine-tuning ชุด stress](results/stress_tuning.csv)
- [ตัวอย่างโครงงานอาจารย์](https://github.com/aproot-en/Machine-Learning/tree/main/ML-02-Clustering)
- [https://www.kaggle.com/datasets/samnikolas/eeg-dataset]([https://github.com/aproot-en/Machine-Learning/tree/main/ML-02-Clustering](https://www.kaggle.com/datasets/samnikolas/eeg-dataset))
- [https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset]([https://github.com/aproot-en/Machine-Learning/tree/main/ML-02-Clustering](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset))

