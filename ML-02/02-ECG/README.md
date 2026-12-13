# ข้อ 2: ECG Clustering | Machine Learning ML-02

**การจัดกลุ่มข้อมูลคลื่นไฟฟ้าหัวใจ (Electrocardiogram)** ด้วย K-Means Clustering

## 1. บทนำและวัตถุประสงค์
ศึกษารูปแบบความคล้ายคลึงของข้อมูล ECG ด้วย Unsupervised Learning เปรียบเทียบ Scaling และจำนวนกลุ่ม k เพื่อดูว่ากลุ่มที่ค้นพบสอดคล้องกับป้ายกำกับที่มีอยู่มากน้อยเพียงใด

## 2. ชุดข้อมูล (Dataset Description)

| ข้อมูลที่ได้รับ | จำนวนแถวจริง | รูปแบบ | วิธีใช้ในโปรเจกต์ |
|---|---:|---|---|
| `ECGCvdata.csv` | 1,200 | คุณลักษณะ ECG และ `ECG_signal` | ใช้ทั้ง 1,200 แถว |
| `mitbih_train.csv` | 87,554 | 187 จุดสัญญาณ + 1 label | สุ่มแบบกำหนด seed ได้ 1,807 แถว |
| `mitbih_test.csv` | 21,892 | 187 จุดสัญญาณ + 1 label | เก็บไว้เป็นข้อมูลอ้างอิง ยังไม่ใช้ในการทดลองนี้ |
| `ptbdb_normal.csv` | 4,046 | 187 จุดสัญญาณ + 1 label | สุ่ม 1,000 แถว |
| `ptbdb_abnormal.csv` | 10,506 | 187 จุดสัญญาณ + 1 label | สุ่ม 1,000 แถว |

**เหตุผลที่สุ่มตัวอย่าง:** ชุด MIT-BIH/PTBDB มีขนาดใหญ่ จึงใช้ subset เพื่อให้สามารถทดลองและอัปโหลดขึ้น GitHub ได้สะดวก ทั้งนี้ผลคะแนนเป็นผลของ subset ไม่ใช่ข้อมูลเต็มทั้งหมด

**สำคัญ:** ชุดข้อมูล ECGCvdata, MIT-BIH และ PTBDB เป็นคนละชุดข้อมูล จึงแยกการวิเคราะห์ ไม่รวมแถวเข้าด้วยกันโดยไม่มีข้อมูลอ้างอิงร่วมกัน

## 3. Data Preprocessing
1. อ่าน CSV โดย MIT-BIH และ PTBDB ไม่มีแถว Header; คอลัมน์สุดท้ายเป็น Label
2. ECGCvdata ใช้คุณลักษณะเชิงตัวเลข ยกเว้น `RECORD` (รหัสข้อมูล) และ `ECG_signal` (Label)
3. แทนค่า Missing ด้วย Median ของคอลัมน์ และจัดการค่า Inf
4. ทดลอง Scaling 3 แบบ: StandardScaler, MinMaxScaler, RobustScaler
5. ใช้ Label เพื่อประเมินหลังจัดกลุ่มเท่านั้น **ไม่ใส่เป็น Input ของ K-Means**

## 4. K-Means Clustering และ Fine-tuning
- อัลกอริทึม: `KMeans(n_clusters=k, random_state=42, n_init=10)`
- ทดลอง k=2, 3, 4, 5 กับ Scaler ทั้ง 3 แบบ
- Evaluation: Silhouette Score (สูงดีกว่า), Davies-Bouldin Index (ต่ำดีกว่า), Adjusted Rand Index (ARI) เทียบ Label จริง
- PCA 2D ใช้เพื่อแสดงภาพ ไม่ได้ใช้เป็น Input ของการจัดกลุ่ม

## 5. ผลการทดลอง (Results)

| Dataset | จำนวนที่ทดลอง | Scaler ที่ Silhouette สูงสุด | k | Silhouette | Davies-Bouldin | ARI |
|---|---:|---|---:|---:|---:|---:|
| ECGCvdata | 1,200 | Robust | 2 | 0.6054 | 0.5238 | 0.0667 |
| mitbih | 1,807 | Robust | 2 | 0.3824 | 1.1418 | 0.0014 |
| ptbdb | 2,000 | Robust | 2 | 0.3599 | 1.3377 | 0.0132 |

### 5.1 ECGCvdata: Fine-tuning และ PCA
![ECGCvdata tuning](figures/ECGCvdata_tuning_3panels.png)
![ECGCvdata PCA](figures/ECGCvdata_pca_2panels.png)

### 5.2 MIT-BIH: Fine-tuning และ PCA
![MIT-BIH tuning](figures/mitbih_tuning_3panels.png)
![MIT-BIH PCA](figures/mitbih_pca_2panels.png)

### 5.3 PTBDB: Fine-tuning และ PCA
![PTBDB tuning](figures/ptbdb_tuning_3panels.png)
![PTBDB PCA](figures/ptbdb_pca_2panels.png)

กราฟ Fine-tuning แต่ละภาพรวม **3 ช่อง** ได้แก่ Silhouette, Davies-Bouldin และ ARI; กราฟ PCA แต่ละภาพรวม **2 ช่อง** สำหรับ k=2 และ k=3

## 6. วิเคราะห์และอภิปรายผล
- ค่าที่ให้ Silhouette สูงสุดในตัวเลือกที่ทดลองเป็น RobustScaler และ k=2 ทั้งสามชุด แต่ **ไม่ได้หมายความว่าจัดประเภทหัวใจได้ถูกต้อง**
- ARI เป็นตัวชี้วัดความสอดคล้องกับ Label หากต่ำ แสดงว่ากลุ่มที่พบไม่สอดคล้องกับกลุ่มคำตอบจริงมากนัก
- ค่า Silhouette ของ Dataset ต่างกันเปรียบเทียบตรง ๆ ไม่ได้ เพราะ Features และการสุ่มตัวอย่างต่างกัน
- ข้อมูล PTBDB ถูกสุ่มให้สมดุลระหว่าง Normal/Abnormal เพื่อการทดลอง จึงไม่สะท้อนสัดส่วนโรคจริง
- การจัดกลุ่ม ECG ไม่ใช่การวินิจฉัยโรคหัวใจ

## 7. Flowchart
เริ่มต้น → โหลด Dataset → แยก Features/Labels → Data Cleaning → Scaling → K-Means หลายค่า k → Evaluation → PCA → บันทึกกราฟและ CSV → สิ้นสุด

## 8. วิธีรันใน VS Code
1. แตก ZIP แล้วเปิดโฟลเดอร์ `02-ECG` ใน VS Code
2. เปิด Terminal และพิมพ์:

```powershell
py -m pip install -r requirements.txt
py main.py
```

3. ดูกราฟใน `figures/` และผลประเมินใน `results/`

## 9. โครงสร้างไฟล์

```text
ML-02/
└── 02-ECG/
    ├── README.md
    ├── main.py
    ├── requirements.txt
    ├── รายงานผล_ECG.md
    ├── data/
    │   ├── ECGCvdata.csv
    │   ├── mitbih_sample.csv
    │   └── ptbdb_sample.csv
    ├── results/
    │   ├── ECGCvdata_evaluation.csv
    │   ├── mitbih_evaluation.csv
    │   └── ptbdb_evaluation.csv
    └── figures/
        ├── ECGCvdata_tuning_3panels.png
        ├── ECGCvdata_pca_2panels.png
        ├── mitbih_tuning_3panels.png
        ├── mitbih_pca_2panels.png
        ├── ptbdb_tuning_3panels.png
        └── ptbdb_pca_2panels.png
```

## 10. ข้อจำกัดและสรุป
ทดลอง Clustering บนข้อมูล ECG ทั้ง 3 รูปแบบสำเร็จ โดยใช้ subset สำหรับชุดขนาดใหญ่เพื่อให้ทดลองได้เร็วและตรวจสอบผลซ้ำได้ **ไม่ได้ใช้ข้อมูล MIT-BIH/PTBDB ทั้งหมด** และไม่ได้ใช้ `mitbih_test.csv` ในการทดลองครั้งนี้ การแปลผลต้องพิจารณาทั้งตัวชี้วัดภายในกลุ่มและ ARI เทียบ Label จริง

### แหล่งอ้างอิงและไฟล์ประกอบ
- [ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)
- [ECG of Cardiac Ailments Dataset](https://www.kaggle.com/datasets/akki2703/ecg-of-cardiac-ailments-dataset)
