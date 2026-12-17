# ข้อ 1: EEG Clustering ด้วย K-Means

> ใบงาน ML-02 | ใช้ Dataset ของนักศึกษาเอง | Python / VS Code

## 1. วัตถุประสงค์
ศึกษาการจัดกลุ่มข้อมูลคลื่นไฟฟ้าสมอง (EEG) แบบ Unsupervised Learning เปรียบเทียบ **k=2 และ k=3** โดยแสดง PCA Visualization แบบ **4 ช่องในภาพเดียว** เพื่อให้เห็นความแตกต่างบนพิกัดเดียวกัน และศึกษา Fine-tuning ของ Scaler และจำนวน Cluster

## 2. Dataset
| Dataset | ข้อมูลที่ใช้ | Label | หมายเหตุ |
|---|---|---|---|
| `eeg_dataset.csv` | `eeg_mean`, `eeg_std`, `eeg_max`, `eeg_min` | `stress` (ถ้ามี) | Label ใช้เฉพาะ Evaluation ไม่ใช้เป็น Feature |
| `features_raw.csv` | สัญญาณ EEG หลายช่อง | ไม่มี | สร้าง Feature จากหน้าต่าง 128 แถวต่อช่วง |

> **สำคัญ:** ข้อมูล EEG stress ไม่ใช่ข้อมูล seizure/non-seizure จึงไม่ควรตีความ ARI หรือ Purity เป็นผลตรวจโรคลมชัก และจำนวน 128 แถวไม่ได้ยืนยันระยะเวลาเป็นวินาที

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

## 7. วิธีรันใน VS Code
1. วาง `features_raw.csv` และ `eeg_dataset.csv` ในโฟลเดอร์ `data/`
2. เปิด Terminal ที่ `01-EEG` แล้วรัน:

```bash
python -m pip install -r requirements.txt
python main.py
```

โปรแกรมสร้างรูป `figures/eeg_pca_comparison_4panels.png`, `figures/eeg_tuning_6panels.png` และตารางใน `results/` ให้โดยอัตโนมัติ

## 8. Flowchart
```text
Start
  ↓
Load EEG CSVs
  ↓
Clean / Select Features / Window Feature Extraction
  ↓
Scaling (Standard / MinMax / Robust)
  ↓
K-Means k=2..6 → Evaluation → CSV results
  ↓
PCA (StandardScaler) → compare k=2 vs k=3
  ↓
Save 4-panel and tuning figures
  ↓
End
```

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
