# ML-03 Classification | EEG Stress (Decision Tree)

> ใบงาน ML-03 — จำแนกระดับความเครียด (`stress`) จากคุณลักษณะสัญญาณ EEG ด้วย `DecisionTreeClassifier` (Baseline + GridSearchCV Tuning) 

---

## วัตถุประสงค์

จำแนกระดับ `stress` (`0`, `1`, `2`) จากคุณลักษณะสัญญาณ EEG ด้วย Decision Tree ตามใบงานข้อ 1 พร้อมเปรียบเทียบผลระหว่างโมเดลตั้งต้น (Baseline) และโมเดลที่ปรับจูนพารามิเตอร์แล้ว (Tuned) โดยแยกชุดข้อมูลฝึกและทดสอบอย่างชัดเจน

---

## Dataset and Experiment Setup

| Setting | Value |
| --- | --- |
| Dataset | EEG Stress Dataset (`data_/eeg_dataset.csv` และ `data_/features_raw.csv`) |
| Summary dataset | `eeg_dataset.csv` — 2,000 แถว, 12 คอลัมน์, มีป้ายกำกับ `stress` สำหรับฝึกและทดสอบโมเดล |
| Raw channel file | `features_raw.csv` — 8,064 แถว, 32 ช่อง EEG (ตัดคอลัมน์ว่าง `Unnamed: 32` ออก; ใช้สำรวจสัญญาณ ไม่มี label และไม่มีคีย์เชื่อมกับไฟล์หลัก) |
| Features | `eeg_mean`, `eeg_std`, `eeg_max`, `eeg_min` |
| Excluded columns | `valence`, `arousal` (หลีกเลี่ยงการนำป้ายกำกับด้านอื่นมาปะปน) |
| Target | `stress` ระดับ `0`, `1`, `2` |
| Train / Test | Stratified split 80 / 20 (`random_state=42`), impute missing values จากชุดฝึก |
| Algorithm | `DecisionTreeClassifier`, `random_state=42` |
| Tuning | `GridSearchCV` (5-fold stratified CV) |
| Metrics | Accuracy, Precision, Recall, F1-score (macro), confusion matrix, feature importance |

---

## Project Structure

```text
ML-03-Classification/
├── README.md
├── requirements.txt
├── run_proj.py                 # รันขั้นตอนทั้งหมดของโปรเจกต์
├── load_data.py                # โหลดข้อมูล EEG และสรุปเบื้องต้น
├── preprocess.py               # ทำความสะอาดข้อมูล เลือก feature และแบ่ง train/test
├── decision_tree.py            # ฝึกและบันทึกโมเดล Baseline (dt_base.pkl)
├── fine_tune.py                # ปรับจูนพารามิเตอร์ด้วย GridSearchCV (dt_best.pkl)
├── plot_data.py                # สร้างกราฟ EDA และการกระจายข้อมูล
├── dt_test.py                  # ประเมินผล เปรียบเทียบโมเดล และสร้างกราฟสรุป
├── data_/                      # ไฟล์ข้อมูลต้นฉบับ (.csv)
├── model/                      # โมเดลที่บันทึกไว้ (.pkl)
├── result_csv/                 # ตารางเมตริก รายงานผล และผลการจูน (.csv)
└── result_plot/                # กราฟและภาพประกอบ (.png)

## ขั้นตอนการทำงาน / Flowchart
```text
Start
  ↓
Load labeled EEG dataset + raw EEG channels
  ↓
EDA: summary + class distribution + channel means
  ↓
Select EEG features and stress label
  ↓
Stratified split: train 80% / test 20% (random_state=42)
  ↓
Impute missing values from training set
  ↓
Train baseline Decision Tree
  ↓
GridSearchCV (5-fold) on training set
  ↓
Evaluate baseline and tuned model on held-out test set
  ↓
Save metrics, confusion matrices, feature importance, models
  ↓
End
```

### Classification Performance

| Model | Accuracy | Precision | Recall | F1 (macro) | Depth | Leaves |
|---|---:|---:|---:|---:|---:|---:|
| Decision Tree, baseline | 0.754 | 0.755 | 0.754 | 0.754 | 35 | 4,648 |
| Decision Tree, tuned | **0.796** | **0.797** | **0.796** | **0.795** | **15** | **694** |

| Class (tuned) | Precision | Recall | F1 |
|---|---:|---:|---:|
| Low | 0.785 | 0.878 | 0.829 |
| Medium | 0.718 | 0.671 | 0.693 |
| High | 0.887 | 0.839 | 0.862 |

**Summary:** The tuned Decision Tree reaches 79.6% accuracy, 4.3% higher than the baseline, with a tree that is 7 times smaller. The baseline overfits (train accuracy = 1.000, test = 0.754).

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/06_best_confusion_matrix.png" alt="Confusion matrix of the tuned model"></td>
    <td align="center" width="50%"><img src="result_plot/06_feature_importance.png" alt="Feature importance of the tuned model"></td>
  </tr>
  <tr>
    <td align="center"><b>Confusion matrix (tuned)</b><br/>Most errors are between neighbor classes. Low and High are almost never mixed up (42 of 6,834).</td>
    <td align="center"><b>Feature importance (tuned)</b><br/>Sub_metering_3 (water heater and air conditioner) is the most important feature (0.55), followed by Hour (0.11).</td>
  </tr>
</table>


## วิธีรัน (VS Code / Windows PowerShell)
เปิด Terminal ในโฟลเดอร์นี้:
```powershell
py -m pip install -r requirements.txt
py run_proj.py
```
หรือรันทีละขั้นตามชื่อไฟล์ (ขั้นที่ต้องใช้ไฟล์ก่อนหน้าจะสร้างข้อมูล train/test ใหม่โดยอัตโนมัติ)

## Evaluation
เปรียบเทียบ baseline กับ tuned โดย Accuracy, Precision, Recall, F1-score (macro) และ Confusion Matrix ผลจริงถูกบันทึกใน `result_csv/06_model_comparison.csv` หลังรันโปรแกรม ไม่ใช้คะแนนของอาจารย์แทนผล EEG

## วิเคราะห์ผลและข้อจำกัด
การจำแนกระดับความเครียดจากค่า EEG สรุปเพียง 4 ตัวแปรอาจทำได้จำกัด ต้องพิจารณา F1-score ของแต่ละคลาสและ confusion matrix เพิ่มเติม ค่า `subject_id` ในไฟล์มีการใช้ซ้ำ และไม่ยืนยันว่าแถวของบุคคลเดียวกันมีความสัมพันธ์อย่างไร ดังนั้น random split อาจประเมินความสามารถกับบุคคลใหม่สูงเกินจริง ควรทดลอง GroupShuffleSplit ตาม subject_id เมื่อมีการยืนยันข้อมูลผู้เข้าร่วมที่ถูกต้อง ทั้งนี้ห้ามตีความผลเป็นการวินิจฉัยทางการแพทย์

## อ้างอิง
- ใบงาน ML-LAB-03 ข้อ EEG Classification (Decision Tree)
- ตัวอย่างโครงสร้างโปรเจกต์อาจารย์: https://github.com/aproot-en/Machine-Learning/tree/main/ML-03-Classification
- Visuals: กราฟสร้างจากข้อมูลจริงด้วย Matplotlib ไม่มีภาพสังเคราะห์
