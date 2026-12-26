# ML-03 Classification | EEG Stress (Decision Tree)

> ใบงาน ML-03: จำแนกระดับความเครียด (`stress`) จากคุณลักษณะสัญญาณ EEG ด้วย `DecisionTreeClassifier` (Baseline + GridSearchCV Tuning)

---

## วัตถุประสงค์

จำแนกระดับ `stress` (`0`, `1`, `2`) จากคุณลักษณะสัญญาณ EEG ด้วย Decision Tree ตามใบงานข้อ 1 พร้อมเปรียบเทียบผลระหว่างโมเดลตั้งต้น (Baseline) และโมเดลที่ปรับจูนพารามิเตอร์แล้ว (Tuned) โดยแยกชุดข้อมูลฝึกและทดสอบอย่างชัดเจน

---

## ความสำคัญของ Classification

การจำแนกประเภทข้อมูล (Classification) เป็นกระบวนการเรียนรู้ของเครื่องที่ใช้ข้อมูลซึ่งมีป้ายกำกับ (Labeled Data) เพื่อสร้างแบบจำลองสำหรับทำนายประเภทของข้อมูลใหม่ สำหรับข้อมูล EEG สามารถนำคุณลักษณะของสัญญาณไฟฟ้าสมองมาวิเคราะห์และจำแนกระดับความเครียด เพื่อศึกษาความสัมพันธ์ระหว่างลักษณะสัญญาณกับสภาวะความเครียด

---

## Dataset and Experiment Setup

| Setting | Value |
| --- | --- |
| Dataset | EEG Stress Dataset ([eeg_dataset.csv](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset) และ [features_raw.csv](https://www.kaggle.com/datasets/samnikolas/eeg-dataset)) |
| Summary dataset | `eeg_dataset.csv`: 2,000 แถว, 12 คอลัมน์ มีป้ายกำกับ `stress` สำหรับฝึกและทดสอบโมเดล |
| Raw channel file | `features_raw.csv`: 8,064 แถว, 32 ช่อง EEG (ตัดคอลัมน์ว่าง `Unnamed: 32` ออก ใช้สำรวจสัญญาณ ไม่มี label และไม่มีคีย์เชื่อมกับไฟล์หลัก) |
| Features | `eeg_mean`, `eeg_std`, `eeg_max`, `eeg_min` |
| Excluded columns | `subject_id`, `session_id`, `age`, `gender`, `time_of_day`, `valence`, `arousal` ไม่ได้ใช้ฝึกโมเดล |
| Target | `stress` ระดับ `0`, `1`, `2` |
| Train / Test | Stratified split 80 / 20 (1,600 / 400 แถว, `random_state=42`), impute missing values จากชุดฝึก |
| Algorithm | `DecisionTreeClassifier`, `random_state=42` |
| Tuning | `GridSearchCV` (5-fold stratified CV, 80 parameter combinations) |
| Metrics | Accuracy, Precision, Recall, F1-score (macro), confusion matrix, feature importance |

**หมายเหตุ:** ไฟล์ `features_raw.csv` ไม่มีป้ายกำกับ `stress` และไม่มีข้อมูลเชื่อมโยงกับไฟล์หลัก จึงใช้เฉพาะการสำรวจสัญญาณ ไม่ได้สร้างป้ายกำกับสมมติหรือรวมแถวจากสองไฟล์เพื่อฝึกโมเดล

---

## Project Structure

```text
ML-03-Classification/
├── README.md
├── requirements.txt
├── run_proj.py          # รันขั้นตอนทั้งหมดของโปรเจกต์
├── load_data.py         # โหลดข้อมูล EEG และสรุปเบื้องต้น
├── preprocess.py        # ทำความสะอาดข้อมูล เลือก feature และแบ่ง train/test
├── decision_tree.py     # ฝึกและบันทึกโมเดล Baseline (dt_base.pkl)
├── fine_tune.py         # ปรับจูนพารามิเตอร์ด้วย GridSearchCV (dt_best.pkl)
├── plot_data.py         # สร้างกราฟ EDA และการกระจายข้อมูล
├── dt_test.py           # ประเมินผล เปรียบเทียบโมเดล และสร้างกราฟสรุป
├── data_/               # ไฟล์ข้อมูลต้นฉบับ (.csv)
├── model/               # โมเดลที่บันทึกไว้ (.pkl)
├── result_csv/          # ตารางเมตริก รายงานผล และผลการจูน (.csv)
└── result_plot/         # กราฟและภาพประกอบ (.png)
```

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

---

## ผลลัพธ์ที่คาดว่าจะได้รับ

คาดว่าจะได้แบบจำลอง Decision Tree ที่สามารถจำแนกข้อมูล EEG ออกเป็น 3 คลาส (Class 0, 1 และ 2) พร้อมผลการประเมินประสิทธิภาพด้วย Accuracy, Precision, Recall, F1-score และ Confusion Matrix เพื่อวิเคราะห์ความสามารถในการจำแนกและข้อจำกัดของแบบจำลอง


## Classification Performance

| Model | Accuracy | Precision | Recall | F1 (macro) | Depth | Leaves |
|---|---:|---:|---:|---:|---:|---:|
| Decision Tree, baseline | **0.3650** | **0.3652** | **0.3653** | **0.3648** | 38 | 665 |
| Decision Tree, tuned | 0.3625 | 0.2331 | 0.3475 | 0.2293 | 3 | 7 |

### ผลการจำแนกแต่ละคลาส (Tuned)

| Class (`stress`) | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| 0 | 0.0000 | 0.0000 | 0.0000 | 129 |
| 1 | 0.3333 | 0.1069 | 0.1618 | 131 |
| 2 | 0.3659 | 0.9357 | 0.5261 | 140 |

**Summary:** โมเดล Tuned มี Accuracy **36.25%** ต่ำกว่า Baseline ที่ **36.50%** อยู่ **0.25 จุดเปอร์เซ็นต์** แม้ความลึกของต้นไม้ลดจาก 38 เหลือ 3 และจำนวนใบลดจาก 665 เหลือ 7 แต่ F1 (macro) ลดลงจาก 0.3648 เป็น 0.2293 โดย Tuned ทำนายคลาส 2 เป็นส่วนใหญ่และไม่ทำนายคลาส 0 เลยในชุดทดสอบ แสดงว่าการปรับจูนครั้งนี้ไม่ได้ช่วยเพิ่มประสิทธิภาพ

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/06_best_confusion_matrix.png" alt="Confusion matrix of the tuned EEG model"></td>
    <td align="center" width="50%"><img src="result_plot/06_feature_importance.png" alt="EEG feature importance of the tuned model"></td>
  </tr>
  <tr>
    <td align="center"><b>Confusion matrix (tuned)</b><br/>โมเดลทำนายคลาส 2 จำนวนมาก (358 จาก 400 ตัวอย่าง) และไม่ทำนายคลาส 0 เลย</td>
    <td align="center"><b>Feature importance (tuned)</b><br/><code>eeg_mean</code> มีความสำคัญสูงสุดประมาณ 0.35 รองลงมาคือ <code>eeg_min</code> ประมาณ 0.26 และ <code>eeg_std</code> ประมาณ 0.24</td>
  </tr>
</table>

---

## Fine-Tuning Decision Tree Parameters

| Parameter | Values tested | Effect on result |
|---|---|---|
| `max_depth` | 3, 5, 8, 12, None | ความลึก 3 ให้ผล CV ดีที่สุดในชุดที่ทดลอง (0.355); ต้นไม้ที่ลึกขึ้นไม่ได้เพิ่มคะแนน CV สูงสุด |
| `min_samples_leaf` | 1, 5, 10, 20 | ค่าที่ดีที่สุดคือ 1; การเพิ่มค่ามากขึ้นไม่ได้ทำให้ผล CV สูงสุดดีขึ้น |
| `min_samples_split` | 2, 10 | ค่า 10 ดีที่สุด โดยผลต่างคะแนน CV ค่อนข้างน้อย |
| `criterion` | gini, entropy | `entropy` ให้ผล CV สูงสุดในชุดที่ทดลอง |

**Best parameters:** `criterion='entropy'`, `max_depth=3`, `min_samples_leaf=1`, `min_samples_split=10` (**CV accuracy = 0.355 หรือ 35.50%**)

**Conclusion:** การจำกัดความลึกช่วยลดขนาดโมเดล แต่ผลบนชุดทดสอบไม่ได้ดีขึ้น โมเดลที่ปรับจูนมีแนวโน้มทำนายคลาส 2 มากเกินไป จึงควรพิจารณา Precision, Recall และ F1-score รายคลาสร่วมกับ Accuracy ไม่ควรดู Accuracy เพียงอย่างเดียว

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/06_base_confusion_matrix.png" alt="Baseline confusion matrix"></td>
    <td align="center" width="50%"><img src="result_plot/06_best_confusion_matrix.png" alt="Tuned confusion matrix"></td>
  </tr>
  <tr>
    <td align="center"><b>Baseline</b><br/>มีการทำนายครบทั้ง 3 คลาส แต่ยังจำแนกผิดจำนวนมาก</td>
    <td align="center"><b>Tuned</b><br/>Treeเล็กลง แต่การทำนายเอนเอียงไปที่คลาส 2</td>
  </tr>
</table>

---

## Tech Stack

| Technology | Description |
|---|---|
| Python | ภาษาที่ใช้พัฒนาโปรแกรม |
| Pandas | โหลดและจัดการข้อมูล EEG |
| NumPy | คำนวณข้อมูลเชิงตัวเลข |
| Scikit-learn | สร้าง Decision Tree และ GridSearchCV |
| Matplotlib | สร้างกราฟแสดงผลการทดลอง |
| Joblib | บันทึกและโหลดโมเดล |
| GitHub | จัดเก็บ Source Code และผลการทดลอง |


## วิธีรัน (VS Code / Windows PowerShell)

เปิด Terminal ในโฟลเดอร์ที่มี `requirements.txt` แล้วรัน:

```powershell
py -m pip install -r requirements.txt
py run_proj.py
```

หรือรันทีละขั้นตามชื่อไฟล์ ผลลัพธ์จะถูกบันทึกใน `result_csv/`, `result_plot/` และ `model/`

## Evaluation

เปรียบเทียบ Baseline กับ Tuned โดย Accuracy, Precision, Recall, F1-score (macro) และ Confusion Matrix ผลจริงถูกบันทึกใน `result_csv/06_model_comparison.csv` หลังรันโปรแกรม ไม่ใช้คะแนนของอาจารย์แทนผล EEG

## วิเคราะห์ผลและข้อจำกัด

การจำแนกระดับความเครียดจากค่า EEG ที่สรุปเพียง 4 ตัวแปรอาจทำได้จำกัด ต้องพิจารณา F1-score ของแต่ละคลาสและ Confusion Matrix เพิ่มเติม ค่า `subject_id` ในไฟล์มีการใช้ซ้ำ และยังไม่ยืนยันว่าแถวของบุคคลเดียวกันมีความสัมพันธ์อย่างไร ดังนั้น Random Split อาจประเมินความสามารถกับบุคคลใหม่สูงเกินจริง ควรทดลอง `GroupShuffleSplit` ตาม `subject_id` เมื่อมีการยืนยันข้อมูลผู้เข้าร่วมที่ถูกต้อง 
ชุดข้อมูลนี้เป็นการจำแนกระดับความเครียดออกเป็น 3 คลาส (Class 0, 1, 2).
* หากทำนายแบบสุ่มดวง 100% จากชุดข้อมูลมีการจำแนกออกเป็น 3 คลาส (Class 0, 1 และ 2) หากสุ่มทำนายแต่ละคลาสด้วยโอกาสเท่ากัน จะมีค่าความแม่นยำคาดหมายประมาณ 33.33% ขณะที่โมเดล Baseline มี Accuracy เท่ากับ 36.50% ซึ่งสูงกว่าการสุ่มแบบดังกล่าวเพียง 3.17 จุดเปอร์เซ็นต์ แสดงว่าโมเดลยังมีประสิทธิภาพในการจำแนกค่อนข้างจำกัด
* สัญญาณไฟฟ้าสมอง (EEG) มีความซับซ้อนสูงมาก การสรุปข้อมูลเหลือเพียง 4 ค่าสถิติพื้นฐาน (`eeg_mean`, `eeg_std`, `eeg_max`, `eeg_min`) ทำให้โมเดลมีสารสนเทศไม่เพียงพอต่อการแยกแยะความแตกต่างระหว่างคลาสได้อย่างมีประสิทธิภาพ

ในการทดลองนี้ กำหนดตัวแปรเป้าหมายเป็น stress ซึ่งประกอบด้วย 3 คลาส ได้แก่ Class 0, Class 1 และ Class 2 ตามป้ายกำกับที่ปรากฏใน Dataset

## อ้างอิง

- ใบงาน ML-LAB-03 ข้อ EEG Classification (Decision Tree)
- ตัวอย่างโครงสร้างโปรเจกต์อาจารย์: https://github.com/aproot-en/Machine-Learning/tree/main/ML-03-Classification
- Visuals: กราฟสร้างจากข้อมูลจริงด้วย Matplotlib ไม่มีภาพสังเคราะห์

[1] Rauf, U., Zahid, A., Qadeer, A., et al. (2026).
EEG-based stress classification using time-domain features
and segmentation techniques.
Scientific Reports, 16, Article 16568.

[2] Hemakom, A., Atiwiwat, D., & Israsena, P. (2023).
ECG and EEG based detection and multilevel classification
of stress using machine learning for specified genders:
A preliminary study.
PLOS ONE, 18(9), e0291070.

[3] Kim, H.-g., Song, S., Cho, B. H., & Jang, D. P. (2024).
Deep learning-based stress detection for daily life use
using single-channel EEG and GSR in a virtual reality
interview paradigm.
PLOS ONE, 19(7), e0305864.
https://doi.org/10.1371/journal.pone.0305864
