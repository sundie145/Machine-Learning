# ML-04 KNN | EEG Eye State Classification

## Objective
จำแนกสถานะดวงตาจากสัญญาณ EEG โดยใช้ K-Nearest Neighbors (KNN) ตามแนวทางโครงสร้างโปรเจกต์ Classification ของอาจารย์ แต่ใช้ Dataset ของผู้จัดทำ

## Dataset
- `data/EEG_Eye_State_Classification.csv`
- 14,980 ตัวอย่าง; 14 EEG features (`AF3`, `F7`, `F3`, `FC5`, `T7`, `P7`, `O1`, `O2`, `P8`, `T8`, `FC6`, `F4`, `F8`, `AF4`)
- Target: `eyeDetection`; 0 = ลืมตา (8,257), 1 = หลับตา (6,723)
- Missing values: 0

## Project structure
```text
01-EEG/
├── data/
│   └── EEG_Eye_State_Classification.csv
├── classification/
│   ├── main.py
│   ├── data_loader.py
│   ├── knn_tf.py
│   ├── evaluate.py
│   ├── compare_models.py
│   └── outputs/
│       ├── 01_k_curve.png
│       ├── 02_confusion_matrix.png
│       └── predictions.csv
├── requirements.txt
└── README.md
```

## How to run
เปิด Terminal ในโฟลเดอร์ `01-EEG`:
```bash
pip install -r requirements.txt
python classification/main.py
```

## Workflow / Flowchart
```mermaid
flowchart TD
  A([Start]) --> B[Load EEG CSV]
  B --> C[Select features and label]
  C --> D[Split train/test 80/20 with stratification]
  D --> E[StandardScaler fitted on training data]
  E --> F[Train KNN k=5]
  F --> G[Predict test set]
  G --> H[Accuracy, Precision, Recall, F1]
  H --> I[Confusion matrix and predictions CSV]
  I --> J[Compare K values descriptively]
  J --> K([End])
```

## Results
- Train 11,984 / Test 2,996, random_state=42, stratify by label
- StandardScaler + KNN (k=5) via Pipeline
- Accuracy **91.02%** (0.9102)
- Confusion matrix: `[[1540, 111], [158, 1187]]` (rows actual, columns predicted; order 0,1)
- รายละเอียด Precision, Recall, F1-score แสดงใน Terminal
- `01_k_curve.png`: ความแม่นยำเมื่อทดลอง k = 1,3,...,21 บนชุดทดสอบเพื่อแสดงแนวโน้มเท่านั้น ไม่ใช้กราฟนี้เลือก k เพื่ออ้างผล unbiased
- `02_confusion_matrix.png`: ผลจำแนกของโมเดล k=5
- `predictions.csv`: ค่า actual และ predicted พร้อมดัชนีแถวเดิม

## Discussion
KNN จัดกลุ่มตัวอย่างใหม่จากเพื่อนบ้านใกล้เคียงใน feature space; StandardScaler ช่วยให้สเกล EEG แต่ละช่องเทียบกันได้ โมเดลมีผลดีบนการสุ่มแยกชุดนี้ แต่สัญญาณ EEG ที่ต่อเนื่องตามเวลาอาจทำให้ตัวอย่าง train/test คล้ายกันมาก จึงไม่ควรสรุปว่าผลจะเท่ากันบนผู้ใช้หรือช่วงเวลาที่ไม่เคยพบ ควรทดลอง time-based split หรือ subject-based split เมื่อมี metadata และปรับ k ด้วย cross-validation ภายใน training set

## Source / References
- Dataset: `EEG_Eye_State_Classification.csv` ที่ผู้จัดทำส่งให้
- ตัวอย่างโครงสร้างโปรเจกต์: https://github.com/aproot-en/Machine-Learning/tree/main/ML-04-KNN/mini-proj/classification

## Application

การจำแนกสถานะดวงตาจากสัญญาณ EEG สามารถนำไปประยุกต์ใช้เพื่อศึกษาพฤติกรรมการลืมตาและหลับตา และเป็นแนวทางพัฒนาระบบติดตามสถานะดวงตาจากสัญญาณไฟฟ้าสมอง โดย K-Nearest Neighbors (KNN) ทำนายคลาสของข้อมูลใหม่จากคลาสส่วนใหญ่ของตัวอย่างที่อยู่ใกล้เคียงในชุดฝึก

## Expected Results

คาดว่าโมเดล KNN จะจำแนกสถานะดวงตาจากข้อมูล EEG ได้เป็น 2 คลาส ได้แก่

- **Class 0: Eyes Open** (ลืมตา)
- **Class 1: Eyes Closed** (หลับตา)

ประเมินผลการทำนายบนชุดทดสอบด้วย **Accuracy, Precision, Recall และ F1-score** โดยผลทดลองจริงของ **KNN (K=5)** ได้ **Accuracy 91.02%** จากการแบ่งข้อมูล Train/Test แบบสุ่ม 80/20 ผลนี้สะท้อนประสิทธิภาพภายใต้การทดลองดังกล่าว ไม่ใช่การรับประกันผลกับข้อมูลจากบุคคลหรือช่วงเวลาใหม่

## Model comparison (same EEG dataset)
เลือกค่า K โดยใช้ validation macro F1 จาก training portion เท่านั้น จากนั้นเปรียบเทียบ KNN K=3,5,7 กับ Majority Baseline บน test set เดียวกัน

| Model | Test Accuracy | Test Macro F1 |
|---|---:|---:|
| KNN K=3 | 91.19% | 91.08% |
| KNN K=5 | 91.02% | 90.90% |
| KNN K=7 | 90.79% | 90.66% |
| Majority baseline | 55.11% | 35.53% |

Validation (train/validation split ภายใน train 80%): ค่า K ที่ได้ Macro F1 สูงสุดในช่วง K=1,3,...,21 คือ **K=1**; การทดลองเปรียบเทียบ K=3,5,7 เป็นการแสดงผลแยกต่างหาก ไม่ใช่การอ้างว่าทั้งสามเป็นค่า K ที่ดีที่สุด

### K selection (validation)
![K selection](classification/outputs/03_k_selection_validation.png)

### KNN vs baseline (test)
![Model comparison](classification/outputs/04_model_comparison.png)

### Row-normalized confusion matrices (test)
![Confusion comparison](classification/outputs/05_confusion_comparison.png)

ไฟล์ตารางตัวเลข: [`model_comparison.csv`](classification/outputs/model_comparison.csv)

> Visualizations are generated from the user's EEG dataset using Python and Matplotlib.
