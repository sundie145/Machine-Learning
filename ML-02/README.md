# ML-02 | Clustering (Machine Learning)

**ใบงานที่ 2**: การจัดกลุ่มข้อมูล EEG, ECG และ Electricity Consumption

This repository follows the assignment workflow and presents each experiment separately. **Only EEG has been executed using supplied data.** ECG and Electricity are prepared as clearly marked workspaces, pending their datasets.

## Project Overview

| Topic | Input | Algorithm | Status | Details |
|---|---|---|---|---|
| EEG | `features_raw.csv` and `eeg_dataset.csv` | K-Means | ✅ Completed with actual data | [EEG experiment](EEG/README.md) |
| ECG | Heartbeat / ECG | K-Means (planned) | ⏳ Dataset required | [ECG workspace](ECG/README.md) |
| Electricity | Power consumption | K-Means (planned) | ⏳ Dataset required | [Electricity workspace](Electricity/README.md) |

## 1. EEG: Brain Signal Clustering

### Dataset and Experiment Setup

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

### Fine-tuning: scaler and number of clusters

**Labeled EEG summary dataset**: three plots arranged in one figure (Silhouette, ARI, Purity).

![EEG stress tuning: Silhouette, ARI, Purity](EEG/figures/stress_tuning_3panels.png)

**Raw EEG signals**: three plots arranged in one figure (Silhouette, Davies-Bouldin, Inertia). Raw EEG has no labels, so ARI/Purity are not calculated.

![Raw EEG tuning: Silhouette, Davies-Bouldin, Inertia](EEG/figures/raw_tuning_3panels.png)

### PCA Visualization

![EEG stress PCA comparison](EEG/figures/stress_pca_2panels.png)

![Raw EEG PCA comparison](EEG/figures/raw_pca_2panels.png)

### Results and discussion

- The experiments compare 3 scaling methods and 5 values of k, with metrics computed from the provided CSVs.
- The stress-label ARI is near zero, so the resulting clusters **do not reliably recover the stress labels**.
- EEG summary labels are `stress`, not seizure/non-seizure; it would be incorrect to copy the instructor's seizure purity results.
- Raw EEG segmentation uses a 128-row analysis window, not a verified time duration.
- Full tables: [EEG summary tuning](EEG/results/stress_tuning.csv) and [raw EEG tuning](EEG/results/raw_tuning.csv).

### Workflow
1. Load both EEG CSV files independently.
2. Clean and select numerical features; segment raw EEG into windows.
3. Apply scaling (Standard, MinMax, Robust).
4. Run K-Means across k=2–6.
5. Calculate clustering quality and label-based metrics when available.
6. Reduce to PCA 2D and export plots/tables.

### Code and report
- [Source code](EEG/main.py)
- [Thai experiment report](EEG/รายงานผล_EEG.md)
- [Detailed EEG README](EEG/README.md)

## 2. ECG: Heart Signal Clustering

**Status:** Awaiting ECG Dataset. [See the detailed plan](ECG/README.md).

The intended analysis covers preprocessing ECG features, selecting k, cluster evaluation, and interpreting limitations. No results are presented before the dataset is run.

## 3. Electricity: Consumption Pattern Clustering

**Status:** Awaiting electricity dataset. [See the detailed plan](Electricity/README.md).

The intended analysis covers consumption features, missing values, scaling, K-Means, tuning, and interpretation of usage patterns.

## Project Structure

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

## Installation and Run (VS Code, Windows)

```powershell
cd ML-02/EEG
py -m pip install -r requirements.txt
py main.py
```

After running, see `EEG/results/` and `EEG/figures/`. Do not run ECG/Electricity until their datasets and code have been prepared.

## Limitations
- Clustering is unsupervised; group IDs are not medical diagnoses or confirmed behaviors.
- Label-based scores are meaningful only for datasets with genuine labels.
- The two EEG datasets are analyzed independently and are not joined without a common key.
- The README intentionally combines Thai explanations with standard English ML terms for clarity.

## Reference
- [Instructor's ML-02-Clustering example](https://github.com/aproot-en/Machine-Learning/tree/main/ML-02-Clustering)
