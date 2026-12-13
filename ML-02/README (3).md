# Electricity Consumption | ML-02 Clustering

**Status: Dataset not yet provided; no experiment results are claimed.**

## Objective / วัตถุประสงค์
ศึกษาการจัดกลุ่มข้อมูล Electricity Consumption โดยใช้ Unsupervised Learning และวิเคราะห์ความคล้ายคลึงของข้อมูล

## Suggested dataset
https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set

## Proposed workflow
1. Download and inspect the dataset: shape, features, missing values, labels (if available).
2. Clean missing/invalid records and select appropriate numeric features.
3. Apply StandardScaler, MinMaxScaler, RobustScaler.
4. Run K-Means for k=2–6 with fixed random seed.
5. Evaluate Silhouette Score and Davies-Bouldin Index. Use ARI/NMI only if real labels exist.
6. Plot a multi-panel tuning figure and PCA clusters; explain limitations.
7. Add actual source code, data description, results, figures, and discussion after running.

## Expected project folders
- `data/` Dataset after licensing review
- `results/` Actual CSV output
- `figures/` Actual multi-panel charts

**Important:** No invented metrics, charts, or clinical/behavioral interpretations.
