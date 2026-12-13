"""ใบงานที่ 2: จัดกลุ่มสัญญาณ EEG จาก features_raw.csv ด้วย K-Means"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
WINDOW_SIZE = 128  # หนึ่งตัวอย่างสำหรับจัดกลุ่ม = 128 แถวเวลา
RANDOM_STATE = 42


def prepare_windows(df):
    # เลือกเฉพาะคอลัมน์ตัวเลข และตัดคอลัมน์ว่างทั้งหมด
    channels = df.select_dtypes(include="number").dropna(axis=1, how="all")
    channels = channels.replace([np.inf, -np.inf], np.nan)
    channels = channels.fillna(channels.median()).fillna(0)
    n_windows = len(channels) // WINDOW_SIZE
    if n_windows < 7 or channels.shape[1] < 2:
        raise ValueError("ข้อมูลไม่เพียงพอสำหรับการจัดกลุ่ม: ต้องมีอย่างน้อย 7 ช่วง และ 2 ช่องสัญญาณ")
    trimmed = channels.iloc[:n_windows * WINDOW_SIZE].to_numpy(dtype=float)
    windows = trimmed.reshape(n_windows, WINDOW_SIZE, channels.shape[1])
    # คำนวณคุณลักษณะต่อช่อง: mean, std, RMS, peak-to-peak, line length
    mean = windows.mean(axis=1)
    std = windows.std(axis=1)
    rms = np.sqrt(np.mean(windows ** 2, axis=1))
    ptp = np.ptp(windows, axis=1)
    line = np.mean(np.abs(np.diff(windows, axis=1)), axis=1)
    parts = {"mean": mean, "std": std, "rms": rms, "ptp": ptp, "line_length": line}
    features = pd.DataFrame({f"{channel}_{kind}": values[:, j]
                             for kind, values in parts.items()
                             for j, channel in enumerate(channels.columns)})
    features.insert(0, "window_id", np.arange(1, n_windows + 1))
    return channels, features


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    source = ROOT / "features_raw.csv"
    if not source.exists():
        raise FileNotFoundError("ไม่พบ features_raw.csv กรุณาวางไฟล์ไว้ข้าง main.py")
    df = pd.read_csv(source)
    channels, features = prepare_windows(df)
    print(f"อ่านข้อมูล EEG: {len(df):,} แถว, {len(channels.columns)} ช่องสัญญาณ")
    print(f"แบ่งเป็น {len(features)} ช่วง ช่วงละ {WINDOW_SIZE} แถว")
    features.to_csv(RESULTS / "eeg_window_features.csv", index=False)
    X = StandardScaler().fit_transform(features.drop(columns="window_id"))
    coords = PCA(n_components=2).fit_transform(X)
    metrics = []
    for k in (2, 3, 4, 5):
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        clusters = model.fit_predict(X)
        silhouette = silhouette_score(X, clusters)
        dbi = davies_bouldin_score(X, clusters)
        metrics.append({"number_of_clusters": k, "silhouette_score": silhouette,
                        "davies_bouldin_index": dbi, "inertia": model.inertia_})
        result = pd.DataFrame({"window_id": features.window_id, "cluster": clusters,
                               "PCA1": coords[:, 0], "PCA2": coords[:, 1]})
        result.to_csv(RESULTS / f"clusters_k{k}.csv", index=False)
        fig, ax = plt.subplots(figsize=(8, 5.5))
        scatter = ax.scatter(coords[:, 0], coords[:, 1], c=clusters, cmap="tab10", s=60, alpha=.85)
        ax.set(title=f"EEG K-Means Clustering (k={k})", xlabel="PCA component 1", ylabel="PCA component 2")
        fig.colorbar(scatter, ax=ax, label="Cluster")
        fig.tight_layout()
        fig.savefig(FIGURES / f"clusters_k{k}.png", dpi=160)
        plt.close(fig)
        print(f"{k} กลุ่ม: Silhouette={silhouette:.4f}, Davies-Bouldin={dbi:.4f}")
    scores = pd.DataFrame(metrics)
    scores.to_csv(RESULTS / "evaluation.csv", index=False)
    best = scores.loc[scores.silhouette_score.idxmax()]
    print(f"คะแนน Silhouette สูงสุด: {int(best.number_of_clusters)} กลุ่ม ({best.silhouette_score:.4f})")
    print("บันทึกกราฟไว้ใน figures/ และตารางผลไว้ใน results/")

if __name__ == "__main__":
    main()
