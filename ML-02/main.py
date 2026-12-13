"""ใบงานที่ 2: ทดลอง K-Means บนข้อมูล EEG สองชุด และสร้างกราฟหลายช่องในรูปเดียว"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parent
DATA, RESULTS, FIGURES = ROOT/'data', ROOT/'results', ROOT/'figures'
SCALERS = {'standard': StandardScaler(), 'minmax': MinMaxScaler(), 'robust': RobustScaler()}
K_VALUES = range(2, 7)

def purity(y, labels):
    # Purity ใช้ป้ายกำกับจริงเพื่อประเมินหลังจัดกลุ่มเท่านั้น
    tab = pd.crosstab(pd.Series(labels), pd.Series(y))
    return tab.max(axis=1).sum() / len(y)

def run_models(frame, target=None, name='eeg'):
    numeric = frame.replace([np.inf, -np.inf], np.nan)
    numeric = numeric.fillna(numeric.median()).fillna(0)
    records, labels_saved = [], {}
    for scaler_name, scaler in SCALERS.items():
        X = scaler.fit_transform(numeric)
        for k in K_VALUES:
            model = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = model.fit_predict(X)
            row = {'dataset': name, 'scaler': scaler_name, 'k': k,
                   'silhouette': silhouette_score(X, labels),
                   'davies_bouldin': davies_bouldin_score(X, labels),
                   'inertia': model.inertia_}
            if target is not None:
                row.update(ARI=adjusted_rand_score(target, labels),
                           NMI=normalized_mutual_info_score(target, labels),
                           purity=purity(target, labels))
            records.append(row)
            labels_saved[(scaler_name, k)] = labels
    result = pd.DataFrame(records)
    result.to_csv(RESULTS/f'{name}_tuning.csv', index=False)
    return result, labels_saved

def raw_windows():
    # 128 แถวต่อช่วงเป็นสมมติฐานการทดลอง เพราะไม่มีข้อมูลอัตราสุ่มตัวอย่าง
    raw = pd.read_csv(DATA/'features_raw.csv')
    channels = raw.select_dtypes(include='number').dropna(axis=1, how='all')
    n = len(channels)//128
    w = channels.iloc[:n*128].to_numpy().reshape(n,128,len(channels.columns))
    blocks = {'mean': w.mean(axis=1), 'std': w.std(axis=1),
              'rms': np.sqrt((w*w).mean(axis=1)), 'range': np.ptp(w,axis=1),
              'line_length': np.abs(np.diff(w,axis=1)).mean(axis=1)}
    features = pd.DataFrame({f'{channel}_{key}': arr[:,i]
                             for key,arr in blocks.items()
                             for i,channel in enumerate(channels.columns)})
    features.insert(0,'window_id',np.arange(1,n+1))
    features.to_csv(RESULTS/'raw_window_features.csv',index=False)
    return features.drop(columns='window_id'),len(raw),len(channels.columns)

def summary_plot(results, name, has_labels):
    metrics = [('silhouette','Silhouette (no label)'),
               ('ARI','ARI vs stress labels') if has_labels else ('davies_bouldin','Davies-Bouldin (lower better)'),
               ('purity','Purity vs stress labels') if has_labels else ('inertia','K-Means inertia')]
    fig, axes = plt.subplots(1,3,figsize=(15,4.6))
    for ax,(metric,title) in zip(axes,metrics):
        for scaler in SCALERS:
            sub=results[results.scaler==scaler].sort_values('k')
            ax.plot(sub.k,sub[metric],marker='o',label=scaler)
        ax.set_title(title,fontsize=11)
        ax.set_xlabel('k')
        ax.set_xticks(list(K_VALUES))
        ax.grid(alpha=.22)
        ax.legend(fontsize=8)
    fig.suptitle(f'EEG tuning: effect of scaler and k ({name})',fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURES/f'{name}_tuning_3panels.png',dpi=160)
    plt.close(fig)

def pca_plot(features,labels,name):
    X=StandardScaler().fit_transform(features)
    coords=PCA(n_components=2).fit_transform(X)
    fig,axes=plt.subplots(1,2,figsize=(12,4.6))
    for ax,k in zip(axes,[2,3]):
        scatter=ax.scatter(coords[:,0],coords[:,1],c=labels[('standard',k)],cmap='tab10',s=18,alpha=.7)
        ax.set_title(f'K-Means k={k} (standard)')
        ax.set_xlabel('PCA 1');ax.set_ylabel('PCA 2')
        fig.colorbar(scatter,ax=ax,label='Cluster')
    fig.suptitle(f'EEG cluster visualization ({name})')
    fig.tight_layout()
    fig.savefig(FIGURES/f'{name}_pca_2panels.png',dpi=160)
    plt.close(fig)

def main():
    RESULTS.mkdir(exist_ok=True); FIGURES.mkdir(exist_ok=True)
    raw,raw_rows,channels=raw_windows()
    raw_scores,raw_labels=run_models(raw,name='raw')
    summary_plot(raw_scores,'raw',False)
    pca_plot(raw,raw_labels,'raw')
    print(f'ข้อมูลสัญญาณดิบ: {raw_rows} แถว, {channels} ช่อง, {len(raw)} ช่วง')
    eeg=pd.read_csv(DATA/'eeg_dataset.csv')
    # เลือกเฉพาะตัวแปรคุณลักษณะ EEG ไม่ใช้ ID อายุ เพศ เวลา หรือป้ายกำกับเป็น input
    selected=['eeg_mean','eeg_std','eeg_max','eeg_min']
    scores,labels=run_models(eeg[selected],target=eeg['stress'],name='stress')
    summary_plot(scores,'stress',True)
    pca_plot(eeg[selected],labels,'stress')
    print(f'ข้อมูล EEG สรุป: {len(eeg)} แถว; ใช้ 4 คุณลักษณะ และ stress เป็น label สำหรับประเมิน')
    for name,table in [('raw',raw_scores),('stress',scores)]:
        best=table.loc[table.silhouette.idxmax()]
        print(f"{name}: Silhouette สูงสุด {best.silhouette:.4f} (scaler={best.scaler}, k={int(best.k)})")
    print('สร้างไฟล์ results/ และ figures/ เรียบร้อย')

if __name__=='__main__':
    main()
