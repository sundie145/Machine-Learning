"""ECG K-Means: three independent datasets, reproducible sampled experiments."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler,MinMaxScaler,RobustScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score,davies_bouldin_score,adjusted_rand_score

ROOT=Path(__file__).resolve().parent
SCALERS={'Standard':StandardScaler(),'MinMax':MinMaxScaler(),'Robust':RobustScaler()}

def load(name):
    if name=='ECGCvdata':
        d=pd.read_csv(ROOT/'data/ECGCvdata.csv')
        y=d['ECG_signal'].astype(str)
        X=d.drop(columns=['ECG_signal','RECORD'],errors='ignore').select_dtypes(include='number')
    else:
        d=pd.read_csv(ROOT/'data'/f'{name}_sample.csv',header=None)
        y=d.iloc[:,-1].astype(int)
        X=d.iloc[:,:-1]
    X=X.replace([np.inf,-np.inf],np.nan)
    X=X.fillna(X.median()).fillna(0)
    return X,y

def experiment(name):
    X,y=load(name)
    records=[]
    fig,axs=plt.subplots(1,3,figsize=(15,4.6))
    for scaler_name,scaler in SCALERS.items():
        scaled=scaler.fit_transform(X)
        for k in range(2,6):
            labels=KMeans(n_clusters=k,random_state=42,n_init=10).fit_predict(scaled)
            # Silhouette on all records here; samples deliberately bounded to 2000
            records.append({'scaler':scaler_name,'k':k,'silhouette':silhouette_score(scaled,labels),
                            'davies_bouldin':davies_bouldin_score(scaled,labels),
                            'ARI':adjusted_rand_score(y,labels)})
    results=pd.DataFrame(records)
    results.to_csv(ROOT/'results'/f'{name}_evaluation.csv',index=False)
    for ax,metric,title in zip(axs,['silhouette','davies_bouldin','ARI'],
                               ['Silhouette (higher better)','Davies-Bouldin (lower better)','ARI vs labels']):
        for scaler_name in SCALERS:
            r=results[results.scaler==scaler_name]
            ax.plot(r.k,r[metric],marker='o',label=scaler_name)
        ax.set_title(title);ax.set_xlabel('Number of clusters (k)');ax.set_xticks([2,3,4,5]);ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.suptitle(f'ECG K-Means fine-tuning: {name}')
    fig.tight_layout();fig.savefig(ROOT/'figures'/f'{name}_tuning_3panels.png',dpi=150);plt.close(fig)
    scaled=StandardScaler().fit_transform(X)
    xy=PCA(n_components=2).fit_transform(scaled)
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    for ax,k in zip(axs,[2,3]):
        lab=KMeans(n_clusters=k,random_state=42,n_init=10).fit_predict(scaled)
        ax.scatter(xy[:,0],xy[:,1],c=lab,cmap='tab10',s=10,alpha=.7)
        ax.set_title(f'K-Means (k={k})');ax.set_xlabel('PCA 1');ax.set_ylabel('PCA 2')
    fig.suptitle(f'ECG PCA visualization: {name}')
    fig.tight_layout();fig.savefig(ROOT/'figures'/f'{name}_pca_2panels.png',dpi=150);plt.close(fig)
    best=results.loc[results.silhouette.idxmax()]
    print(f'{name}: {len(X)} records, {X.shape[1]} features; best silhouette={best.silhouette:.4f}, scaler={best.scaler}, k={int(best.k)}')

if __name__=='__main__':
    (ROOT/'results').mkdir(exist_ok=True);(ROOT/'figures').mkdir(exist_ok=True)
    for name in ['ECGCvdata','mitbih','ptbdb']:experiment(name)
