from pathlib import Path
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from preprocess import prepare_eeg
ROOT=Path(__file__).resolve().parent

def tune():
    rows=[]
    for scaler in ('standard','minmax','robust'):
        _, X=prepare_eeg(scaler)
        for k in (2,3,4,5,6):
            for init in ('k-means++','random'):
                model=KMeans(n_clusters=k,init=init,n_init=10,random_state=42)
                labels=model.fit_predict(X)
                # Same deterministic subset across settings
                import numpy as np
                ix=np.random.default_rng(42).choice(len(X),1500,replace=False)
                rows.append({'scaler':scaler,'k':k,'init':init,
                             'silhouette_sample':silhouette_score(X[ix],labels[ix]),
                             'inertia_SSE':model.inertia_})
    out=pd.DataFrame(rows)
    out.to_csv(ROOT/'results/tuning_kmean.csv',index=False)
    return out

if __name__=='__main__':
    print(tune().sort_values('silhouette_sample',ascending=False).head())
