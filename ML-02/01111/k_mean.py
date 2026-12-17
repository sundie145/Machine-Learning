from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from preprocess import prepare_eeg
ROOT = Path(__file__).resolve().parent

def cluster():
    df, X = prepare_eeg()
    rng = np.random.default_rng(42)
    ix = rng.choice(len(X), min(1500,len(X)), replace=False)
    rows = []
    for k in range(2,9):
        m = KMeans(n_clusters=k, n_init=10, random_state=42)
        y = m.fit_predict(X)
        rows.append((k, m.inertia_, silhouette_score(X[ix],y[ix])))
    scores = pd.DataFrame(rows,columns=["k","inertia_SSE","silhouette_sample"])
    scores.to_csv(ROOT/'results/k_evaluation.csv',index=False)
    k = int(scores.loc[scores.silhouette_sample.idxmax(),'k'])
    model = KMeans(n_clusters=k,n_init=10,random_state=42)
    labels = model.fit_predict(X)
    pca = PCA(n_components=2,random_state=42)
    xy = pca.fit_transform(X)
    out = df.copy()
    out['cluster'] = labels
    out['PC1'],out['PC2'] = xy[:,0],xy[:,1]
    out.to_csv(ROOT/'results/cluster_result.csv',index=False)
    return k, X, labels, scores, pca

if __name__ == '__main__':
    print('Selected k:',cluster()[0])
