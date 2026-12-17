from pathlib import Path
import pandas as pd
from sklearn.metrics import davies_bouldin_score,calinski_harabasz_score
ROOT=Path(__file__).resolve().parent

def evaluate(X, labels, k, scores):
    row=scores.loc[scores.k==k].iloc[0]
    result=pd.DataFrame([{'k':k,'silhouette_sample':row.silhouette_sample,
                          'davies_bouldin':davies_bouldin_score(X,labels),
                          'calinski_harabasz':calinski_harabasz_score(X,labels),
                          'inertia_SSE':row.inertia_SSE}])
    result.to_csv(ROOT/'results/evaluation.csv',index=False)
    return result
