"""ML-02 EEG Clustering: run `python main.py` from project root."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42


def prepare_raw():
    df = pd.read_csv(DATA / 'features_raw.csv')
    df = df.loc[:, ~df.columns.str.startswith('Unnamed')]
    df = df.apply(pd.to_numeric, errors='coerce')
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(axis=1, how='all')
    df = df.loc[:, df.nunique(dropna=True) > 1]
    X = SimpleImputer(strategy='median').fit_transform(df)
    X = StandardScaler().fit_transform(X)
    return df, X


def run_raw():
    df, X = prepare_raw()
    ks = list(range(2, 9))
    inertias, silhouettes = [], []
    # fixed random subsample only for efficient silhouette evaluation
    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = rng.choice(len(X), min(1500, len(X)), replace=False)
    for k in ks:
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = model.fit_predict(X)
        inertias.append(float(model.inertia_))
        silhouettes.append(float(silhouette_score(X[sample_idx], labels[sample_idx])))
    best_k = ks[int(np.argmax(silhouettes))]
    model = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
    labels = model.fit_predict(X)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    points = pca.fit_transform(X)
    result = df.copy()
    result['cluster'] = labels
    result['PC1'] = points[:, 0]
    result['PC2'] = points[:, 1]
    result.to_csv(OUT / 'raw_clusters.csv', index=False)
    pd.DataFrame({'k': ks, 'inertia_SSE': inertias, 'silhouette_sample': silhouettes}).to_csv(OUT / 'k_evaluation.csv', index=False)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ks, inertias, 'o-')
    ax[0].set(xlabel='Number of clusters (k)', ylabel='Inertia (SSE)', title='Elbow method')
    ax[1].plot(ks, silhouettes, 'o-', color='teal')
    ax[1].axvline(best_k, color='gray', linestyle='--')
    ax[1].set(xlabel='Number of clusters (k)', ylabel='Silhouette score (sample)', title='Silhouette comparison')
    fig.tight_layout(); fig.savefig(OUT / 'k_selection.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 6))
    for cluster in sorted(np.unique(labels)):
        mask = labels == cluster
        ax.scatter(points[mask, 0], points[mask, 1], s=9, alpha=.5, label=f'Cluster {cluster}')
    ax.set(xlabel='PCA 1', ylabel='PCA 2', title=f'EEG K-Means clustering (k={best_k})')
    ax.legend(markerscale=2); fig.tight_layout()
    fig.savefig(OUT / 'raw_pca_clusters.png', dpi=160); plt.close(fig)
    summary = {'dataset': 'features_raw.csv', 'rows': len(df), 'channels': len(df.columns),
               'missing_values_before_imputation': int(df.isna().sum().sum()),
               'best_k_by_sample_silhouette': best_k,
               'silhouette_sample': round(max(silhouettes), 4),
               'pca_2d_explained_variance': round(float(pca.explained_variance_ratio_.sum()), 4),
               'cluster_sizes': {str(k): int(v) for k, v in pd.Series(labels).value_counts().sort_index().items()}}
    return summary


def run_stress():
    df = pd.read_csv(DATA / 'eeg_dataset.csv')
    cols = ['eeg_mean', 'eeg_std', 'eeg_max', 'eeg_min']
    X = df[cols].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    X = StandardScaler().fit_transform(SimpleImputer(strategy='median').fit_transform(X))
    model = KMeans(n_clusters=3, random_state=RANDOM_STATE, n_init=10)
    labels = model.fit_predict(X)
    df['cluster'] = labels
    df.to_csv(OUT / 'stress_clusters.csv', index=False)
    # Stress is used ONLY for external evaluation, never as a training feature.
    ari = adjusted_rand_score(df['stress'], labels) if df['stress'].notna().all() else None
    pd.crosstab(df['cluster'], df['stress']).to_csv(OUT / 'stress_crosstab.csv')
    return {'dataset': 'eeg_dataset.csv', 'rows': len(df), 'features': cols,
            'k': 3, 'stress_ARI': round(float(ari), 4) if ari is not None else None,
            'cluster_sizes': {str(k): int(v) for k, v in pd.Series(labels).value_counts().sort_index().items()}}


def main():
    summary = {'raw_EEG': run_raw(), 'stress_comparison': run_stress()}
    (OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('Saved outputs to:', OUT)


if __name__ == '__main__':
    main()
