from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent

def plot():
    scores=pd.read_csv(ROOT/'results/k_evaluation.csv')
    data=pd.read_csv(ROOT/'results/cluster_result.csv')
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    axs[0].plot(scores.k,scores.inertia_SSE,'o-')
    axs[0].set(xlabel='k',ylabel='SSE',title='Elbow method')
    axs[1].plot(scores.k,scores.silhouette_sample,'o-')
    axs[1].set(xlabel='k',ylabel='Silhouette',title='Silhouette score')
    fig.tight_layout();fig.savefig(ROOT/'figures/k_selection.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,6))
    for k,g in data.groupby('cluster'):
        ax.scatter(g.PC1,g.PC2,s=9,alpha=.5,label=f'Cluster {k}')
    ax.set(xlabel='PC1',ylabel='PC2',title='EEG K-Means (PCA 2D)')
    ax.legend();fig.tight_layout()
    fig.savefig(ROOT/'figures/pca_clusters.png',dpi=160);plt.close(fig)

if __name__=='__main__':plot()
