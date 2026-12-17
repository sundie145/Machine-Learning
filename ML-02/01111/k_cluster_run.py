from pathlib import Path
from k_mean import cluster
from evaluation import evaluate
from plot_result import plot
from tune_kmean import tune

def main():
    root=Path(__file__).resolve().parent
    (root/'results').mkdir(exist_ok=True)
    (root/'figures').mkdir(exist_ok=True)
    k,X,labels,scores,pca=cluster()
    evaluation=evaluate(X,labels,k,scores)
    plot()
    tuning=tune()
    print('EEG rows:',len(X),'channels:',X.shape[1])
    print('Selected k:',k)
    print(evaluation.to_string(index=False))
    print('PCA explained variance:',round(pca.explained_variance_ratio_.sum(),4))
    print('Tuning combinations:',len(tuning))
    print('Results saved in results/ and figures/')

if __name__=='__main__':main()
