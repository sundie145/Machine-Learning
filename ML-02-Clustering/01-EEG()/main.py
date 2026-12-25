"""EEG K-Means: real CSVs only; produce side-by-side PCA comparison."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score

ROOT = Path(__file__).resolve().parent
DATA, FIG, RES = ROOT/'data', ROOT/'figures', ROOT/'results'
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)

def read_numeric(path):
    if not path.exists():
        raise FileNotFoundError(f'ไม่พบ {path.name}: วางไฟล์ไว้ใน data/')
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.astype(str).str.startswith('Unnamed')]
    return df

def datasets():
    stress = read_numeric(DATA/'eeg_dataset.csv')
    cols = [c for c in ('eeg_mean','eeg_std','eeg_max','eeg_min') if c in stress.columns]
    if len(cols) != 4:
        raise ValueError(f'eeg_dataset.csv ต้องมี eeg_mean, eeg_std, eeg_max, eeg_min; พบ {stress.columns.tolist()}')
    xs = stress[cols].apply(pd.to_numeric, errors='coerce').replace([np.inf,-np.inf],np.nan)
    xs = xs.fillna(xs.median()).fillna(0)
    label = stress['stress'] if 'stress' in stress else None
    raw = read_numeric(DATA/'features_raw.csv')
    raw = raw.apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    raw = raw.dropna(axis=1,how='all')
    raw = raw.fillna(raw.median()).fillna(0)
    if raw.shape[1] < 2: raise ValueError('Raw EEG ต้องมีอย่างน้อย 2 ช่องสัญญาณ')
    # 128 samples per window; each row of features is a non-overlapping window
    features=[]
    for start in range(0, len(raw)-127, 128):
        a=raw.iloc[start:start+128].to_numpy(dtype=float)
        features.append(np.concatenate([a.mean(0),a.std(0),np.sqrt(np.mean(a*a,axis=0)),np.ptp(a,axis=0),np.mean(np.abs(np.diff(a,axis=0)),axis=0)]))
    if len(features)<4: raise ValueError('ข้อมูล Raw EEG มีจำนวน window ไม่เพียงพอ')
    return [('stress',xs.to_numpy(dtype=float),label),('raw',np.asarray(features),None)]

def run():
    groups=datasets(); records=[]
    fig, axes=plt.subplots(2,2,figsize=(14,10),layout='constrained')
    fig.suptitle('EEG cluster visualization: PCA comparison',fontsize=17,fontweight='bold')
    palette=plt.get_cmap('tab10')
    for row,(name,X,y) in enumerate(groups):
        scaled=StandardScaler().fit_transform(X)
        xy=PCA(n_components=2,random_state=42).fit_transform(scaled)
        # SAME PCA coordinates for k=2 and k=3 for fair comparison
        for col,k in enumerate((2,3)):
            pred=KMeans(n_clusters=k,random_state=42,n_init=10).fit_predict(scaled)
            ax=axes[row,col]
            for c in range(k):
                sel=pred==c
                ax.scatter(xy[sel,0],xy[sel,1],s=15 if name=='stress' else 40,alpha=.7,color=palette(c),label=f'Cluster {c}',edgecolors='none')
            ax.set_title(f'{name.upper()} | K-Means k={k} (StandardScaler)')
            ax.set_xlabel('PCA 1'); ax.set_ylabel('PCA 2'); ax.grid(alpha=.18);ax.legend(fontsize=8)
            ax.set_axisbelow(True)
            pd.DataFrame({'PCA1':xy[:,0],'PCA2':xy[:,1],'cluster':pred}).to_csv(RES/f'{name}_pca_k{k}.csv',index=False)
        for scaler_name, scaler in [('standard',StandardScaler()),('minmax',MinMaxScaler()),('robust',RobustScaler())]:
            z=scaler.fit_transform(X)
            for k in range(2,min(6,len(z)-1)+1):
                p=KMeans(n_clusters=k,random_state=42,n_init=10).fit_predict(z)
                score=silhouette_score(z,p) if len(set(p))>1 else np.nan
                db=davies_bouldin_score(z,p) if len(set(p))>1 else np.nan
                ari=adjusted_rand_score(y,p) if y is not None and not pd.isna(y).any() else np.nan
                records.append({'dataset':name,'scaler':scaler_name,'k':k,'silhouette':score,'davies_bouldin':db,'ARI_stress':ari})
    out=FIG/'eeg_pca_comparison_4panels.png'
    fig.savefig(out,dpi=180,bbox_inches='tight');plt.close(fig)
    scores=pd.DataFrame(records);scores.to_csv(RES/'tuning_metrics.csv',index=False)
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    fig.suptitle('Fine-tuning: scaler and number of clusters',fontsize=16)
    for i,name in enumerate(('stress','raw')):
        sub=scores[scores.dataset==name]
        for j,(metric,title) in enumerate([('silhouette','Silhouette (higher is better)'),('davies_bouldin','Davies-Bouldin (lower is better)'),('ARI_stress','ARI vs stress label')]):
            ax=axes[i,j]
            if name=='raw' and metric=='ARI_stress':
                ax.text(.5,.5,'No labels: ARI not applicable',ha='center',va='center',transform=ax.transAxes)
            else:
                for scaler in ('standard','minmax','robust'):
                    ss=sub[sub.scaler==scaler]
                    ax.plot(ss.k,ss[metric],marker='o',label=scaler)
                ax.legend(fontsize=8)
            ax.set_title(f'{name.upper()} | {title}',fontsize=10);ax.set_xlabel('k');ax.grid(alpha=.2)
    fig.savefig(FIG/'eeg_tuning_6panels.png',dpi=160,bbox_inches='tight');plt.close(fig)
    print('สร้างรูป:',out,'และ eeg_tuning_6panels.png')
    print('ผลลัพธ์:',RES/'tuning_metrics.csv')
    print(scores.sort_values('silhouette',ascending=False).groupby('dataset').head(1).to_string(index=False))

if __name__=='__main__': run()
