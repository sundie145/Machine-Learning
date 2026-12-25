import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from load_data import load_data,ROOT
OUT=ROOT/'result_plot';OUT.mkdir(exist_ok=True)
def plot_data():
    df,raw=load_data()
    fig,ax=plt.subplots(figsize=(6,4));df['stress'].value_counts().sort_index().plot.bar(ax=ax);ax.set(title='EEG stress class distribution',xlabel='Stress class',ylabel='Samples');fig.tight_layout();fig.savefig(OUT/'02_stress_distribution.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));raw.mean(numeric_only=True).plot.bar(ax=ax);ax.set(title='Raw EEG channel means',ylabel='Mean signal');fig.tight_layout();fig.savefig(OUT/'02_raw_channel_means.png',dpi=160);plt.close(fig)
if __name__=='__main__':plot_data()
