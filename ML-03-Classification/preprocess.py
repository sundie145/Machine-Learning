import pandas as pd
from sklearn.model_selection import train_test_split
from load_data import load_data,OUT
# Exclude valence/arousal: they are other labels, not raw EEG measurements.
FEATURES=['eeg_mean','eeg_std','eeg_max','eeg_min']
TARGET='stress'
def preprocess():
    df,_=load_data()
    df=df.dropna(subset=[TARGET]).copy()
    X=df[FEATURES].apply(pd.to_numeric,errors='coerce')
    y=df[TARGET].astype(int)
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    for name,x,t in [('train',X_train,y_train),('test',X_test,y_test)]:
        z=x.copy();z[TARGET]=t;z.to_csv(OUT/(name+'_data.csv'),index=False)
    return X_train,X_test,y_train,y_test
if __name__=='__main__':preprocess()
