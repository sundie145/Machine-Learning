import pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data_'
OUT=ROOT/'result_csv'
OUT.mkdir(exist_ok=True)
def load_data():
    df=pd.read_csv(DATA/'eeg_dataset.csv')
    raw=pd.read_csv(DATA/'features_raw.csv').dropna(axis=1,how='all')
    summary=pd.DataFrame([{'dataset':'eeg_dataset','rows':len(df),'columns':len(df.columns),'missing':int(df.isna().sum().sum())},{'dataset':'features_raw','rows':len(raw),'columns':len(raw.columns),'missing':int(raw.isna().sum().sum())}])
    summary.to_csv(OUT/'01_data_summary.csv',index=False)
    print(summary.to_string(index=False))
    return df,raw
if __name__=='__main__':load_data()
