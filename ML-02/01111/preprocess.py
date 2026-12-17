import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from load_data import load_eeg

def prepare_eeg(scaler="standard"):
    df = load_eeg().apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")
    df = df.loc[:, df.nunique(dropna=True) > 1]
    X = SimpleImputer(strategy="median").fit_transform(df)
    if scaler == "standard":
        X = StandardScaler().fit_transform(X)
    elif scaler == "robust":
        from sklearn.preprocessing import RobustScaler
        X = RobustScaler().fit_transform(X)
    elif scaler == "minmax":
        from sklearn.preprocessing import MinMaxScaler
        X = MinMaxScaler().fit_transform(X)
    else:
        raise ValueError("Unknown scaler")
    return df, X

if __name__ == "__main__":
    print("Processed:", prepare_eeg()[1].shape)
