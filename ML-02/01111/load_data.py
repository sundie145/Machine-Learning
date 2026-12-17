from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parent

def load_eeg():
    df = pd.read_csv(ROOT / "EEG-dataset/features_raw.csv")
    return df.loc[:, ~df.columns.str.startswith("Unnamed")]

if __name__ == "__main__":
    print("EEG shape:", load_eeg().shape)
