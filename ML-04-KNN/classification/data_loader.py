from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "EEG_Eye_State_Classification.csv"

def load_data():
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["eyeDetection"])
    y = df["eyeDetection"]
    return df, train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
