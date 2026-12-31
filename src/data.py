"""Loading, cleaning and splitting the California housing data."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

SEED = 42
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_data():
    """Return the full frame (8 features + MedHouseVal), cached as parquet-free CSV."""
    DATA_DIR.mkdir(exist_ok=True)
    cache = DATA_DIR / "california.csv"
    if cache.exists():
        return pd.read_csv(cache)
    df = fetch_california_housing(as_frame=True, data_home=str(DATA_DIR / "sk")).frame
    df.to_csv(cache, index=False)
    return df


def split(df, seed=SEED):
    """60/20/20 train / calibration / test split."""
    train, rest = train_test_split(df, test_size=0.4, random_state=seed)
    cal, test = train_test_split(rest, test_size=0.5, random_state=seed)
    return train.reset_index(drop=True), cal.reset_index(drop=True), test.reset_index(drop=True)


def xy(d):
    return d.drop(columns="MedHouseVal"), d["MedHouseVal"].to_numpy()


def cap_value(df):
    return df["MedHouseVal"].max()


def train_edges(train, col, n):
    """Interior quantile edges computed on training data only."""
    return np.quantile(train[col], np.linspace(0, 1, n + 1)[1:-1])


def assign(values, edges):
    return np.digitize(values, edges)
