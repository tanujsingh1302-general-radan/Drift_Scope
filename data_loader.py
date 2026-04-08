import os
import pandas as pd
from scipy.io import arff


def load_elec2():
    """Load the electricity-normalized dataset from data/ folder."""
    path = os.path.join(os.path.dirname(__file__), "data", "electricity-normalized.arff")
    data, meta = arff.loadarff(path)
    df = pd.DataFrame(data)
    # Decode byte-string columns (categorical attributes stored as bytes in scipy arff)
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.decode("utf-8")
    return df
