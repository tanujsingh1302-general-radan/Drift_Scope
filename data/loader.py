"""
DriftScope — Dataset Loader
============================
Provides loaders for all datasets used in DriftScope experiments.
Each high-level loader returns (X_train, X_test, y_train, y_test)
using a temporal (chronological) split.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff

logger = logging.getLogger(__name__)

_DATA_DIR = Path(__file__).parent


# ======================================================================
# Electricity-Normalized  (electricity-normalized.arff)
# ======================================================================


def load_elec2() -> pd.DataFrame:
    """Load the electricity-normalized dataset from data/ folder.

    Reads the ARFF file using scipy.io.arff, converts the structured
    NumPy array to a Pandas DataFrame, and decodes byte-string columns
    (day, class) to plain Python strings.

    Returns
    -------
    pd.DataFrame
        Full dataset with all original columns intact.
    """
    path = _DATA_DIR / "electricity-normalized.arff"
    data, meta = arff.loadarff(path)
    df = pd.DataFrame(data)
    # Decode byte-string columns (categorical attributes stored as bytes in scipy arff)
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.decode("utf-8")
    return df


def load_elec2_split(
    train_ratio: float = 0.70,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Load the Electricity-Normalized dataset with a temporal train/test split.

    The dataset contains 45 312 instances recorded half-hourly in
    New South Wales, Australia. The target column ``class`` is mapped
    to a binary integer label (UP → 1, DOWN → 0).

    Parameters
    ----------
    train_ratio : float
        Fraction of rows allocated to the training set (default 0.70).

    Returns
    -------
    tuple
        (X_train, X_test, y_train, y_test) — all DataFrames/Series with
        the original chronological ordering preserved.
    """
    df = load_elec2()
    df = df.copy()
    df["class"] = (df["class"] == "UP").astype(int)
    # XGBoost cannot handle object-dtype columns.
    # 'day' is a nominal attribute stored as string "1"–"7"; encode as category
    # so XGBoost 2.x handles it natively (enable_categorical=True required).
    df["day"] = df["day"].astype("category")

    split = int(len(df) * train_ratio)
    feature_cols = [c for c in df.columns if c != "class"]

    X_train = df[feature_cols].iloc[:split].reset_index(drop=True)
    X_test = df[feature_cols].iloc[split:].reset_index(drop=True)
    y_train = df["class"].iloc[:split].reset_index(drop=True)
    y_test = df["class"].iloc[split:].reset_index(drop=True)

    logger.info(
        "load_elec2_split — train=%d, test=%d, features=%d",
        len(X_train),
        len(X_test),
        len(feature_cols),
    )
    return X_train, X_test, y_train, y_test


# ======================================================================
# Synthetic streams
# ======================================================================


def load_synthetic(
    stream_name: str,
    train_ratio: float = 0.50,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Load a pre-generated synthetic drift stream from data/.

    The CSV file must have been created by ``data/synthetic.py``
    (``python data/synthetic.py``).  If the file is absent the loader
    logs an informative warning and raises FileNotFoundError.

    Parameters
    ----------
    stream_name : str
        One of ``sine1``, ``stagger``, ``led``, ``mixed``.
    train_ratio : float
        Temporal split ratio (default 0.50 — first half as reference).

    Returns
    -------
    tuple
        (X_train, X_test, y_train, y_test)

    Raises
    ------
    FileNotFoundError
        If the requested stream CSV is absent from data/.
    """
    allowed = {"sine1", "stagger", "led", "mixed"}
    if stream_name not in allowed:
        raise ValueError(f"stream_name must be one of {allowed}, got '{stream_name}'")

    csv_path = _DATA_DIR / f"{stream_name}.csv"
    if not csv_path.exists():
        logger.warning(
            "Synthetic stream '%s' not found at %s. "
            "Run 'python data/synthetic.py' to generate it.",
            stream_name,
            csv_path,
        )
        raise FileNotFoundError(
            f"Synthetic stream CSV not found: {csv_path}\n"
            "Generate it first:  python data/synthetic.py"
        )

    df = pd.read_csv(csv_path)
    label_col = "y"
    feature_cols = [c for c in df.columns if c not in (label_col, "t")]

    split = int(len(df) * train_ratio)
    X_train = df[feature_cols].iloc[:split].reset_index(drop=True)
    X_test = df[feature_cols].iloc[split:].reset_index(drop=True)
    y_train = df[label_col].iloc[:split].reset_index(drop=True)
    y_test = df[label_col].iloc[split:].reset_index(drop=True)

    logger.info(
        "load_synthetic('%s') — train=%d, test=%d, features=%d",
        stream_name,
        len(X_train),
        len(X_test),
        len(feature_cols),
    )
    return X_train, X_test, y_train, y_test


# ======================================================================
# TabRed / HomeCreditDefault  (optional, graceful skip)
# ======================================================================


def load_tabred(
    csv_name: str = "homecredit-default.csv",
    target_col: str = "TARGET",
    train_ratio: float = 0.70,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series] | None:
    """
    Load the HomeCreditDefault dataset from data/ if present.

    This dataset is large (~300 K rows, ~120 features) and is optional.
    When the CSV is absent the function logs an informative warning and
    returns ``None`` — callers must handle the ``None`` case.

    Parameters
    ----------
    csv_name : str
        Filename inside data/ (default ``homecredit-default.csv``).
    target_col : str
        Name of the binary target column (default ``TARGET``).
    train_ratio : float
        Temporal split ratio (default 0.70).

    Returns
    -------
    tuple or None
        (X_train, X_test, y_train, y_test) on success, ``None`` if absent.
    """
    csv_path = _DATA_DIR / csv_name
    if not csv_path.exists():
        logger.warning(
            "HomeCreditDefault dataset not found at %s — skipping. "
            "Download from Kaggle and place the CSV in data/ to enable it.",
            csv_path,
        )
        return None

    df = pd.read_csv(csv_path)

    if target_col not in df.columns:
        logger.error(
            "Target column '%s' not found in %s. Available: %s",
            target_col,
            csv_name,
            list(df.columns[:10]),
        )
        return None

    # Drop non-numeric columns except target, fill missing with median
    feature_cols = [
        c
        for c in df.select_dtypes(include=[np.number]).columns
        if c != target_col
    ]
    X = df[feature_cols].fillna(df[feature_cols].median())
    y = df[target_col].astype(int)

    split = int(len(df) * train_ratio)
    X_train = X.iloc[:split].reset_index(drop=True)
    X_test = X.iloc[split:].reset_index(drop=True)
    y_train = y.iloc[:split].reset_index(drop=True)
    y_test = y.iloc[split:].reset_index(drop=True)

    logger.info(
        "load_tabred — train=%d, test=%d, features=%d",
        len(X_train),
        len(X_test),
        len(feature_cols),
    )
    return X_train, X_test, y_train, y_test


# ======================================================================
# Unified dataset loader
# ======================================================================


def get_dataset(
    name: str,
    **kwargs,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series] | None:
    """
    Unified loader that dispatches to the appropriate dataset function.

    Parameters
    ----------
    name : str
        Dataset identifier: ``elec2``, ``sine1``, ``stagger``, ``led``,
        ``mixed``, or ``tabred``.
    **kwargs
        Forwarded to the underlying loader (e.g. ``train_ratio``).

    Returns
    -------
    tuple or None
        (X_train, X_test, y_train, y_test), or ``None`` for missing optional datasets.

    Raises
    ------
    ValueError
        For unrecognised dataset names.
    """
    loaders = {
        "elec2": load_elec2_split,
        "sine1": lambda **kw: load_synthetic("sine1", **kw),
        "stagger": lambda **kw: load_synthetic("stagger", **kw),
        "led": lambda **kw: load_synthetic("led", **kw),
        "mixed": lambda **kw: load_synthetic("mixed", **kw),
        "tabred": load_tabred,
    }
    if name not in loaders:
        raise ValueError(
            f"Unknown dataset '{name}'. Choose from: {list(loaders.keys())}"
        )
    try:
        return loaders[name](**kwargs)
    except FileNotFoundError as exc:
        logger.warning("Dataset '%s' unavailable: %s", name, exc)
        return None
