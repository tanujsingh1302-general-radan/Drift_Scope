"""
DriftScope — Main Application Entry Point
==========================================
Loads data, trains the reference model, runs the full drift-detection
and SHAP-attribution pipeline, then starts the Plotly Dash dashboard
on http://localhost:8050.

Usage
-----
    python app.py

The first run may take 1–3 minutes while SHAP values are computed
for all windows.  Results are cached to results/precomputed_cache.pkl
so that subsequent runs start in seconds.
"""

import logging
import pickle
import sys
import time
from pathlib import Path

# ── Ensure project root is on sys.path ────────────────────────────────
_ROOT = Path(__file__).parent
sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
from dash import Dash
from sklearn.metrics import f1_score, roc_auc_score
from xgboost import XGBClassifier

from data.loader import load_elec2_split
from modules import DriftEngine, SHAPTracker
from modules import dashboard

# ======================================================================
# Logging
# ======================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# ======================================================================
# Configuration
# ======================================================================

WINDOW_SIZE = 1000
STRIDE = 500
SHAP_SAMPLE = 200
DSI_TAU = 0.5
DATASET_NAME = "elec2"
CACHE_PATH = _ROOT / "results" / "precomputed_cache.pkl"

XGB_PARAMS: dict = {
    "n_estimators": 150,
    "max_depth": 4,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "eval_metric": "logloss",
    "tree_method": "hist",
    "device": "cpu",
    "enable_categorical": True,   # required for category-dtype columns (e.g. 'day')
}


# ======================================================================
# Pipeline helpers
# ======================================================================


def _train_model(X_train: pd.DataFrame, y_train: pd.Series) -> XGBClassifier:
    """
    Fit an XGBClassifier on the reference window.

    Parameters
    ----------
    X_train : pd.DataFrame
        Feature data for the reference (stable) period.
    y_train : pd.Series
        Binary labels for the reference period.

    Returns
    -------
    XGBClassifier
        Fitted classifier.
    """
    logger.info("Training XGBoost on reference window (%d samples)…", len(X_train))
    t0 = time.perf_counter()
    model = XGBClassifier(**XGB_PARAMS)
    model.fit(X_train, y_train, verbose=False)
    logger.info("Training done in %.2f s", time.perf_counter() - t0)
    return model


def _compute_performance(
    model: XGBClassifier,
    test_X: pd.DataFrame,
    test_y: pd.Series,
) -> list[dict]:
    """
    Compute AUC and F1 for each sliding window of (test_X, test_y).

    Parameters
    ----------
    model : XGBClassifier
        Fitted classifier.
    test_X : pd.DataFrame
    test_y : pd.Series

    Returns
    -------
    list[dict]
        One dict per window: window_idx, center, auc, f1.
    """
    results = []
    start = 0
    idx = 0
    n = len(test_X)

    while start + WINDOW_SIZE <= n:
        end = start + WINDOW_SIZE
        X_w = test_X.iloc[start:end]
        y_w = test_y.iloc[start:end]

        if y_w.nunique() < 2:
            auc, f1 = 0.5, 0.0
        else:
            proba = model.predict_proba(X_w)[:, 1]
            pred = (proba >= 0.5).astype(int)
            auc = float(roc_auc_score(y_w, proba))
            f1 = float(f1_score(y_w, pred, zero_division=0))

        results.append(
            {
                "window_idx": idx,
                "start": start,
                "end": end,
                "center": start + WINDOW_SIZE // 2,
                "auc": auc,
                "f1": f1,
            }
        )
        start += STRIDE
        idx += 1

    return results


def run_pipeline() -> dict:
    """
    Execute the complete DriftScope pipeline.

    Steps
    -----
    1. Load and split the Electricity dataset.
    2. Train XGBoost on the reference window.
    3. Run DriftEngine over all test windows.
    4. Run SHAPTracker to build the FDCS matrix.
    5. Compute AUC / F1 per window.
    6. Package all results into a precomputed dict.

    Returns
    -------
    dict
        Precomputed results for the dashboard.
    """
    logger.info("Loading dataset: %s", DATASET_NAME)
    X_train, X_test, y_train, y_test = load_elec2_split()

    model = _train_model(X_train, y_train)

    # --- Drift Engine ------------------------------------------------
    logger.info("Running DriftEngine (window=%d, stride=%d)…", WINDOW_SIZE, STRIDE)
    engine = DriftEngine(
        reference_data=X_train,
        window_size=WINDOW_SIZE,
        stride=STRIDE,
        tau=DSI_TAU,
    )
    t0 = time.perf_counter()
    windows = engine.run_windows(X_test)
    logger.info(
        "DriftEngine done — %d windows, %d alerts, %.1f s",
        len(windows),
        sum(w["alert"] for w in windows),
        time.perf_counter() - t0,
    )

    # --- SHAP Tracker ------------------------------------------------
    logger.info(
        "Running SHAPTracker (sample_size=%d, %d windows)…",
        SHAP_SAMPLE,
        len(windows),
    )
    tracker = SHAPTracker(model, X_train, sample_size=SHAP_SAMPLE)
    windows_X = [X_test.iloc[r["start"] : r["end"]] for r in windows]

    t0 = time.perf_counter()
    fdcs_matrix, top_features = tracker.compute_fdcs_matrix(windows_X, top_k=10)
    shap_windows = [tracker.compute_window_shap(wx) for wx in windows_X]
    logger.info("SHAPTracker done — %.1f s", time.perf_counter() - t0)

    # --- Performance per window -------------------------------------
    logger.info("Computing per-window AUC / F1…")
    performance = _compute_performance(model, X_test, y_test)

    precomputed = {
        "windows": windows,
        "fdcs_matrix": fdcs_matrix,
        "top_features": top_features,
        "shap_ref": tracker.phi_ref,
        "shap_windows": shap_windows,
        "feature_names": tracker.feature_names,
        "performance": performance,
        "tau": DSI_TAU,
        "dataset_name": DATASET_NAME,
    }

    return precomputed


def load_or_compute() -> dict:
    """
    Load cached precomputed results from disk, or run the full pipeline.

    The cache lives at ``results/precomputed_cache.pkl``.  Delete it to
    force a full recomputation on the next run.

    Returns
    -------
    dict
        Precomputed results for the dashboard.
    """
    (_ROOT / "results").mkdir(parents=True, exist_ok=True)

    if CACHE_PATH.exists():
        logger.info("Loading cached results from %s …", CACHE_PATH)
        try:
            with CACHE_PATH.open("rb") as fh:
                data = pickle.load(fh)
            logger.info(
                "Cache loaded — %d windows, dataset=%s",
                len(data.get("windows", [])),
                data.get("dataset_name", "?"),
            )
            return data
        except Exception as exc:
            logger.warning("Cache load failed (%s) — recomputing.", exc)

    logger.info("No cache found — running pipeline (this may take 2–4 minutes)…")
    data = run_pipeline()

    try:
        with CACHE_PATH.open("wb") as fh:
            pickle.dump(data, fh, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Results cached to %s", CACHE_PATH)
    except Exception as exc:
        logger.warning("Could not write cache: %s", exc)

    return data


# ======================================================================
# Dash application factory
# ======================================================================


def create_app(precomputed: dict) -> Dash:
    """
    Instantiate and configure the Dash application.

    Parameters
    ----------
    precomputed : dict
        Pre-computed drift pipeline results.

    Returns
    -------
    Dash
        Configured Dash app (not yet running).
    """
    app = Dash(
        __name__,
        title="DriftScope",
        suppress_callback_exceptions=True,
        meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
    )

    # Inject data into dashboard module and build layout
    dashboard.initialize(precomputed)
    app.layout = dashboard.build_layout(app)
    dashboard.register_callbacks(app)

    return app


# ======================================================================
# Entry point
# ======================================================================


def main() -> None:
    """Load data, build the Dash app, and start the development server."""
    logger.info("=" * 60)
    logger.info("DriftScope v1.0  —  starting on http://localhost:8050")
    logger.info("=" * 60)

    precomputed = load_or_compute()
    app = create_app(precomputed)

    logger.info("Dashboard ready.  Open http://localhost:8050 in your browser.")
    app.run(
        debug=False,
        host="0.0.0.0",
        port=8050,
        use_reloader=False,
    )


if __name__ == "__main__":
    main()
