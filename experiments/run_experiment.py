"""
DriftScope — Experiment Runner
================================
Runs the full DriftScope evaluation pipeline across all available datasets,
compares against three baselines, and saves all metrics to CSV / PNG.

Usage
-----
    python experiments/run_experiment.py

Outputs (written to results/)
------------------------------
    experiment_results.csv   — per-window metrics for all methods
    summary_metrics.csv      — aggregated Precision / Recall / F1 / FAR per method
    dsi_<dataset>.png        — DSI timeline plot for each dataset
"""

import ast
import logging
import sys
import time
from pathlib import Path

# Ensure the project root is on sys.path
_PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe for scripts
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, f1_score
from xgboost import XGBClassifier

from data.loader import get_dataset, load_synthetic
from data.synthetic import generate_all
from experiments.baselines import AccuracyMonitor, PSIMonitor, StatisticalReporter
from modules.drift_engine import DriftEngine
from modules.shap_tracker import SHAPTracker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

_RESULTS_DIR = _PROJECT_ROOT / "results"
_DATA_DIR = _PROJECT_ROOT / "data"

WINDOW_SIZE = 1000
STRIDE = 500
SHAP_SAMPLE = 200

# Synthetic datasets: use 30 % for training so the test set contains both
# pre-drift (for calibration) and post-drift windows.  Using 50 % puts the
# drift right at the train/test boundary, leaving no stable test windows.
SYNTHETIC_TRAIN_RATIO = 0.30
SYNTHETIC_DATASETS = {"sine1", "stagger", "led", "mixed"}

XGB_PARAMS = {
    "n_estimators": 100,
    "max_depth": 4,
    "learning_rate": 0.1,
    "random_state": 42,
    "eval_metric": "logloss",
    "tree_method": "hist",
    "device": "cpu",
    "enable_categorical": True,   # required for category-dtype columns (e.g. 'day')
}


# ======================================================================
# Helpers
# ======================================================================


def _ensure_results_dir() -> None:
    """Create results/ directory if it does not exist."""
    _RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _train_xgb(X_train: pd.DataFrame, y_train: pd.Series) -> XGBClassifier:
    """
    Fit an XGBClassifier on the reference window.

    Parameters
    ----------
    X_train : pd.DataFrame
        Feature data for training.
    y_train : pd.Series
        Binary labels for training.

    Returns
    -------
    XGBClassifier
        Fitted model.
    """
    model = XGBClassifier(**XGB_PARAMS)
    model.fit(X_train, y_train, verbose=False)
    logger.info("XGBoost trained — n_features=%d", X_train.shape[1])
    return model


def _compute_auc_f1_per_window(
    model: XGBClassifier,
    test_X: pd.DataFrame,
    test_y: pd.Series,
    window_size: int,
    stride: int,
) -> list[dict]:
    """
    Evaluate model performance (AUC + F1) in each sliding window.

    Parameters
    ----------
    model : XGBClassifier
        Trained classifier.
    test_X : pd.DataFrame
        Test feature data.
    test_y : pd.Series
        Test labels.
    window_size : int
    stride : int

    Returns
    -------
    list[dict]
        One dict per window: window_idx, start, end, auc, f1.
    """
    results = []
    start = 0
    idx = 0
    n = len(test_X)

    while start + window_size <= n:
        end = start + window_size
        X_w = test_X.iloc[start:end]
        y_w = test_y.iloc[start:end]

        if y_w.nunique() < 2:
            auc = 0.5
            f1 = 0.0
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
                "center": start + window_size // 2,
                "auc": auc,
                "f1": f1,
            }
        )
        start += stride
        idx += 1

    return results


def _measure_resource_usage(fn, *args, **kwargs):
    """
    Run *fn* and measure wall-clock latency and peak memory usage.

    Parameters
    ----------
    fn : callable
        Function to profile.
    *args, **kwargs
        Forwarded to *fn*.

    Returns
    -------
    tuple
        (result, latency_ms, peak_memory_mb, cpu_percent)
    """
    process = psutil.Process()
    mem_before = process.memory_info().rss / 1024 ** 2
    cpu_before = process.cpu_percent(interval=None)

    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    mem_after = process.memory_info().rss / 1024 ** 2
    cpu_after = process.cpu_percent(interval=None)

    peak_mb = mem_after - mem_before
    cpu_pct = (cpu_before + cpu_after) / 2.0
    return result, elapsed_ms, peak_mb, cpu_pct


def _load_drift_positions(stream_name: str) -> list[int]:
    """
    Read ground-truth drift positions from data/drift_positions.csv.

    Parameters
    ----------
    stream_name : str
        Stream identifier (e.g. "sine1").

    Returns
    -------
    list[int]
        List of known drift positions, empty list if unavailable.
    """
    pos_csv = _DATA_DIR / "drift_positions.csv"
    if not pos_csv.exists():
        return []
    df = pd.read_csv(pos_csv)
    row = df[df["stream"] == stream_name]
    if row.empty:
        return []
    return ast.literal_eval(row.iloc[0]["drift_positions"])


def _spearman_fdcs(
    fdcs_matrix: pd.DataFrame,
    model: XGBClassifier,
    drift_window_idx: int,
) -> float:
    """
    Compute Spearman rank correlation between FDCS feature ranking
    and XGBoost feature importance at a drift window.

    Parameters
    ----------
    fdcs_matrix : pd.DataFrame
        F×T FDCS matrix from SHAPTracker.
    model : XGBClassifier
        Fitted model providing feature_importances_.
    drift_window_idx : int
        Window index to query from fdcs_matrix.

    Returns
    -------
    float
        Spearman ρ in [-1, 1], or NaN if computation fails.
    """
    col = f"W{drift_window_idx}"
    if col not in fdcs_matrix.columns:
        return float("nan")

    fdcs_vals = fdcs_matrix[col].values
    fi_vals = model.feature_importances_

    # Align by feature order (fdcs_matrix index == feature names)
    feat_names = list(fdcs_matrix.index)
    if len(feat_names) != len(fi_vals):
        return float("nan")

    rho, _ = spearmanr(fdcs_vals, fi_vals)
    return float(rho)


# ======================================================================
# Per-dataset experiment
# ======================================================================


def run_dataset_experiment(
    dataset_name: str,
    ground_truth_positions: list[int],
) -> list[dict]:
    """
    Run the full DriftScope pipeline + 3 baselines on one dataset.

    Parameters
    ----------
    dataset_name : str
        One of: elec2, sine1, stagger, led, mixed.
    ground_truth_positions : list[int]
        Known drift positions in sample-index space.

    Returns
    -------
    list[dict]
        Per-window metric rows for all methods combined.
    """
    logger.info("=" * 60)
    logger.info("Dataset: %s", dataset_name)
    logger.info("=" * 60)

    # Use a smaller training ratio for synthetic data so the test set
    # includes pre-drift windows (for meaningful auto-calibration).
    is_synthetic = dataset_name in SYNTHETIC_DATASETS
    train_ratio = SYNTHETIC_TRAIN_RATIO if is_synthetic else 0.70

    splits = get_dataset(dataset_name, train_ratio=train_ratio)
    if splits is None:
        logger.warning("Skipping '%s' — dataset unavailable.", dataset_name)
        return []

    X_train, X_test, y_train, y_test = splits
    test_offset = len(X_train)  # test windows are 0-indexed from this offset
    logger.info(
        "Loaded — train=%d, test=%d, features=%d, test_offset=%d",
        len(X_train),
        len(X_test),
        X_train.shape[1],
        test_offset,
    )

    # Convert global stream drift positions to test-local coordinates.
    # engine_results use test-local centers; gt must match.
    gt_local = [
        p - test_offset
        for p in ground_truth_positions
        if p >= test_offset
    ]
    logger.info(
        "Ground truth: global=%s  →  test-local=%s",
        ground_truth_positions,
        gt_local,
    )

    # Train reference model
    model = _train_xgb(X_train, y_train)

    # ----------------------------------------------------------------
    # DriftScope — DriftEngine
    # ----------------------------------------------------------------
    engine = DriftEngine(
        reference_data=X_train,
        window_size=WINDOW_SIZE,
        stride=STRIDE,
    )

    engine_results, latency_ms, peak_mb, cpu_pct = _measure_resource_usage(
        engine.run_windows, X_test
    )

    per_window_latency = latency_ms / max(len(engine_results), 1)
    logger.info(
        "DriftEngine — %d windows, %.1f ms total, %.1f ms/window, %.1f MB peak",
        len(engine_results),
        latency_ms,
        per_window_latency,
        peak_mb,
    )

    # Evaluation vs ground truth (test-local coordinates)
    det_metrics = DriftEngine.evaluate_detection(
        engine_results, gt_local, tolerance=WINDOW_SIZE
    )
    logger.info(
        "DriftScope detection — P=%.3f R=%.3f F1=%.3f FAR=%.3f",
        det_metrics["precision"],
        det_metrics["recall"],
        det_metrics["f1"],
        det_metrics["false_alarm_rate"],
    )

    # ----------------------------------------------------------------
    # SHAPTracker — FDCS matrix
    # ----------------------------------------------------------------
    tracker = SHAPTracker(model, X_train, sample_size=SHAP_SAMPLE)
    windows_X = [X_test.iloc[r["start"]:r["end"]] for r in engine_results]
    fdcs_matrix, top_features = tracker.compute_fdcs_matrix(windows_X, top_k=10)

    # Spearman ρ at first detected drift window (if any)
    first_drift_idx = next(
        (r["window_idx"] for r in engine_results if r["alert"]), None
    )
    spearman_rho = float("nan")
    if first_drift_idx is not None:
        spearman_rho = _spearman_fdcs(fdcs_matrix, model, first_drift_idx)
    logger.info("Spearman ρ (FDCS vs XGB importance): %.4f", spearman_rho)

    # ----------------------------------------------------------------
    # Performance overlay (AUC / F1 per window)
    # ----------------------------------------------------------------
    perf_per_window = _compute_auc_f1_per_window(
        model, X_test, y_test, WINDOW_SIZE, STRIDE
    )

    # ----------------------------------------------------------------
    # Baselines
    # ----------------------------------------------------------------
    am = AccuracyMonitor(model, X_train, y_train, WINDOW_SIZE, STRIDE)
    am_results, am_lat, *_ = _measure_resource_usage(am.run, X_test, y_test)
    am_metrics = DriftEngine.evaluate_detection(
        am_results, gt_local, WINDOW_SIZE
    )

    psi_mon = PSIMonitor(X_train, WINDOW_SIZE, STRIDE)
    psi_results, psi_lat, *_ = _measure_resource_usage(psi_mon.run, X_test)
    psi_metrics = DriftEngine.evaluate_detection(
        psi_results, gt_local, WINDOW_SIZE
    )

    stat_rep = StatisticalReporter(X_train, WINDOW_SIZE, STRIDE)
    stat_results, stat_lat, *_ = _measure_resource_usage(stat_rep.run, X_test)
    stat_metrics = DriftEngine.evaluate_detection(
        stat_results, gt_local, WINDOW_SIZE
    )

    logger.info(
        "Baseline1(AM)  — P=%.3f R=%.3f F1=%.3f",
        am_metrics["precision"],
        am_metrics["recall"],
        am_metrics["f1"],
    )
    logger.info(
        "Baseline2(PSI) — P=%.3f R=%.3f F1=%.3f",
        psi_metrics["precision"],
        psi_metrics["recall"],
        psi_metrics["f1"],
    )
    logger.info(
        "Baseline3(Stat)— P=%.3f R=%.3f F1=%.3f",
        stat_metrics["precision"],
        stat_metrics["recall"],
        stat_metrics["f1"],
    )

    # ----------------------------------------------------------------
    # Build result rows
    # ----------------------------------------------------------------
    perf_lookup = {r["window_idx"]: r for r in perf_per_window}
    rows: list[dict] = []

    for r in engine_results:
        wi = r["window_idx"]
        perf = perf_lookup.get(wi, {})
        rows.append(
            {
                "dataset": dataset_name,
                "method": "DriftScope",
                "window_idx": wi,
                "start": r["start"],
                "end": r["end"],
                "center": r["center"],
                "dsi": r["dsi"],
                "psi": r["psi"],
                "ks": r["ks"],
                "kld": r["kld"],
                "mmd": r["mmd"],
                "alert": r["alert"],
                "auc": perf.get("auc", float("nan")),
                "f1_score": perf.get("f1", float("nan")),
                "precision": det_metrics["precision"],
                "recall": det_metrics["recall"],
                "detection_f1": det_metrics["f1"],
                "false_alarm_rate": det_metrics["false_alarm_rate"],
                "spearman_rho": spearman_rho,
                "latency_ms": per_window_latency,
                "peak_memory_mb": peak_mb,
                "cpu_pct": cpu_pct,
            }
        )

    for bl_results, bl_name, bl_lat, bl_metrics in [
        (am_results, "Baseline1_AccuracyMonitor", am_lat, am_metrics),
        (psi_results, "Baseline2_PSIOnly", psi_lat, psi_metrics),
        (stat_results, "Baseline3_StatReport", stat_lat, stat_metrics),
    ]:
        per_w_lat = bl_lat / max(len(bl_results), 1)
        for r in bl_results:
            rows.append(
                {
                    "dataset": dataset_name,
                    "method": bl_name,
                    "window_idx": r["window_idx"],
                    "start": r["start"],
                    "end": r["end"],
                    "center": r["center"],
                    "dsi": r.get("mean_psi", r.get("auc", float("nan"))),
                    "psi": r.get("mean_psi", float("nan")),
                    "ks": float("nan"),
                    "kld": float("nan"),
                    "mmd": float("nan"),
                    "alert": r["alert"],
                    "auc": r.get("auc", float("nan")),
                    "f1_score": float("nan"),
                    "precision": bl_metrics["precision"],
                    "recall": bl_metrics["recall"],
                    "detection_f1": bl_metrics["f1"],
                    "false_alarm_rate": bl_metrics["false_alarm_rate"],
                    "spearman_rho": float("nan"),
                    "latency_ms": per_w_lat,
                    "peak_memory_mb": float("nan"),
                    "cpu_pct": float("nan"),
                }
            )

    # ----------------------------------------------------------------
    # DSI timeline plot
    # ----------------------------------------------------------------
    _save_dsi_plot(dataset_name, engine_results, ground_truth_positions)

    return rows


# ======================================================================
# Plotting
# ======================================================================


def _save_dsi_plot(
    dataset_name: str,
    engine_results: list[dict],
    ground_truth_positions: list[int],
) -> None:
    """
    Save a DSI timeline plot to results/dsi_<dataset>.png.

    Parameters
    ----------
    dataset_name : str
        Used for the filename and plot title.
    engine_results : list[dict]
        Output of DriftEngine.run_windows().
    ground_truth_positions : list[int]
        Known drift positions to mark as vertical lines.
    """
    centers = [r["center"] for r in engine_results]
    dsi_vals = [r["dsi"] for r in engine_results]
    alerts = [r["alert"] for r in engine_results]

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(centers, dsi_vals, color="#1f77b4", linewidth=1.5, label="DSI")
    ax.axhline(
        y=engine_results[0]["dsi"] if engine_results else 0.5,
        color="red",
        linestyle="--",
        linewidth=1,
        label=f"τ = {0.5}",
    )

    # Highlight alert windows
    for r in engine_results:
        if r["alert"]:
            ax.axvspan(r["start"], r["end"], alpha=0.15, color="red")

    # Ground truth positions
    for pos in ground_truth_positions:
        ax.axvline(x=pos, color="green", linestyle=":", linewidth=1.5, label="Ground truth")

    ax.set_xlabel("Sample index")
    ax.set_ylabel("DSI")
    ax.set_title(f"DriftScope — DSI Timeline [{dataset_name}]")

    # Deduplicate legend entries
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc="upper right")

    plt.tight_layout()
    out_path = _RESULTS_DIR / f"dsi_{dataset_name}.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("DSI plot saved → %s", out_path)


# ======================================================================
# Summary table
# ======================================================================


def _build_summary(all_rows: list[dict]) -> pd.DataFrame:
    """
    Aggregate per-window results into a per-method summary table.

    Parameters
    ----------
    all_rows : list[dict]
        Combined rows from all dataset experiments.

    Returns
    -------
    pd.DataFrame
        One row per (dataset, method) with aggregated metrics.
    """
    df = pd.DataFrame(all_rows)
    agg_cols = {
        "precision": "first",
        "recall": "first",
        "detection_f1": "first",
        "false_alarm_rate": "first",
        "spearman_rho": "first",
        "latency_ms": "mean",
        "peak_memory_mb": "mean",
        "cpu_pct": "mean",
        "auc": "mean",
    }
    summary = (
        df.groupby(["dataset", "method"]).agg(agg_cols).reset_index()
    )
    return summary


# ======================================================================
# Main entry point
# ======================================================================


def main() -> None:
    """
    Orchestrate all experiments and persist results.

    Steps
    -----
    1. Ensure synthetic streams exist (generate if missing).
    2. Run DriftScope + baselines on each available dataset.
    3. Save per-window CSV and summary CSV to results/.
    4. Save DSI plots to results/.
    """
    _ensure_results_dir()

    # Generate synthetic streams if not already present
    streams = ["sine1", "stagger", "led", "mixed"]
    missing = [s for s in streams if not (_DATA_DIR / f"{s}.csv").exists()]
    if missing:
        logger.info("Generating missing synthetic streams: %s", missing)
        generate_all()

    # Map dataset → ground truth drift positions
    datasets_and_gt: dict[str, list[int]] = {
        "elec2": [27_550],   # well-documented drift point in literature
        "sine1": _load_drift_positions("sine1"),
        "stagger": _load_drift_positions("stagger"),
        "led": _load_drift_positions("led"),
        "mixed": _load_drift_positions("mixed"),
    }

    all_rows: list[dict] = []

    for dataset_name, gt_positions in datasets_and_gt.items():
        try:
            rows = run_dataset_experiment(dataset_name, gt_positions)
            all_rows.extend(rows)
        except Exception as exc:
            logger.error("Error on dataset '%s': %s", dataset_name, exc, exc_info=True)

    if not all_rows:
        logger.error("No experiment results collected — check dataset availability.")
        return

    # Save per-window results
    results_df = pd.DataFrame(all_rows)
    results_path = _RESULTS_DIR / "experiment_results.csv"
    results_df.to_csv(results_path, index=False)
    logger.info("Per-window results saved → %s  (%d rows)", results_path, len(results_df))

    # Save summary
    summary_df = _build_summary(all_rows)
    summary_path = _RESULTS_DIR / "summary_metrics.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info("Summary metrics saved → %s", summary_path)

    # Print summary table
    print("\n" + "=" * 80)
    print("EXPERIMENT SUMMARY")
    print("=" * 80)
    print(
        summary_df[
            ["dataset", "method", "precision", "recall", "detection_f1",
             "false_alarm_rate", "latency_ms", "auc"]
        ].to_string(index=False)
    )
    print("=" * 80)


def _load_drift_positions(stream_name: str) -> list[int]:
    """
    Load ground-truth drift positions for a synthetic stream.

    Parameters
    ----------
    stream_name : str

    Returns
    -------
    list[int]
    """
    pos_csv = _DATA_DIR / "drift_positions.csv"
    if not pos_csv.exists():
        return []
    df = pd.read_csv(pos_csv)
    row = df[df["stream"] == stream_name]
    if row.empty:
        return []
    return ast.literal_eval(row.iloc[0]["drift_positions"])


if __name__ == "__main__":
    main()
