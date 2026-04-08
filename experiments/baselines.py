"""
DriftScope — Baseline Drift Detectors
======================================
Three baseline approaches used to benchmark DriftScope (DSI method).

Baseline 1 — Accuracy Monitor
    Trains a model on the reference window and tracks AUC per sliding
    window.  An alert fires when AUC drops by more than a fixed threshold
    relative to the reference AUC.

Baseline 2 — PSI-Only Monitor
    Alerts when mean Population Stability Index across features exceeds
    the conventional threshold of 0.2.

Baseline 3 — Static Statistical Report (Evidently-style)
    Computes summary statistics (mean, std, % drift) per window and
    flags windows where more than 50 % of features show PSI > 0.1.

All three return the same metric dict structure as DriftEngine for
direct comparison in run_experiment.py.
"""

import logging
import time
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

logger = logging.getLogger(__name__)


# ======================================================================
# Shared helpers
# ======================================================================


def _psi_per_feature(
    reference: pd.DataFrame, current: pd.DataFrame, bins: int = 10
) -> dict[str, float]:
    """
    Compute PSI for each numeric feature.

    Parameters
    ----------
    reference : pd.DataFrame
        Reference window feature data.
    current : pd.DataFrame
        Incoming window feature data.
    bins : int
        Number of quantile-based histogram bins.

    Returns
    -------
    dict[str, float]
        Mapping feature_name → PSI value.
    """
    psi_scores: dict[str, float] = {}
    numeric_cols = reference.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        ref_vals = reference[col].dropna().values
        cur_vals = current[col].dropna().values

        if len(ref_vals) == 0 or len(cur_vals) == 0:
            psi_scores[col] = 0.0
            continue

        breakpoints = np.unique(
            np.nanpercentile(ref_vals, np.linspace(0, 100, bins + 1))
        )
        if len(breakpoints) < 2:
            psi_scores[col] = 0.0
            continue

        ref_cnt, _ = np.histogram(ref_vals, bins=breakpoints)
        cur_cnt, _ = np.histogram(cur_vals, bins=breakpoints)

        ref_pct = np.where(ref_cnt == 0, 1e-4, ref_cnt / max(len(ref_vals), 1))
        cur_pct = np.where(cur_cnt == 0, 1e-4, cur_cnt / max(len(cur_vals), 1))
        psi = float(
            np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct + 1e-10))
        )
        psi_scores[col] = max(0.0, psi)

    return psi_scores


def _sliding_windows(
    data: pd.DataFrame, window_size: int, stride: int
) -> list[tuple[int, int, pd.DataFrame]]:
    """
    Yield (start, end, window_df) tuples for a sliding-window scan.

    Parameters
    ----------
    data : pd.DataFrame
        Full feature dataset.
    window_size : int
        Number of rows per window.
    stride : int
        Step between consecutive window starts.

    Returns
    -------
    list[tuple[int, int, pd.DataFrame]]
    """
    windows = []
    start = 0
    while start + window_size <= len(data):
        windows.append((start, start + window_size, data.iloc[start : start + window_size]))
        start += stride
    return windows


# ======================================================================
# Baseline 1 — Accuracy Monitor
# ======================================================================


class AccuracyMonitor:
    """
    Baseline 1: monitor model performance (AUC) per sliding window.

    An alert fires when the window AUC drops more than ``drop_threshold``
    below the reference AUC computed on the training set.
    """

    def __init__(
        self,
        model,
        reference_X: pd.DataFrame,
        reference_y: pd.Series,
        window_size: int = 1000,
        stride: int = 500,
        drop_threshold: float = 0.05,
    ) -> None:
        """
        Parameters
        ----------
        model : fitted sklearn-compatible classifier with predict_proba.
        reference_X : pd.DataFrame
            Feature data from the reference period.
        reference_y : pd.Series
            Labels for the reference period.
        window_size : int
            Window size in samples.
        stride : int
            Step between windows.
        drop_threshold : float
            Minimum AUC drop (relative to reference AUC) to trigger an alert.
        """
        self.model = model
        self.reference_X = reference_X
        self.reference_y = reference_y
        self.window_size = window_size
        self.stride = stride
        self.drop_threshold = drop_threshold

        ref_proba = model.predict_proba(reference_X)[:, 1]
        self.reference_auc = float(roc_auc_score(reference_y, ref_proba))
        logger.info(
            "AccuracyMonitor — reference AUC=%.4f, drop_threshold=%.2f",
            self.reference_auc,
            drop_threshold,
        )

    def run(
        self,
        test_X: pd.DataFrame,
        test_y: pd.Series,
    ) -> list[dict]:
        """
        Slide windows over (test_X, test_y) and compute AUC per window.

        Parameters
        ----------
        test_X : pd.DataFrame
            Test feature data.
        test_y : pd.Series
            Test labels aligned with test_X.

        Returns
        -------
        list[dict]
            One dict per window: window_idx, start, end, center, auc, alert.
        """
        results: list[dict] = []
        windows = _sliding_windows(test_X, self.window_size, self.stride)

        for win_idx, (start, end, window_X) in enumerate(windows):
            t0 = time.perf_counter()
            window_y = test_y.iloc[start:end]

            if window_y.nunique() < 2:
                auc = self.reference_auc
            else:
                proba = self.model.predict_proba(window_X)[:, 1]
                auc = float(roc_auc_score(window_y, proba))

            latency_ms = (time.perf_counter() - t0) * 1000
            alert = bool((self.reference_auc - auc) > self.drop_threshold)

            results.append(
                {
                    "window_idx": win_idx,
                    "start": start,
                    "end": end,
                    "center": start + self.window_size // 2,
                    "auc": auc,
                    "alert": alert,
                    "latency_ms": latency_ms,
                    "method": "AccuracyMonitor",
                }
            )
            if alert:
                logger.warning(
                    "AccuracyMonitor ALERT — window %d, AUC=%.4f (ref=%.4f)",
                    win_idx,
                    auc,
                    self.reference_auc,
                )

        logger.info(
            "AccuracyMonitor — %d windows, %d alerts",
            len(results),
            sum(r["alert"] for r in results),
        )
        return results


# ======================================================================
# Baseline 2 — PSI-Only Monitor
# ======================================================================


class PSIMonitor:
    """
    Baseline 2: alert when mean PSI across features exceeds 0.2.

    PSI > 0.2 is the standard threshold indicating significant
    population shift in credit-risk and production ML monitoring.
    """

    def __init__(
        self,
        reference_X: pd.DataFrame,
        window_size: int = 1000,
        stride: int = 500,
        threshold: float = 0.20,
    ) -> None:
        """
        Parameters
        ----------
        reference_X : pd.DataFrame
            Feature data from the reference (stable) period.
        window_size : int
            Window size in samples.
        stride : int
            Step between windows.
        threshold : float
            Mean PSI threshold above which an alert is raised (default 0.2).
        """
        self.reference_X = reference_X
        self.window_size = window_size
        self.stride = stride
        self.threshold = threshold
        logger.info(
            "PSIMonitor — features=%d, threshold=%.2f",
            len(reference_X.columns),
            threshold,
        )

    def run(self, test_X: pd.DataFrame) -> list[dict]:
        """
        Slide windows over test_X and compute mean PSI per window.

        Parameters
        ----------
        test_X : pd.DataFrame
            Test feature data.

        Returns
        -------
        list[dict]
            One dict per window: window_idx, start, end, center, mean_psi,
            alert, per_feature_psi.
        """
        results: list[dict] = []
        windows = _sliding_windows(test_X, self.window_size, self.stride)

        for win_idx, (start, end, window_X) in enumerate(windows):
            t0 = time.perf_counter()
            psi_scores = _psi_per_feature(self.reference_X, window_X)
            mean_psi = float(np.mean(list(psi_scores.values())))
            latency_ms = (time.perf_counter() - t0) * 1000
            alert = bool(mean_psi > self.threshold)

            results.append(
                {
                    "window_idx": win_idx,
                    "start": start,
                    "end": end,
                    "center": start + self.window_size // 2,
                    "mean_psi": mean_psi,
                    "alert": alert,
                    "per_feature_psi": psi_scores,
                    "latency_ms": latency_ms,
                    "method": "PSIMonitor",
                }
            )
            if alert:
                logger.warning(
                    "PSIMonitor ALERT — window %d, mean_PSI=%.4f",
                    win_idx,
                    mean_psi,
                )

        logger.info(
            "PSIMonitor — %d windows, %d alerts",
            len(results),
            sum(r["alert"] for r in results),
        )
        return results


# ======================================================================
# Baseline 3 — Static Statistical Report (Evidently-style)
# ======================================================================


class StatisticalReporter:
    """
    Baseline 3: Evidently-style static statistical drift report.

    For each sliding window computes per-feature statistics
    (mean, std, PSI) and raises an alert when more than 50 % of features
    show PSI > 0.1 (the "minor instability" threshold).
    """

    def __init__(
        self,
        reference_X: pd.DataFrame,
        window_size: int = 1000,
        stride: int = 500,
        psi_minor_threshold: float = 0.10,
        feature_alarm_fraction: float = 0.50,
    ) -> None:
        """
        Parameters
        ----------
        reference_X : pd.DataFrame
            Reference feature data.
        window_size : int
            Window size in samples.
        stride : int
            Step between windows.
        psi_minor_threshold : float
            PSI value above which a single feature is considered drifted.
        feature_alarm_fraction : float
            Fraction of features that must be drifted to raise an alert.
        """
        self.reference_X = reference_X
        self.window_size = window_size
        self.stride = stride
        self.psi_minor_threshold = psi_minor_threshold
        self.feature_alarm_fraction = feature_alarm_fraction

        ref_num = reference_X.select_dtypes(include=[np.number])
        self.ref_mean = ref_num.mean()
        self.ref_std = ref_num.std()
        logger.info(
            "StatisticalReporter — features=%d, psi_minor=%.2f, alarm_frac=%.2f",
            len(ref_num.columns),
            psi_minor_threshold,
            feature_alarm_fraction,
        )

    def run(self, test_X: pd.DataFrame) -> list[dict]:
        """
        Generate a statistical drift report for each sliding window.

        Parameters
        ----------
        test_X : pd.DataFrame
            Test feature data.

        Returns
        -------
        list[dict]
            One dict per window with full statistical summary and alert flag.
        """
        results: list[dict] = []
        windows = _sliding_windows(test_X, self.window_size, self.stride)
        n_features = len(self.ref_mean)

        for win_idx, (start, end, window_X) in enumerate(windows):
            t0 = time.perf_counter()
            win_num = window_X.select_dtypes(include=[np.number])
            psi_scores = _psi_per_feature(self.reference_X, window_X)

            win_mean = win_num.mean()
            win_std = win_num.std()

            mean_shift = (win_mean - self.ref_mean).abs().mean()
            std_shift = (win_std - self.ref_std).abs().mean()

            n_drifted = sum(v > self.psi_minor_threshold for v in psi_scores.values())
            drift_fraction = n_drifted / max(n_features, 1)
            mean_psi = float(np.mean(list(psi_scores.values())))
            latency_ms = (time.perf_counter() - t0) * 1000

            alert = bool(drift_fraction > self.feature_alarm_fraction)

            results.append(
                {
                    "window_idx": win_idx,
                    "start": start,
                    "end": end,
                    "center": start + self.window_size // 2,
                    "mean_psi": mean_psi,
                    "n_drifted_features": n_drifted,
                    "drift_fraction": float(drift_fraction),
                    "mean_shift": float(mean_shift),
                    "std_shift": float(std_shift),
                    "alert": alert,
                    "latency_ms": latency_ms,
                    "method": "StatisticalReporter",
                }
            )
            if alert:
                logger.warning(
                    "StatisticalReporter ALERT — window %d, "
                    "%.0f%% features drifted (PSI > %.2f)",
                    win_idx,
                    100 * drift_fraction,
                    self.psi_minor_threshold,
                )

        logger.info(
            "StatisticalReporter — %d windows, %d alerts",
            len(results),
            sum(r["alert"] for r in results),
        )
        return results
