"""
DriftScope — Module 1: Drift Detection Engine
==============================================
Detects concept drift using PSI, KS, KLD, and MMD statistics
aggregated into a Drift Severity Index (DSI).
"""

import logging
from itertools import product
from typing import Optional

import numpy as np
import pandas as pd
from scipy import special, stats
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)


class DriftEngine:
    """
    Sliding-window concept drift detector.

    Computes four complementary statistical measures per window:
      - PSI  : Population Stability Index
      - KS   : Kolmogorov-Smirnov two-sample statistic
      - KLD  : Kullback-Leibler Divergence (histogram approx.)
      - MMD  : Maximum Mean Discrepancy with RBF kernel

    Aggregates them into a Drift Severity Index (DSI):
        DSI = α·PSI_norm + β·KS_norm + γ·KLD_norm + δ·MMD_norm
    where α + β + γ + δ = 1.

    An alert is raised when DSI > tau (default 0.5).
    """

    # Sensible starting weights — re-tune via tune_weights()
    DEFAULT_WEIGHTS = {"alpha": 0.30, "beta": 0.25, "gamma": 0.25, "delta": 0.20}

    def __init__(
        self,
        reference_data: pd.DataFrame,
        window_size: int = 1000,
        stride: int = 500,
        tau: float = 0.5,
    ) -> None:
        """
        Parameters
        ----------
        reference_data : pd.DataFrame
            Numeric feature data from the reference (stable) period.
        window_size : int
            Number of samples per detection window.
        stride : int
            Step between consecutive window start positions.
        tau : float
            DSI alert threshold in [0, 1].
        """
        self.reference_data = reference_data.select_dtypes(include=[np.number]).copy()
        self.feature_cols = list(self.reference_data.columns)
        self.window_size = window_size
        self.stride = stride
        self.tau = tau
        self.weights = dict(self.DEFAULT_WEIGHTS)
        self._ref_stats = self._compute_reference_stats()
        logger.info(
            "DriftEngine initialised — features=%d, window=%d, stride=%d, tau=%.2f",
            len(self.feature_cols),
            window_size,
            stride,
            tau,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_reference_stats(self) -> dict:
        """Compute per-feature descriptive statistics over the reference window."""
        stats_out = {}
        for col in self.feature_cols:
            vals = self.reference_data[col].dropna()
            stats_out[col] = {
                "mean": float(vals.mean()),
                "std": float(vals.std()) + 1e-10,
                "min": float(vals.min()),
                "max": float(vals.max()),
            }
        return stats_out

    def _numeric_window(self, window_data: pd.DataFrame) -> pd.DataFrame:
        """Return only numeric feature columns from a window DataFrame."""
        return window_data.reindex(columns=self.feature_cols).select_dtypes(
            include=[np.number]
        )

    # ------------------------------------------------------------------
    # Core statistics
    # ------------------------------------------------------------------

    def compute_psi(
        self, current_data: pd.DataFrame, bins: int = 10
    ) -> tuple[float, dict]:
        """
        Compute Population Stability Index (PSI) for each numeric feature.

        PSI = Σ (actual_% − expected_%) × ln(actual_% / expected_%)

        A PSI > 0.2 conventionally indicates significant distribution shift.

        Parameters
        ----------
        current_data : pd.DataFrame
            Incoming window of feature data.
        bins : int
            Number of histogram bins (quantile-based on reference).

        Returns
        -------
        tuple[float, dict]
            (mean_PSI_across_features, per_feature_PSI_dict)
        """
        current = self._numeric_window(current_data)
        psi_scores: dict[str, float] = {}

        for col in self.feature_cols:
            ref_vals = self.reference_data[col].dropna().values
            cur_vals = current[col].dropna().values

            if len(cur_vals) == 0 or len(ref_vals) == 0:
                psi_scores[col] = 0.0
                continue

            breakpoints = np.unique(
                np.nanpercentile(ref_vals, np.linspace(0, 100, bins + 1))
            )
            if len(breakpoints) < 2:
                psi_scores[col] = 0.0
                continue

            ref_counts, _ = np.histogram(ref_vals, bins=breakpoints)
            cur_counts, _ = np.histogram(cur_vals, bins=breakpoints)

            ref_pct = np.where(
                ref_counts == 0, 1e-4, ref_counts / max(len(ref_vals), 1)
            )
            cur_pct = np.where(
                cur_counts == 0, 1e-4, cur_counts / max(len(cur_vals), 1)
            )

            psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct + 1e-10)))
            psi_scores[col] = max(0.0, psi)

        mean_psi = float(np.mean(list(psi_scores.values())))
        return mean_psi, psi_scores

    def compute_ks(self, current_data: pd.DataFrame) -> tuple[float, dict]:
        """
        Compute the two-sample Kolmogorov-Smirnov statistic for each feature.

        Returns the KS test statistic D (maximum absolute CDF difference).

        Parameters
        ----------
        current_data : pd.DataFrame
            Incoming window of feature data.

        Returns
        -------
        tuple[float, dict]
            (mean_KS_across_features, per_feature_KS_dict)
        """
        current = self._numeric_window(current_data)
        ks_scores: dict[str, float] = {}

        for col in self.feature_cols:
            ref_vals = self.reference_data[col].dropna().values
            cur_vals = current[col].dropna().values

            if len(cur_vals) < 2:
                ks_scores[col] = 0.0
                continue

            stat, _ = stats.ks_2samp(ref_vals, cur_vals)
            ks_scores[col] = float(stat)

        mean_ks = float(np.mean(list(ks_scores.values())))
        return mean_ks, ks_scores

    def compute_kld(
        self, current_data: pd.DataFrame, bins: int = 20
    ) -> tuple[float, dict]:
        """
        Compute KL Divergence D_KL(P ∥ Q) for each feature.

        Uses a histogram approximation with Laplace smoothing.
        KLD > 0.5 conventionally indicates meaningful distributional shift.

        Parameters
        ----------
        current_data : pd.DataFrame
            Incoming window of feature data.
        bins : int
            Number of histogram bins for density approximation.

        Returns
        -------
        tuple[float, dict]
            (mean_KLD_across_features, per_feature_KLD_dict)
        """
        current = self._numeric_window(current_data)
        kld_scores: dict[str, float] = {}

        for col in self.feature_cols:
            ref_vals = self.reference_data[col].dropna().values
            cur_vals = current[col].dropna().values

            if len(cur_vals) < 2:
                kld_scores[col] = 0.0
                continue

            all_vals = np.concatenate([ref_vals, cur_vals])
            vmin, vmax = float(all_vals.min()), float(all_vals.max())

            if vmin == vmax:
                kld_scores[col] = 0.0
                continue

            breakpoints = np.linspace(vmin, vmax, bins + 1)
            p = np.histogram(ref_vals, bins=breakpoints)[0].astype(float) + 1e-10
            q = np.histogram(cur_vals, bins=breakpoints)[0].astype(float) + 1e-10
            p /= p.sum()
            q /= q.sum()

            # special.rel_entr(p, q) = p * log(p/q) element-wise
            kld = float(np.sum(special.rel_entr(p, q)))
            kld_scores[col] = max(0.0, kld)

        mean_kld = float(np.mean(list(kld_scores.values())))
        return mean_kld, kld_scores

    def compute_mmd(
        self,
        current_data: pd.DataFrame,
        gamma: float = 1.0,
        n_sample: int = 500,
    ) -> float:
        """
        Compute Maximum Mean Discrepancy (MMD) with an RBF kernel.

        MMD²(P, Q) = E_P[k(x, x')] + E_Q[k(y, y')] − 2·E_{P,Q}[k(x, y)]

        Samples up to n_sample rows from each distribution for efficiency.

        Parameters
        ----------
        current_data : pd.DataFrame
            Incoming window of feature data.
        gamma : float
            RBF kernel bandwidth parameter.
        n_sample : int
            Maximum samples drawn from each distribution.

        Returns
        -------
        float
            MMD² estimate (≥ 0).
        """
        X = self.reference_data[self.feature_cols].values.astype(float)
        Y = self._numeric_window(current_data).values.astype(float)

        n = min(n_sample, len(X), len(Y))
        rng = np.random.default_rng(42)
        X = X[rng.choice(len(X), n, replace=False)]
        Y = Y[rng.choice(len(Y), n, replace=False)]

        # Min-max normalise across both samples jointly
        scaler = MinMaxScaler()
        combined = scaler.fit_transform(np.vstack([X, Y]))
        X_norm, Y_norm = combined[:n], combined[n:]

        def _rbf(A: np.ndarray, B: np.ndarray) -> np.ndarray:
            diff = A[:, None, :] - B[None, :, :]
            return np.exp(-gamma * np.sum(diff ** 2, axis=-1))

        K_XX = _rbf(X_norm, X_norm)
        K_YY = _rbf(Y_norm, Y_norm)
        K_XY = _rbf(X_norm, Y_norm)

        mmd2 = float(K_XX.mean() + K_YY.mean() - 2.0 * K_XY.mean())
        return max(0.0, mmd2)

    # ------------------------------------------------------------------
    # DSI aggregation
    # ------------------------------------------------------------------

    def compute_dsi(self, current_data: pd.DataFrame) -> dict:
        """
        Compute the Drift Severity Index (DSI) for a single window.

        Each raw score is soft-normalised via tanh so that values near the
        conventional significance threshold map to ~0.76 in [0, 1].

            DSI = α·ψ_PSI + β·ψ_KS + γ·ψ_KLD + δ·ψ_MMD

        An alert fires when DSI > tau.

        Parameters
        ----------
        current_data : pd.DataFrame
            Incoming window of feature data.

        Returns
        -------
        dict
            Keys: psi, ks, kld, mmd, psi_norm, ks_norm, kld_norm, mmd_norm,
                  dsi, alert, psi_per_feature, ks_per_feature, kld_per_feature.
        """
        psi, psi_pf = self.compute_psi(current_data)
        ks, ks_pf = self.compute_ks(current_data)
        kld, kld_pf = self.compute_kld(current_data)
        mmd = self.compute_mmd(current_data)

        # Soft normalise — thresholds based on domain conventions
        psi_norm = float(np.tanh(psi / 0.25))
        ks_norm = float(np.tanh(ks / 0.15))
        kld_norm = float(np.tanh(kld / 0.50))
        mmd_norm = float(np.tanh(mmd / 0.10))

        a = self.weights["alpha"]
        b = self.weights["beta"]
        g = self.weights["gamma"]
        d = self.weights["delta"]

        dsi = a * psi_norm + b * ks_norm + g * kld_norm + d * mmd_norm
        alert = bool(dsi > self.tau)

        if alert:
            logger.warning(
                "DRIFT ALERT — DSI=%.4f > tau=%.2f (PSI=%.3f, KS=%.3f, KLD=%.3f, MMD=%.4f)",
                dsi,
                self.tau,
                psi,
                ks,
                kld,
                mmd,
            )

        return {
            "psi": psi,
            "ks": ks,
            "kld": kld,
            "mmd": mmd,
            "psi_norm": psi_norm,
            "ks_norm": ks_norm,
            "kld_norm": kld_norm,
            "mmd_norm": mmd_norm,
            "dsi": dsi,
            "alert": alert,
            "psi_per_feature": psi_pf,
            "ks_per_feature": ks_pf,
            "kld_per_feature": kld_pf,
        }

    # ------------------------------------------------------------------
    # Window streaming
    # ------------------------------------------------------------------

    def run_windows(
        self,
        data: pd.DataFrame,
        auto_calibrate: bool = True,
        calibration_frac: float = 0.20,
    ) -> list[dict]:
        """
        Slide windows over *data* and compute DSI for each window.

        Auto-calibration
        ----------------
        When ``auto_calibrate=True`` (default), the first
        ``calibration_frac`` fraction of windows (min 2) form a reference
        period.  ``tau`` is then set to::

            tau = mean(DSI_cal) + 1.5 × std(DSI_cal)

        This makes the detector self-adapting to the scale of DSI on the
        current dataset — critical when feature distributions are stable
        (virtual / label drift) and raw DSI values are small.

        Parameters
        ----------
        data : pd.DataFrame
            Full feature dataset to stream over (reference period excluded).
        auto_calibrate : bool
            Derive tau from calibration windows (default True).
        calibration_frac : float
            Fraction of total windows used for calibration (default 0.20).

        Returns
        -------
        list[dict]
            One result dict per window, augmented with:
            window_idx, start, end, center.
        """
        feature_data = data.reindex(columns=self.feature_cols)
        n = len(feature_data)

        # Build complete list of window start positions up front
        starts: list[int] = []
        s = 0
        while s + self.window_size <= n:
            starts.append(s)
            s += self.stride

        if not starts:
            logger.warning("run_windows: data too short for even one window.")
            return []

        n_cal = max(2, int(len(starts) * calibration_frac))

        # ------------------------------------------------------------------
        # Phase 1 — calibration pass (first n_cal windows)
        # ------------------------------------------------------------------
        cal_results: list[dict] = []
        for start in starts[:n_cal]:
            window = feature_data.iloc[start : start + self.window_size]
            cal_results.append(self.compute_dsi(window))

        cal_dsis = [r["dsi"] for r in cal_results]
        cal_mean = float(np.mean(cal_dsis))
        cal_std = float(np.std(cal_dsis))

        # Always log calibration diagnostics so the user can see DSI scale
        logger.info(
            "DSI calibration (%d windows) — min=%.4f  max=%.4f  "
            "mean=%.4f  std=%.4f",
            n_cal,
            float(np.min(cal_dsis)),
            float(np.max(cal_dsis)),
            cal_mean,
            cal_std,
        )
        logger.info(
            "Calibration DSI values: %s",
            [round(v, 4) for v in cal_dsis],
        )

        if auto_calibrate:
            old_tau = self.tau
            # Guard against zero-std (perfectly stable reference)
            self.tau = cal_mean + 1.5 * (cal_std if cal_std > 1e-8 else cal_mean * 0.10)
            logger.info(
                "Auto-calibrated tau: %.4f → %.4f  "
                "(mean=%.4f + 1.5×std=%.4f)",
                old_tau,
                self.tau,
                cal_mean,
                cal_std,
            )

        # ------------------------------------------------------------------
        # Phase 2 — full streaming pass (reuses cached calibration results)
        # ------------------------------------------------------------------
        results: list[dict] = []
        for window_idx, start in enumerate(starts):
            if window_idx < n_cal:
                # Reuse already-computed calibration result; re-evaluate alert
                # with the (possibly updated) tau
                r = dict(cal_results[window_idx])
                r["alert"] = bool(r["dsi"] > self.tau)
            else:
                window = feature_data.iloc[start : start + self.window_size]
                r = self.compute_dsi(window)

            r["window_idx"] = window_idx
            r["start"] = start
            r["end"] = start + self.window_size
            r["center"] = start + self.window_size // 2
            results.append(r)

            logger.debug(
                "Window %d: rows [%d, %d), DSI=%.4f, alert=%s",
                window_idx,
                start,
                start + self.window_size,
                r["dsi"],
                r["alert"],
            )

        all_dsis = [r["dsi"] for r in results]
        n_alerts = sum(r["alert"] for r in results)
        logger.info(
            "run_windows complete — %d windows | tau=%.4f | "
            "DSI range [%.4f, %.4f] | alerts %d (%.1f%%)",
            len(results),
            self.tau,
            float(np.min(all_dsis)),
            float(np.max(all_dsis)),
            n_alerts,
            100.0 * n_alerts / max(len(results), 1),
        )
        logger.info(
            "All DSI values: %s",
            [round(v, 4) for v in all_dsis],
        )
        return results

    # ------------------------------------------------------------------
    # Weight tuning
    # ------------------------------------------------------------------

    def tune_weights(
        self,
        data: pd.DataFrame,
        ground_truth_positions: list[int],
        tau_values: Optional[list[float]] = None,
    ) -> dict:
        """
        Grid-search DSI weights and detection threshold to maximise F1.

        Searches weight combinations (α, β, γ, δ) that sum to 1.0 and
        evaluates each against labelled drift positions.

        Parameters
        ----------
        data : pd.DataFrame
            Full feature dataset to run windows over.
        ground_truth_positions : list[int]
            Known drift positions as sample indices.
        tau_values : list[float], optional
            Threshold candidates (default: [0.3, 0.4, 0.5, 0.6, 0.7]).

        Returns
        -------
        dict
            Best found configuration: alpha, beta, gamma, delta, tau, f1.
        """
        if tau_values is None:
            tau_values = [0.3, 0.4, 0.5, 0.6, 0.7]

        weight_options = [0.1, 0.2, 0.3, 0.4, 0.5]
        combos = [
            (a, b, g, dd)
            for a in weight_options
            for b in weight_options
            for g in weight_options
            for dd in weight_options
            if abs(a + b + g + dd - 1.0) < 0.01
        ]

        logger.info(
            "Grid search: %d weight combos × %d tau values", len(combos), len(tau_values)
        )

        best_f1 = -1.0
        best_config: dict = {}

        for (a, b, g, dd), tau in product(combos, tau_values):
            self.weights = {"alpha": a, "beta": b, "gamma": g, "delta": dd}
            self.tau = tau
            results = self.run_windows(data)
            detected = [r["center"] for r in results if r["alert"]]
            f1 = self._detection_f1(detected, ground_truth_positions, self.window_size)
            if f1 > best_f1:
                best_f1 = f1
                best_config = {
                    "alpha": a,
                    "beta": b,
                    "gamma": g,
                    "delta": dd,
                    "tau": tau,
                    "f1": f1,
                }

        self.weights = {k: best_config[k] for k in ["alpha", "beta", "gamma", "delta"]}
        self.tau = best_config["tau"]
        logger.info("Best config found: %s", best_config)
        return best_config

    # ------------------------------------------------------------------
    # Evaluation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _detection_f1(
        detected: list[int], ground_truth: list[int], tolerance: int
    ) -> float:
        """
        F1 score for drift detection with positional tolerance.

        A detected position is a true positive if it falls within
        ±tolerance samples of any ground-truth position.

        Parameters
        ----------
        detected : list[int]
            Centre positions of windows where an alert fired.
        ground_truth : list[int]
            Known drift positions (sample indices).
        tolerance : int
            Allowable positional error in samples.

        Returns
        -------
        float
            F1 score in [0, 1].
        """
        if not ground_truth:
            return 1.0 if not detected else 0.0

        tp = sum(
            any(abs(d - g) <= tolerance for d in detected) for g in ground_truth
        )
        fp = sum(
            all(abs(d - g) > tolerance for g in ground_truth) for d in detected
        )
        fn = len(ground_truth) - tp

        precision = tp / (tp + fp + 1e-10)
        recall = tp / (tp + fn + 1e-10)
        f1 = 2.0 * precision * recall / (precision + recall + 1e-10)
        return float(f1)

    @staticmethod
    def evaluate_detection(
        window_results: list[dict],
        ground_truth_positions: list[int],
        tolerance: int = 1000,
    ) -> dict:
        """
        Compute Precision, Recall, F1, and False Alarm Rate vs ground truth.

        Parameters
        ----------
        window_results : list[dict]
            Output of run_windows().
        ground_truth_positions : list[int]
            Known drift positions (sample indices).
        tolerance : int
            Positional tolerance in samples.

        Returns
        -------
        dict
            precision, recall, f1, false_alarm_rate, n_detected, n_gt.
        """
        detected = [r["center"] for r in window_results if r["alert"]]
        total_windows = len(window_results)

        tp = sum(
            any(abs(d - g) <= tolerance for d in detected) for g in ground_truth_positions
        )
        fp = sum(
            all(abs(d - g) > tolerance for g in ground_truth_positions)
            for d in detected
        )
        fn = len(ground_truth_positions) - tp
        tn = total_windows - tp - fp - fn

        precision = tp / (tp + fp + 1e-10)
        recall = tp / (tp + fn + 1e-10)
        f1 = 2.0 * precision * recall / (precision + recall + 1e-10)
        far = fp / (fp + tn + 1e-10)

        return {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "false_alarm_rate": float(far),
            "n_detected": len(detected),
            "n_ground_truth": len(ground_truth_positions),
        }
