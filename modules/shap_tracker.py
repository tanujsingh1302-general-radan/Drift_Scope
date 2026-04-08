"""
DriftScope — Module 2: SHAP Attribution Tracker
================================================
Tracks how SHAP-based feature importance evolves across windows
to identify which features drive observed concept drift.
"""

import logging

import numpy as np
import pandas as pd
import shap

logger = logging.getLogger(__name__)


class SHAPTracker:
    """
    Feature attribution drift tracker using SHAP TreeExplainer.

    For each sliding window *t* the tracker computes the Feature Drift
    Contribution Score (FDCS) per feature:

        FDCS(f, t) = |φ_f(t) − φ_f(0)| / (σ_f(0) + ε)

    where:
        φ_f(t)  — mean |SHAP value| of feature f in window t
        φ_f(0)  — mean |SHAP value| of feature f in the reference window
        σ_f(0)  — std  of   SHAP values of feature f in the reference window
        ε       — small constant to prevent division by zero (default 1e-8)

    Higher FDCS indicates that the model's reliance on feature f has
    changed significantly relative to the stable reference period.
    """

    def __init__(
        self,
        model,
        reference_data: pd.DataFrame,
        sample_size: int = 200,
        epsilon: float = 1e-8,
    ) -> None:
        """
        Parameters
        ----------
        model : trained XGBoost Booster or sklearn-API XGBClassifier
            Must be compatible with shap.TreeExplainer.
        reference_data : pd.DataFrame
            Feature-only DataFrame from the reference (stable) period.
        sample_size : int
            Maximum number of rows sampled per window for SHAP computation.
            Lower values speed up computation; 200 is a good trade-off for CPU.
        epsilon : float
            Stability constant added to the reference std denominator.
        """
        self.model = model
        self.reference_data = reference_data.copy()
        self.sample_size = sample_size
        self.epsilon = epsilon
        self.feature_names = list(reference_data.columns)

        logger.info(
            "Initialising SHAPTracker — features=%d, sample_size=%d",
            len(self.feature_names),
            sample_size,
        )

        self.explainer = shap.TreeExplainer(model)
        self.phi_ref, self.sigma_ref = self._compute_reference_shap()

        logger.info(
            "Reference SHAP computed — mean |φ|=%.4f, mean σ=%.4f",
            float(self.phi_ref.mean()),
            float(self.sigma_ref.mean()),
        )

    # ------------------------------------------------------------------
    # Reference statistics
    # ------------------------------------------------------------------

    def _compute_reference_shap(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute φ_f(0) and σ_f(0) over the reference window.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            (phi_ref [F], sigma_ref [F]) — mean |SHAP| and std SHAP per feature.
        """
        sample = self.reference_data.sample(
            n=min(self.sample_size, len(self.reference_data)),
            random_state=42,
        )
        raw = self.explainer.shap_values(sample)
        shap_arr = self._extract_shap_array(raw)

        phi_ref = np.mean(np.abs(shap_arr), axis=0)   # [F]
        sigma_ref = np.std(shap_arr, axis=0)           # [F]
        return phi_ref, sigma_ref

    # ------------------------------------------------------------------
    # Window SHAP
    # ------------------------------------------------------------------

    def compute_window_shap(self, window_data: pd.DataFrame) -> np.ndarray:
        """
        Compute mean absolute SHAP values φ_f(t) for a given window.

        Parameters
        ----------
        window_data : pd.DataFrame
            Feature-only DataFrame for the current window.

        Returns
        -------
        np.ndarray
            Mean |SHAP| per feature, shape [F].
        """
        sample = window_data.sample(
            n=min(self.sample_size, len(window_data)),
            random_state=42,
        )
        raw = self.explainer.shap_values(sample)
        shap_arr = self._extract_shap_array(raw)
        return np.mean(np.abs(shap_arr), axis=0)

    # ------------------------------------------------------------------
    # FDCS computation
    # ------------------------------------------------------------------

    def compute_fdcs(
        self, window_data: pd.DataFrame
    ) -> tuple[np.ndarray, pd.Series]:
        """
        Compute the Feature Drift Contribution Score for each feature.

            FDCS(f, t) = |φ_f(t) − φ_f(0)| / (σ_f(0) + ε)

        Parameters
        ----------
        window_data : pd.DataFrame
            Feature-only DataFrame for window t.

        Returns
        -------
        tuple[np.ndarray, pd.Series]
            - fdcs_array : raw FDCS values, shape [F]
            - fdcs_series : pd.Series indexed by feature name, sorted descending
        """
        phi_t = self.compute_window_shap(window_data)
        fdcs = np.abs(phi_t - self.phi_ref) / (self.sigma_ref + self.epsilon)
        fdcs_series = pd.Series(fdcs, index=self.feature_names).sort_values(
            ascending=False
        )
        return fdcs, fdcs_series

    def compute_fdcs_matrix(
        self,
        windows_data: list[pd.DataFrame],
        top_k: int = 10,
    ) -> tuple[pd.DataFrame, list[str]]:
        """
        Compute the full F×T FDCS matrix across multiple windows.

        Parameters
        ----------
        windows_data : list[pd.DataFrame]
            One feature DataFrame per window, in chronological order.
        top_k : int
            Number of highest-FDCS features to flag.

        Returns
        -------
        tuple[pd.DataFrame, list[str]]
            - fdcs_df  : DataFrame shape [F × T], rows=features, cols=window labels
            - top_feats: list of the top_k feature names by mean FDCS over T
        """
        all_fdcs: list[np.ndarray] = []

        for i, window in enumerate(windows_data):
            fdcs, _ = self.compute_fdcs(window)
            all_fdcs.append(fdcs)
            logger.debug("FDCS computed for window %d/%d", i + 1, len(windows_data))

        matrix = np.stack(all_fdcs, axis=1)  # [F, T]
        col_labels = [f"W{i}" for i in range(len(windows_data))]
        fdcs_df = pd.DataFrame(matrix, index=self.feature_names, columns=col_labels)

        top_feats = fdcs_df.mean(axis=1).nlargest(top_k).index.tolist()

        logger.info(
            "FDCS matrix complete — shape=%s, top features: %s",
            fdcs_df.shape,
            top_feats[:5],
        )
        return fdcs_df, top_feats

    def top_k_features_at_window(
        self,
        window_data: pd.DataFrame,
        k: int = 5,
    ) -> pd.Series:
        """
        Return the top-k features ranked by FDCS for a single window.

        Parameters
        ----------
        window_data : pd.DataFrame
            Feature-only data for the window.
        k : int
            Number of top features to return.

        Returns
        -------
        pd.Series
            Top-k features with their FDCS values, descending.
        """
        _, fdcs_series = self.compute_fdcs(window_data)
        return fdcs_series.head(k)

    def shap_comparison(
        self,
        window_data: pd.DataFrame,
        top_k: int = 5,
    ) -> pd.DataFrame:
        """
        Build a comparison DataFrame of mean |SHAP| at reference vs window.

        Useful for the SHAP Evolution grouped bar chart.

        Parameters
        ----------
        window_data : pd.DataFrame
            Feature-only data for the target window.
        top_k : int
            Limit output to the top_k features ranked by FDCS.

        Returns
        -------
        pd.DataFrame
            Columns: feature, shap_reference, shap_window, fdcs
        """
        phi_t = self.compute_window_shap(window_data)
        fdcs, fdcs_series = self.compute_fdcs(window_data)
        top_features = fdcs_series.head(top_k).index.tolist()

        rows = []
        for feat in top_features:
            idx = self.feature_names.index(feat)
            rows.append(
                {
                    "feature": feat,
                    "shap_reference": float(self.phi_ref[idx]),
                    "shap_window": float(phi_t[idx]),
                    "fdcs": float(fdcs[idx]),
                }
            )
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_shap_array(raw) -> np.ndarray:
        """
        Normalise SHAP output to a 2-D array [N, F].

        Handles both binary classification (list of two arrays) and
        regression / single-output (single array) outputs.
        """
        if isinstance(raw, list):
            # Binary classification: index 1 = positive class
            return raw[1] if len(raw) == 2 else raw[0]
        return raw
