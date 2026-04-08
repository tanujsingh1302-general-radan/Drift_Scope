"""DriftScope modules package."""

from modules.drift_engine import DriftEngine

try:
    from modules.shap_tracker import SHAPTracker
    __all__ = ["DriftEngine", "SHAPTracker"]
except ImportError:
    # shap / xgboost not installed — SHAPTracker unavailable
    __all__ = ["DriftEngine"]
