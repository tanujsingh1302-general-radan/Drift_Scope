# DriftScope — Concept Drift Visualization System

DriftScope is a production-ready, modular system for detecting and visualising
concept drift in tabular data streams. It combines four statistical drift
detectors (PSI, KS, KLD, MMD) into a single Drift Severity Index (DSI) and
provides interpretable SHAP-based attribution of which features drive each drift.

---

## Project Structure

```
DriftScope/
├── app.py                      # Main Dash dashboard entry point
├── modules/
│   ├── __init__.py
│   ├── drift_engine.py         # Module 1: Drift Detection Engine
│   ├── shap_tracker.py         # Module 2: SHAP Attribution Tracker
│   └── dashboard.py            # Module 3: Visual Dashboard Layer
├── data/
│   ├── __init__.py
│   ├── loader.py               # Dataset loaders (elec2, synthetic, tabred)
│   ├── synthetic.py            # Synthetic stream generator (Sine1, Stagger, LED, Mixed)
│   └── electricity-normalized.arff
├── experiments/
│   ├── __init__.py
│   ├── run_experiment.py       # Full evaluation pipeline → results/
│   └── baselines.py            # Baseline 1, 2, 3 implementations
├── results/                    # Auto-created: CSVs, plots, cache
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Create a virtual environment (Python 3.12.7)

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. (Optional) Generate synthetic streams

```bash
python data/synthetic.py
```

This creates `data/sine1.csv`, `data/stagger.csv`, `data/led.csv`, and
`data/mixed.csv` (each 100 000 rows) and `data/drift_positions.csv`
recording the ground-truth drift positions.

---

## Run the Dashboard

```bash
python app.py
```

Open **http://localhost:8050** in your browser.

On the first run the pipeline trains XGBoost, computes drift statistics for
all windows, and builds the SHAP attribution matrix.  Results are cached to
`results/precomputed_cache.pkl` — delete this file to force recomputation.

### Dashboard Views

| Panel | Description |
|-------|-------------|
| **V1 — DSI Timeline** | DSI per window; click any point to update the other panels |
| **V2 — Feature Drift Heatmap** | F×T FDCS matrix; selected window highlighted |
| **V3 — SHAP Evolution** | Grouped bar: reference vs selected-window mean SHAP |
| **V4 — Performance Overlay** | AUC and F1 per window with drift zones shaded |

---

## Run Experiments

```bash
python experiments/run_experiment.py
```

Outputs written to `results/`:

| File | Contents |
|------|----------|
| `experiment_results.csv` | Per-window metrics for DriftScope + 3 baselines |
| `summary_metrics.csv` | Precision / Recall / F1 / FAR aggregated per method |
| `dsi_<dataset>.png` | DSI timeline plot for each dataset |

### Baselines compared

| Baseline | Method |
|----------|--------|
| **B1 AccuracyMonitor** | Alert when AUC drops > 5 % from reference |
| **B2 PSIOnly** | Alert when mean PSI > 0.2 |
| **B3 StatReport** | Alert when > 50 % of features show PSI > 0.1 |

---

## Datasets

| Dataset | Source | Instances | Features |
|---------|--------|-----------|----------|
| Electricity-Normalized | UCI / ARFF | 45 312 | 8 |
| Sine1 | Synthetic | 100 000 | 4 |
| Stagger | Synthetic | 100 000 | 3 |
| LED | Synthetic | 100 000 | 17 |
| Mixed | Synthetic | 100 000 | 7 |
| HomeCreditDefault | Kaggle (optional) | ~300 K | ~120 |

To use HomeCreditDefault, download `application_train.csv` from Kaggle,
rename it to `homecredit-default.csv`, and place it in `data/`.

---

## Key Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `WINDOW_SIZE` | 1 000 | Samples per detection window |
| `STRIDE` | 500 | Step between consecutive windows |
| `DSI_TAU` | 0.5 | Alert threshold for DSI |
| `SHAP_SAMPLE` | 200 | Rows sampled per window for SHAP |
| DSI weights | α=0.30 β=0.25 γ=0.25 δ=0.20 | PSI / KS / KLD / MMD blend |

---

## System Requirements

- Python 3.12.7
- CPU-only (no GPU required)
- ~8 GB RAM recommended
- Tested on Windows 11 with Intel Core i5
