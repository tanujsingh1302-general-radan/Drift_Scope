"""
DriftScope — Module 3: Visual Dashboard Layer
=============================================
Builds the Plotly Dash layout and registers all callbacks for the
four linked visualisation views:

    V1  DSI Timeline          — line chart with drift alerts and threshold
    V2  Feature Drift Heatmap — F×T FDCS matrix heatmap
    V3  SHAP Evolution        — grouped bar: reference vs selected window
    V4  Performance Overlay   — AUC / F1 per window with drift markers

All four views are linked: clicking a point on V1 updates V2, V3, V4.
"""

import logging

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html
from plotly.subplots import make_subplots

logger = logging.getLogger(__name__)

# ── Module-level state set by initialize() before registering callbacks ──
_precomputed: dict | None = None

# Colour palette
_BLUE = "#1f77b4"
_RED = "#d62728"
_GREEN = "#2ca02c"
_ORANGE = "#ff7f0e"
_GREY = "#7f7f7f"
_BG = "#f8f9fa"
_CARD_BG = "#ffffff"


# ======================================================================
# Public API
# ======================================================================


def initialize(precomputed: dict) -> None:
    """
    Store pre-computed results for use by callbacks.

    Must be called before ``build_layout()`` and ``register_callbacks()``.

    Parameters
    ----------
    precomputed : dict
        Keys expected:
            windows       — list[dict]  from DriftEngine.run_windows()
            fdcs_matrix   — pd.DataFrame  F×T
            top_features  — list[str]
            shap_ref      — np.ndarray [F]   reference mean |SHAP|
            shap_windows  — list[np.ndarray] per-window mean |SHAP|
            feature_names — list[str]
            performance   — list[dict] (window_idx, auc, f1)
            tau           — float  DSI threshold
            dataset_name  — str
    """
    global _precomputed
    _precomputed = precomputed
    logger.info(
        "Dashboard initialised — %d windows, dataset=%s",
        len(precomputed.get("windows", [])),
        precomputed.get("dataset_name", "unknown"),
    )


def build_layout(app: Dash) -> html.Div:
    """
    Construct and return the full Dash page layout.

    Parameters
    ----------
    app : Dash
        The Dash application instance (used only to attach assets path).

    Returns
    -------
    html.Div
        Top-level layout component.
    """
    _guard_initialised()
    ds = _precomputed["dataset_name"]
    n_windows = len(_precomputed["windows"])
    n_alerts = sum(w["alert"] for w in _precomputed["windows"])

    header = html.Div(
        [
            html.H1(
                "DriftScope — Concept Drift Visualization",
                style={"margin": "0", "color": "#ffffff", "fontSize": "22px"},
            ),
            html.Span(
                f"Dataset: {ds}  |  Windows: {n_windows}  |  Alerts: {n_alerts}",
                style={"color": "#ccddff", "fontSize": "13px"},
            ),
        ],
        style={
            "background": "#2c3e50",
            "padding": "14px 24px",
            "display": "flex",
            "flexDirection": "column",
            "gap": "4px",
        },
    )

    # Shared store — holds the currently selected window index
    store = dcc.Store(id="selected-window-store", data=0)

    # ── Row 1: V1 + V2 ────────────────────────────────────────────────
    row1 = html.Div(
        [
            html.Div(
                [
                    html.H4(
                        "V1 — DSI Timeline",
                        style=_card_title_style(),
                    ),
                    html.P(
                        "Click any point to update the other panels.",
                        style={"fontSize": "11px", "color": _GREY, "margin": "0 0 8px 0"},
                    ),
                    dcc.Graph(
                        id="v1-dsi-timeline",
                        figure=_make_v1_figure(),
                        config={"displayModeBar": True},
                        style={"height": "320px"},
                    ),
                ],
                style=_card_style(flex=2),
            ),
            html.Div(
                [
                    html.H4("V2 — Feature Drift Heatmap (FDCS)", style=_card_title_style()),
                    html.P(
                        "Feature × Window FDCS matrix. Selected window highlighted.",
                        style={"fontSize": "11px", "color": _GREY, "margin": "0 0 8px 0"},
                    ),
                    dcc.Graph(
                        id="v2-fdcs-heatmap",
                        figure=_make_v2_figure(0),
                        config={"displayModeBar": False},
                        style={"height": "320px"},
                    ),
                ],
                style=_card_style(flex=1),
            ),
        ],
        style={"display": "flex", "gap": "12px", "padding": "12px 12px 0 12px"},
    )

    # ── Row 2: V3 + V4 ────────────────────────────────────────────────
    row2 = html.Div(
        [
            html.Div(
                [
                    html.H4("V3 — SHAP Evolution (Top-5 Features)", style=_card_title_style()),
                    html.P(
                        "Baseline vs selected window mean |SHAP|.",
                        style={"fontSize": "11px", "color": _GREY, "margin": "0 0 8px 0"},
                    ),
                    dcc.Graph(
                        id="v3-shap-evolution",
                        figure=_make_v3_figure(0),
                        config={"displayModeBar": False},
                        style={"height": "320px"},
                    ),
                ],
                style=_card_style(flex=1),
            ),
            html.Div(
                [
                    html.H4("V4 — Performance Overlay (AUC / F1)", style=_card_title_style()),
                    html.P(
                        "Model performance per window. Drift alerts shaded.",
                        style={"fontSize": "11px", "color": _GREY, "margin": "0 0 8px 0"},
                    ),
                    dcc.Graph(
                        id="v4-performance",
                        figure=_make_v4_figure(0),
                        config={"displayModeBar": False},
                        style={"height": "320px"},
                    ),
                ],
                style=_card_style(flex=1),
            ),
        ],
        style={"display": "flex", "gap": "12px", "padding": "12px"},
    )

    return html.Div(
        [header, store, row1, row2],
        style={"fontFamily": "Segoe UI, Arial, sans-serif", "background": _BG, "minHeight": "100vh"},
    )


def register_callbacks(app: Dash) -> None:
    """
    Register all Dash callbacks that link the four views.

    V1 clickData → updates V2, V3, V4 and the shared store.

    Parameters
    ----------
    app : Dash
        The Dash application instance.
    """
    _guard_initialised()

    @app.callback(
        Output("selected-window-store", "data"),
        Input("v1-dsi-timeline", "clickData"),
        prevent_initial_call=True,
    )
    def store_selected_window(click_data):
        """Extract clicked window index from V1 and persist it."""
        if click_data is None:
            return 0
        point = click_data["points"][0]
        # customdata stores window_idx
        win_idx = point.get("customdata", point.get("pointIndex", 0))
        logger.debug("Window %s selected via V1 click", win_idx)
        return int(win_idx)

    @app.callback(
        Output("v2-fdcs-heatmap", "figure"),
        Input("selected-window-store", "data"),
    )
    def update_v2(win_idx: int):
        """Regenerate the FDCS heatmap with the selected window highlighted."""
        return _make_v2_figure(int(win_idx))

    @app.callback(
        Output("v3-shap-evolution", "figure"),
        Input("selected-window-store", "data"),
    )
    def update_v3(win_idx: int):
        """Regenerate the SHAP grouped bar chart for the selected window."""
        return _make_v3_figure(int(win_idx))

    @app.callback(
        Output("v4-performance", "figure"),
        Input("selected-window-store", "data"),
    )
    def update_v4(win_idx: int):
        """Regenerate the performance overlay with the selected window marked."""
        return _make_v4_figure(int(win_idx))

    logger.info("Dashboard callbacks registered.")


# ======================================================================
# Figure builders
# ======================================================================


def _make_v1_figure() -> go.Figure:
    """
    Build V1: DSI Timeline.

    Line chart of DSI values per window with:
    - Horizontal threshold line at tau
    - Shaded alert windows (DSI > tau)
    - Green triangles at drift alert points
    - Hover shows all sub-scores

    Returns
    -------
    go.Figure
    """
    windows = _precomputed["windows"]
    tau = _precomputed["tau"]

    centers = [w["center"] for w in windows]
    dsi_vals = [w["dsi"] for w in windows]
    win_idxs = list(range(len(windows)))

    # Hover text
    hover = [
        (
            f"Window: {w['window_idx']}<br>"
            f"DSI: {w['dsi']:.4f}<br>"
            f"PSI: {w['psi']:.4f}<br>"
            f"KS:  {w['ks']:.4f}<br>"
            f"KLD: {w['kld']:.4f}<br>"
            f"MMD: {w['mmd']:.4f}<br>"
            f"Alert: {'YES ⚠' if w['alert'] else 'no'}"
        )
        for w in windows
    ]

    fig = go.Figure()

    # Alert background spans
    for w in windows:
        if w["alert"]:
            fig.add_vrect(
                x0=w["start"],
                x1=w["end"],
                fillcolor="rgba(214,39,40,0.12)",
                line_width=0,
                layer="below",
            )

    # DSI line
    fig.add_trace(
        go.Scatter(
            x=centers,
            y=dsi_vals,
            mode="lines+markers",
            name="DSI",
            line=dict(color=_BLUE, width=2),
            marker=dict(size=4, color=_BLUE),
            customdata=win_idxs,
            hovertext=hover,
            hoverinfo="text",
        )
    )

    # Alert markers
    alert_centers = [centers[i] for i, w in enumerate(windows) if w["alert"]]
    alert_dsi = [dsi_vals[i] for i, w in enumerate(windows) if w["alert"]]
    if alert_centers:
        fig.add_trace(
            go.Scatter(
                x=alert_centers,
                y=alert_dsi,
                mode="markers",
                name="Drift Alert",
                marker=dict(symbol="triangle-up", size=12, color=_RED),
                hoverinfo="skip",
            )
        )

    # Threshold line
    fig.add_hline(
        y=tau,
        line_dash="dash",
        line_color=_RED,
        line_width=1.5,
        annotation_text=f"τ = {tau}",
        annotation_position="top right",
    )

    fig.update_layout(
        **_base_layout(),
        xaxis_title="Sample Index",
        yaxis_title="DSI",
        yaxis=dict(range=[0, 1.05]),
        legend=dict(orientation="h", y=-0.2),
        clickmode="event",
    )
    return fig


def _make_v2_figure(selected_window: int) -> go.Figure:
    """
    Build V2: FDCS Heatmap.

    Heatmap of the full F×T FDCS matrix, with the selected window column
    outlined in a contrasting colour.

    Parameters
    ----------
    selected_window : int
        Currently selected window index.

    Returns
    -------
    go.Figure
    """
    fdcs_matrix: pd.DataFrame = _precomputed["fdcs_matrix"]
    top_features = _precomputed["top_features"]

    # Show only top features for readability
    mat_sub = fdcs_matrix.loc[fdcs_matrix.index.isin(top_features)]
    if mat_sub.empty:
        mat_sub = fdcs_matrix.head(10)

    z = mat_sub.values
    x_labels = list(mat_sub.columns)
    y_labels = list(mat_sub.index)

    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=x_labels,
            y=y_labels,
            colorscale="RdYlBu_r",
            colorbar=dict(title="FDCS", thickness=12),
            hovertemplate="Feature: %{y}<br>Window: %{x}<br>FDCS: %{z:.3f}<extra></extra>",
        )
    )

    # Highlight selected window column
    sel_col = f"W{selected_window}"
    if sel_col in x_labels:
        col_x = x_labels.index(sel_col)
        fig.add_shape(
            type="rect",
            x0=col_x - 0.5,
            x1=col_x + 0.5,
            y0=-0.5,
            y1=len(y_labels) - 0.5,
            line=dict(color=_GREEN, width=3),
            fillcolor="rgba(0,0,0,0)",
        )

    fig.update_layout(
        **_base_layout(),
        xaxis_title="Window",
        yaxis_title="Feature",
        xaxis=dict(tickangle=-45, tickfont=dict(size=9)),
        yaxis=dict(tickfont=dict(size=9)),
    )
    return fig


def _make_v3_figure(selected_window: int) -> go.Figure:
    """
    Build V3: SHAP Evolution grouped bar chart.

    Shows mean |SHAP| values for the top-5 features at:
    - Reference window (baseline)
    - Selected window

    Parameters
    ----------
    selected_window : int
        Currently selected window index.

    Returns
    -------
    go.Figure
    """
    shap_ref: np.ndarray = _precomputed["shap_ref"]
    shap_windows: list[np.ndarray] = _precomputed["shap_windows"]
    feature_names: list[str] = _precomputed["feature_names"]
    top_features: list[str] = _precomputed["top_features"][:5]

    # Resolve selected window SHAP
    win_idx = min(selected_window, len(shap_windows) - 1)
    shap_win = shap_windows[win_idx]

    feat_idx = [feature_names.index(f) for f in top_features if f in feature_names]
    labels = [feature_names[i] for i in feat_idx]
    ref_vals = [float(shap_ref[i]) for i in feat_idx]
    win_vals = [float(shap_win[i]) for i in feat_idx]

    fig = go.Figure(
        [
            go.Bar(
                name="Reference",
                x=labels,
                y=ref_vals,
                marker_color=_BLUE,
                opacity=0.85,
            ),
            go.Bar(
                name=f"Window {selected_window}",
                x=labels,
                y=win_vals,
                marker_color=_ORANGE,
                opacity=0.85,
            ),
        ]
    )

    fig.update_layout(
        **_base_layout(),
        barmode="group",
        xaxis_title="Feature",
        yaxis_title="Mean |SHAP|",
        legend=dict(orientation="h", y=-0.25),
        xaxis=dict(tickangle=-30),
    )
    return fig


def _make_v4_figure(selected_window: int) -> go.Figure:
    """
    Build V4: Performance Overlay.

    Dual-axis line chart of AUC and F1 per window.
    Drift alert windows are shaded; the selected window is marked
    with a vertical line.

    Parameters
    ----------
    selected_window : int
        Currently selected window index.

    Returns
    -------
    go.Figure
    """
    performance: list[dict] = _precomputed["performance"]
    windows: list[dict] = _precomputed["windows"]

    centers = [p["center"] for p in performance]
    auc_vals = [p["auc"] for p in performance]
    f1_vals = [p["f1"] for p in performance]

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # Alert background spans
    for w in windows:
        if w["alert"]:
            fig.add_vrect(
                x0=w["start"],
                x1=w["end"],
                fillcolor="rgba(214,39,40,0.10)",
                line_width=0,
                layer="below",
            )

    fig.add_trace(
        go.Scatter(
            x=centers,
            y=auc_vals,
            mode="lines",
            name="AUC",
            line=dict(color=_BLUE, width=2),
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=centers,
            y=f1_vals,
            mode="lines",
            name="F1",
            line=dict(color=_GREEN, width=2, dash="dot"),
        ),
        secondary_y=True,
    )

    # Selected window marker
    if 0 <= selected_window < len(performance):
        sel_center = performance[selected_window]["center"]
        fig.add_vline(
            x=sel_center,
            line_color=_ORANGE,
            line_width=2,
            line_dash="dash",
            annotation_text=f"W{selected_window}",
            annotation_position="top right",
        )

    fig.update_yaxes(title_text="AUC", secondary_y=False, range=[0, 1.05])
    fig.update_yaxes(title_text="F1", secondary_y=True, range=[0, 1.05])
    fig.update_xaxes(title_text="Sample Index")

    layout_kwargs = _base_layout()
    layout_kwargs.pop("xaxis_title", None)
    fig.update_layout(**layout_kwargs, legend=dict(orientation="h", y=-0.2))
    return fig


# ======================================================================
# Style helpers
# ======================================================================


def _base_layout() -> dict:
    """Return a shared layout dict for all figures."""
    return dict(
        paper_bgcolor=_CARD_BG,
        plot_bgcolor=_BG,
        margin=dict(l=50, r=20, t=10, b=40),
        font=dict(family="Segoe UI, Arial, sans-serif", size=11),
        hovermode="x unified",
    )


def _card_style(flex: int = 1) -> dict:
    """Return a CSS-style dict for a card container."""
    return {
        "flex": str(flex),
        "background": _CARD_BG,
        "borderRadius": "8px",
        "padding": "14px",
        "boxShadow": "0 1px 4px rgba(0,0,0,0.12)",
        "overflow": "hidden",
    }


def _card_title_style() -> dict:
    """Return a CSS-style dict for card headings."""
    return {"margin": "0 0 4px 0", "fontSize": "14px", "color": "#2c3e50"}


# ======================================================================
# Guard
# ======================================================================


def _guard_initialised() -> None:
    """Raise RuntimeError if initialize() has not been called yet."""
    if _precomputed is None:
        raise RuntimeError(
            "dashboard.initialize(precomputed) must be called before building the layout."
        )
