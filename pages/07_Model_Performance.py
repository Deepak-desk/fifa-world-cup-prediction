"""
07_Model_Performance.py — Complete model audit and performance dashboard.
"""
import json
import streamlit as st
import pandas as pd
import numpy as np
import plotly.figure_factory as ff
import plotly.graph_objects as go
import sys, os
sys.path.append(os.getcwd())

from theme import inject_theme, COLORS, apply_plotly_theme, render_footer

inject_theme()

st.markdown('<div class="hero-title">Model Performance</div>', unsafe_allow_html=True)
st.markdown('<div style="color:#A0A0A5; margin-bottom: 20px;">Full transparency on model quality — accuracy, calibration, and reliability across train / validation / test splits.</div>', unsafe_allow_html=True)

@st.cache_data
def load_metrics():
    try:
        with open("models/model_metrics.json") as f:
            return json.load(f)
    except Exception:
        return None

data = load_metrics()

if data is None:
    st.error("⚠️ `model_metrics.json` not found. Run `model_training.py` first.")
    st.stop()

best_name   = data["best_model"]
results     = data["results"]
calibrated  = data.get("calibrated", {})
cal_curves  = data.get("calibration_curve", {})
best_data   = results[best_name]

# ── Best Model Header ─────────────────────────────────────────────────────────
st.markdown(f'<div class="section-title">🏆 Best Model: {best_name} + Platt Scaling Calibration</div>', unsafe_allow_html=True)
st.caption(f"Auto-selected by highest validation accuracy from {len(results)} candidates. Calibration applied via CalibratedClassifierCV (sigmoid, cv=5).")

# ── Top KPI Cards ─────────────────────────────────────────────────────────────
cal_val  = calibrated.get("val",  best_data.get("val",  {}))
cal_test = calibrated.get("test", best_data.get("test", {}))

def _fmt(v, pct=False, dec=3):
    if v is None: return "N/A"
    return f"{v*100:.1f}%" if pct else f"{v:.{dec}f}"

kpi_data = [
    ("Train Accuracy",    best_data["train"].get("accuracy"), True, COLORS['primary']),
    ("Val Accuracy",      cal_val.get("accuracy"),  True, COLORS['champion']),
    ("Test Accuracy",     cal_test.get("accuracy"), True, COLORS['success']),
    ("Test ROC-AUC",      cal_test.get("roc_auc"),   False, COLORS['warning']),
]

cols = st.columns(4)
for i, (label, val, pct, color) in enumerate(kpi_data):
    with cols[i]:
        st.markdown(f"""
        <div class="metric-card" style="border-left:4px solid {color}; text-align:center;">
            <div class="card-value" style="color:{color};">{_fmt(val, pct)}</div>
            <div class="card-title" style="margin-top:8px;">{label}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("---")

# ── Accuracy Across Splits ────────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="section-title">📈 Accuracy Across Splits</div>', unsafe_allow_html=True)
    split_labels = ["Training", "Validation", "Test"]
    raw_accs = [
        best_data["train"].get("accuracy", 0),
        best_data["val"].get("accuracy", 0),
        best_data["test"].get("accuracy", 0),
    ]
    cal_accs = [
        best_data["train"].get("accuracy", 0),
        cal_val.get("accuracy", 0),
        cal_test.get("accuracy", 0),
    ]

    fig_acc = go.Figure()
    fig_acc.add_trace(go.Scatter(
        x=split_labels, y=[v * 100 for v in raw_accs],
        mode="lines+markers+text",
        name=f"Raw {best_name}",
        text=[f"{v*100:.1f}%" for v in raw_accs],
        textposition="top center",
        line=dict(color=COLORS['text_secondary'], width=2, dash="dot"),
        marker=dict(size=8),
    ))
    fig_acc.add_trace(go.Scatter(
        x=split_labels, y=[v * 100 for v in cal_accs],
        mode="lines+markers+text",
        name="Calibrated XGBoost",
        text=[f"{v*100:.1f}%" for v in cal_accs],
        textposition="bottom center",
        line=dict(color=COLORS['champion'], width=3),
        marker=dict(size=12, color=COLORS['champion']),
    ))
    fig_acc = apply_plotly_theme(fig_acc, height=350)
    fig_acc.update_layout(yaxis=dict(range=[45, 75], title="Accuracy (%)"))
    st.plotly_chart(fig_acc, use_container_width=True)

with col2:
    st.markdown('<div class="section-title">🎯 Calibration Curve (Reliability)</div>', unsafe_allow_html=True)
    st.caption("A perfectly calibrated model's curve lies on the diagonal.")

    fig_cal = go.Figure()
    fig_cal.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines",
        name="Perfect Calibration",
        line=dict(color=COLORS['text_secondary'], dash="dash", width=1),
    ))

    class_colors = {"Win": COLORS['primary'], "Draw": COLORS['warning'], "Loss": COLORS['error']}
    for curve_type, curves, dash in [("Raw", cal_curves.get("raw", {}), "dot"), ("Calibrated", cal_curves.get("calibrated", {}), "solid")]:
        for cls, cdata in curves.items():
            if isinstance(cdata, dict) and "fraction_of_positives" in cdata:
                color = class_colors.get(cls, COLORS['text_secondary'])
                fig_cal.add_trace(go.Scatter(
                    x=cdata["mean_predicted_prob"],
                    y=cdata["fraction_of_positives"],
                    mode="lines+markers",
                    name=f"{cls} ({curve_type})",
                    line=dict(color=color, dash=dash, width=2),
                    marker=dict(size=6),
                ))

    fig_cal = apply_plotly_theme(fig_cal, height=350)
    fig_cal.update_layout(
        xaxis=dict(title="Mean Predicted Probability", range=[0, 1]),
        yaxis=dict(title="Fraction of Positives", range=[0, 1]),
        legend=dict(font=dict(size=10))
    )
    st.plotly_chart(fig_cal, use_container_width=True)

st.markdown("---")

# ── Confusion Matrix ───────────────────────────────────────────────────────────
st.markdown('<div class="section-title">🟥 Confusion Matrix — Validation Set</div>', unsafe_allow_html=True)
st.caption("Rows = Actual | Columns = Predicted | 0=Loss, 1=Draw, 2=Win")

cm_data = best_data["val"].get("confusion_matrix")
if cm_data:
    cm = np.array(cm_data)
    labels = ["Loss (0)", "Draw (1)", "Win (2)"]
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig_cm = ff.create_annotated_heatmap(
        z=cm_norm.tolist(),
        x=labels, y=labels,
        annotation_text=[[f"{v:.1f}%<br>({cm[i][j]})" for j, v in enumerate(row)] for i, row in enumerate(cm_norm)],
        colorscale="Blues", showscale=True,
    )
    fig_cm = apply_plotly_theme(fig_cm, height=400)
    fig_cm.update_layout(xaxis_title="Predicted", yaxis_title="Actual")
    st.plotly_chart(fig_cm, use_container_width=True)

st.markdown("---")

# ── Model Comparison Table ────────────────────────────────────────────────────
st.markdown('<div class="section-title">🤖 Model Comparison — All Candidates</div>', unsafe_allow_html=True)
st.caption("XGBoost selected for highest validation accuracy. Calibration applied post-selection.")

rows = []
for name, res in results.items():
    v = res.get("val", {})
    t = res.get("test", {})
    selected = "✅ Best" if name == best_name else ""
    rows.append({
        "Model": f"{name} {selected}",
        "Val Accuracy":  _fmt(v.get("accuracy"), True),
        "Val F1":        _fmt(v.get("f1")),
        "Val Log Loss":  _fmt(v.get("log_loss")),
        "Val Brier":     _fmt(v.get("brier_score")),
        "Val ROC-AUC":   _fmt(v.get("roc_auc")),
        "Test Accuracy": _fmt(t.get("accuracy"), True),
        "Test Brier":    _fmt(t.get("brier_score")),
    })

rows.append({
    "Model":          f"Calibrated {best_name} ⭐",
    "Val Accuracy":   _fmt(calibrated.get("val", {}).get("accuracy"), True),
    "Val F1":         _fmt(calibrated.get("val", {}).get("f1")),
    "Val Log Loss":   _fmt(calibrated.get("val", {}).get("log_loss")),
    "Val Brier":      _fmt(calibrated.get("val", {}).get("brier_score")),
    "Val ROC-AUC":    _fmt(calibrated.get("val", {}).get("roc_auc")),
    "Test Accuracy":  _fmt(calibrated.get("test", {}).get("accuracy"), True),
    "Test Brier":     _fmt(calibrated.get("test", {}).get("brier_score")),
})

st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with st.expander("ℹ️ What do these metrics mean?"):
    st.markdown("""
    | Metric | What it measures | Target for football prediction |
    |--------|-----------------|-------------------------------|
    | **Accuracy** | % of matches correctly predicted (Win/Draw/Loss) | 55–65% is realistic for 3-class football |
    | **F1 (weighted)** | Balances precision and recall across all classes | >0.55 is good |
    | **Log Loss** | Measures probability quality (not just classification) | Lower = better; <0.9 is good |
    | **Brier Score** | Mean squared error of predicted probabilities | 0=perfect, 0.33=random; <0.20 is good |
    | **ROC-AUC** | Discriminative ability (one-vs-rest) | >0.70 is strong |
    | **Calibration** | Are 70% confident predictions correct ~70% of the time? | Curve close to diagonal = well calibrated |
    """)

render_footer()
