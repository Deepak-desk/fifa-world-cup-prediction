import streamlit as st
import pandas as pd
import json
import plotly.figure_factory as ff
import plotly.graph_objects as go
import numpy as np

st.title("📊 Model Performance Audit")
st.markdown("Full transparency on the model's predictive quality across train, validation, and test splits.")

@st.cache_data
def load_metrics():
    try:
        with open('model_metrics.json') as f:
            return json.load(f)
    except Exception:
        return None

data = load_metrics()

if data is None:
    st.error("⚠️ `model_metrics.json` not found. Please run `model_training.py` to generate metrics.")
    st.stop()

best = data["best_model"]
results = data["results"]
model_data = results[best]

st.subheader(f"🏆 Best Model: {best}")
st.caption(f"Selected automatically by highest validation accuracy from {len(results)} candidates.")
st.markdown("---")

c1, c2, c3, c4, c5 = st.columns(5)
cards = [
    (c1, "Train Accuracy",  f"{model_data['train']['accuracy']*100:.1f}%" if model_data['train']['accuracy'] else "N/A"),
    (c2, "Val Accuracy",    f"{model_data['val']['accuracy']*100:.1f}%"   if model_data['val']['accuracy'] else "N/A"),
    (c3, "Test Accuracy",   f"{model_data['test']['accuracy']*100:.1f}%"  if model_data['test']['accuracy'] else "N/A"),
    (c4, "F1 Score (Val)",  f"{model_data['val']['f1']:.3f}"              if model_data['val']['f1'] else "N/A"),
    (c5, "Log Loss (Val)",  f"{model_data['val']['log_loss']:.3f}"        if model_data['val']['log_loss'] else "N/A"),
]
for col, label, val in cards:
    with col:
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,#1e2130,#252b3b);border-left:4px solid #FFD700;
                    border-radius:10px;padding:20px;text-align:center;box-shadow:0 4px 15px rgba(0,0,0,0.3);">
            <div style="font-size:32px;font-weight:900;color:#FFD700;">{val}</div>
            <div style="font-size:12px;color:#aaa;text-transform:uppercase;letter-spacing:1px;margin-top:4px;">{label}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
st.subheader("Confusion Matrix — Validation Set")
st.caption("Rows = Actual  |  Columns = Predicted  |  0=Loss, 1=Draw, 2=Win")

if model_data["val"]["confusion_matrix"]:
    cm = np.array(model_data["val"]["confusion_matrix"])
    labels = ["Loss (0)", "Draw (1)", "Win (2)"]
    fig_cm = ff.create_annotated_heatmap(z=cm.tolist(), x=labels, y=labels,
                                         colorscale="YlOrRd", showscale=True)
    fig_cm.update_layout(template="plotly_dark",paper_bgcolor="#0e1117",plot_bgcolor="#0e1117",
                         height=400,xaxis_title="Predicted",yaxis_title="Actual",font=dict(color="white"))
    st.plotly_chart(fig_cm, use_container_width=True)

st.markdown("---")
st.subheader("Accuracy Across Splits")
splits = ["train","val","test"]
labels_s = ["Training","Validation","Test"]
acc_vals = [model_data[s]["accuracy"] for s in splits]
fig_acc = go.Figure()
fig_acc.add_trace(go.Scatter(
    x=labels_s, y=[v*100 if v else None for v in acc_vals],
    mode='lines+markers+text',
    text=[f"{v*100:.1f}%" if v else "N/A" for v in acc_vals],
    textposition='top center',
    line=dict(color='#FFD700',width=3), marker=dict(size=12,color='#FFD700'),
))
fig_acc.update_layout(template="plotly_dark",paper_bgcolor="#0e1117",plot_bgcolor="#1e2130",
                      yaxis=dict(range=[0,100],title="Accuracy (%)"),height=350)
st.plotly_chart(fig_acc, use_container_width=True)

st.markdown("---")
st.caption(f"Model trained on {data.get('feature_count','?')} features using time-based split (2010–2021 / 2022–2023 / 2024+). No data leakage.")
