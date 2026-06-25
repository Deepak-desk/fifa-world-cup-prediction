import streamlit as st
import pandas as pd
import json
import plotly.graph_objects as go

st.title("⚖️ Model Comparison — Rigorous Selection")
st.markdown("Three models were trained and evaluated on the same time-based splits. The best was selected automatically by validation accuracy.")

@st.cache_data
def load_metrics():
    try:
        with open('models/model_metrics.json') as f:
            return json.load(f)
    except Exception:
        return None

data = load_metrics()

if data is None:
    st.error("⚠️ `model_metrics.json` not found. Please run `model_training.py`.")
    st.stop()

best = data["best_model"]
results = data["results"]

# Build comparison DataFrame
rows = []
for model_name, metrics in results.items():
    v = metrics.get("val",{})
    t = metrics.get("test",{})
    rows.append({
        "Model":         f"🏆 {model_name}" if model_name == best else model_name,
        "Val Accuracy":  f"{v['accuracy']*100:.1f}%" if v.get('accuracy') else "N/A",
        "Test Accuracy": f"{t['accuracy']*100:.1f}%" if t.get('accuracy') else "N/A",
        "Val F1":        f"{v['f1']:.3f}"            if v.get('f1') else "N/A",
        "Val Log Loss":  f"{v['log_loss']:.3f}"      if v.get('log_loss') else "N/A",
        "_acc":          v.get('accuracy') or 0,
    })

df_table = pd.DataFrame(rows).sort_values("_acc", ascending=False).drop(columns=["_acc"])
st.subheader("Summary Table")
st.dataframe(df_table, use_container_width=True, hide_index=True)

st.markdown("---")

model_names = list(results.keys())
val_accs = [results[m]["val"].get("accuracy",0)*100 for m in model_names]
colors = ["#FFD700" if m == best else "#4a5568" for m in model_names]

st.subheader("Validation Accuracy Comparison")
fig = go.Figure(go.Bar(
    x=model_names, y=val_accs, marker_color=colors,
    text=[f"{v:.1f}%" for v in val_accs],
    textposition="outside", textfont=dict(color="white",size=16),
))
fig.update_layout(template="plotly_dark",paper_bgcolor="#0e1117",plot_bgcolor="#1e2130",
                  yaxis=dict(title="Validation Accuracy (%)",range=[0,100]),height=400,showlegend=False)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Log Loss Comparison (Lower = Better)")
log_losses = [results[m]["val"].get("log_loss",0) for m in model_names]
fig2 = go.Figure(go.Bar(
    x=model_names, y=log_losses, marker_color=colors,
    text=[f"{v:.3f}" for v in log_losses],
    textposition="outside", textfont=dict(color="white",size=16),
))
fig2.update_layout(template="plotly_dark",paper_bgcolor="#0e1117",plot_bgcolor="#1e2130",
                   yaxis=dict(title="Log Loss",range=[0,max(log_losses)*1.3 if log_losses else 2]),
                   height=350,showlegend=False)
st.plotly_chart(fig2, use_container_width=True)

st.markdown("---")
st.info("**Why Log Loss matters:** A model predicting Win/Draw/Loss probabilities is penalized when it is confidently wrong. Log Loss captures this — lower is better.")
st.caption("All models trained on 2010–2021. Validated on 2022–2023. Tested on 2024+. Strictly time-based — no data leakage.")
