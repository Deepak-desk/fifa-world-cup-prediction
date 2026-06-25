"""
05_Tournament_Simulator.py — Tournament Simulator page
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import subprocess
import sys
import os

from theme import inject_theme, COLORS, apply_plotly_theme, render_footer
from config.config import FLAG_MAP

inject_theme()

st.markdown('<div class="hero-title">Tournament Simulator</div>', unsafe_allow_html=True)
st.markdown('<div style="color:#A0A0A5; margin-bottom: 20px;">Monte Carlo simulation of the FIFA World Cup 2026 — computing thousands of permutations to find the most probable outcomes.</div>', unsafe_allow_html=True)

# ── Load Data ────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("data/champion_probabilities.csv")
        return df.sort_values("Probability (%)", ascending=False).reset_index(drop=True)
    except Exception:
        return pd.DataFrame()

df = load_data()

# ── Sidebar controls ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="section-title" style="margin-top:0;">⚙️ Simulation Settings</div>', unsafe_allow_html=True)
    n_sims = st.select_slider(
        "Monte Carlo Runs",
        options=[1000, 2500, 5000, 10000],
        value=10000,
    )
    st.caption("Higher runs increase statistical confidence but take longer to process.")

    if st.button("🔄 Re-Run Simulation", type="primary", use_container_width=True):
        with st.spinner(f"Running {n_sims:,} Monte Carlo Tournament Simulations..."):
            result = subprocess.run(
                [sys.executable, "simulator.py"],
                capture_output=True, text=True, cwd=os.getcwd()
            )
            if result.returncode == 0:
                st.success("Simulation complete! Results updated.")
                st.cache_data.clear()
                st.rerun()
            else:
                st.error(f"Error executing simulator: {result.stderr[:500]}")

if df.empty:
    st.info("No simulation data found. Please select a run count in the sidebar and click **Re-Run Simulation**.")
    st.stop()

df["Rank"] = range(1, len(df) + 1)

# ── Top 3 KPI Cards ───────────────────────────────────────────────────────────
st.markdown('<div class="section-title">🏆 Top Contenders</div>', unsafe_allow_html=True)

medals = ["🥇", "🥈", "🥉"]
kpi_cols = st.columns(3)
for i in range(min(3, len(df))):
    row = df.iloc[i]
    flag = FLAG_MAP.get(row["Team"], "🏳️")
    with kpi_cols[i]:
        st.markdown(f"""
        <div class="champion-card" style="text-align:center;">
            <div style="font-size:32px; margin-bottom:8px;">{medals[i]} {flag}</div>
            <div class="card-value" style="color:{COLORS['champion']};">{row['Team']}</div>
            <div class="card-value">{row['Probability (%)']:.1f}%</div>
            <div class="card-title" style="margin-top:8px;">Championship Probability</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")

# ── Probability Bar Chart ─────────────────────────────────────────────────────
st.markdown('<div class="section-title">📊 All Teams — Championship Probability</div>', unsafe_allow_html=True)

fig = go.Figure(go.Bar(
    x=df["Team"],
    y=df["Probability (%)"],
    marker=dict(
        color=df["Probability (%)"],
        colorscale="YlOrRd",
        showscale=True,
        colorbar=dict(title=dict(text="Win %", font=dict(color=COLORS['text_primary'])), tickfont=dict(color=COLORS['text_primary'])),
    ),
    text=[f"{v:.1f}%" for v in df["Probability (%)"]],
    textposition="outside",
    textfont=dict(color=COLORS['text_primary'], size=10),
))
fig = apply_plotly_theme(fig, height=500)
fig.update_layout(
    yaxis=dict(title="Championship Probability (%)"),
    xaxis=dict(tickangle=-45, tickfont=dict(size=10)),
    margin=dict(t=30, b=120),
)
st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ── Distribution Histogram + Stats ────────────────────────────────────────────
left, right = st.columns(2)

with left:
    st.markdown('<div class="section-title">📈 Probability Distribution</div>', unsafe_allow_html=True)
    st.caption("How evenly distributed are the championship chances across all 48 teams?")
    fig2 = px.histogram(
        df, x="Probability (%)", nbins=15,
        color_discrete_sequence=[COLORS['champion']],
        labels={"Probability (%)": "Championship Probability (%)"},
    )
    fig2 = apply_plotly_theme(fig2, height=350)
    st.plotly_chart(fig2, use_container_width=True)

with right:
    st.markdown('<div class="section-title">📋 Simulation Statistics</div>', unsafe_allow_html=True)

    top5_combined = df.head(5)["Probability (%)"].sum()
    top10_combined = df.head(10)["Probability (%)"].sum()
    rest_combined = df.tail(38)["Probability (%)"].sum()
    gini_like = (df["Probability (%)"].max() - df["Probability (%)"].mean()) / df["Probability (%)"].std()

    stats_data = [
        ("🏆 Favourite", f"{df.iloc[0]['Team']}", f"{df.iloc[0]['Probability (%)']:.1f}%"),
        ("📊 Top 5 Combined", "Highest tier contenders", f"{top5_combined:.1f}%"),
        ("📊 Top 10 Combined", "Tournament strongholds", f"{top10_combined:.1f}%"),
        ("🎯 Field (38 teams)", "Underdogs & remaining teams", f"{rest_combined:.1f}%"),
        ("📐 Concentration (σ)", "Dominance factor", f"{gini_like:.2f}×"),
    ]

    for icon_label, desc, val in stats_data:
        st.markdown(f"""
        <div class="metric-card" style="display:flex; justify-content:space-between; align-items:center; border-left:3px solid {COLORS['champion']}; padding: 12px 16px;">
            <div>
                <div style="color:{COLORS['text_primary']}; font-size:14px; font-weight:600;">{icon_label}</div>
                <div style="color:{COLORS['text_secondary']}; font-size:12px;">{desc}</div>
            </div>
            <div style="color:{COLORS['champion']}; font-size:18px; font-weight:800;">{val}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")

# ── Confidence Bands Chart ─────────────────────────────────────────────────────
st.markdown('<div class="section-title">📉 Top 10 — Probability with Confidence Band</div>', unsafe_allow_html=True)
st.caption("±1 standard deviation estimated from binomial sampling variance across the Monte Carlo simulations.")

top10 = df.head(10).copy()
n = 10000
top10["sigma"] = np.sqrt(
    (top10["Probability (%)"] / 100) * (1 - top10["Probability (%)"] / 100) / n
) * 100

fig3 = go.Figure()
fig3.add_trace(go.Bar(
    x=top10["Team"],
    y=top10["Probability (%)"],
    error_y=dict(type="data", array=top10["sigma"].tolist(), visible=True, color=COLORS['text_secondary']),
    marker_color=COLORS['champion'],
    text=[f"{v:.1f}%" for v in top10["Probability (%)"]],
    textposition="outside",
    textfont=dict(color=COLORS['text_primary']),
))
fig3 = apply_plotly_theme(fig3, height=400)
fig3.update_layout(yaxis=dict(title="Championship Probability (%)"), margin=dict(t=20, b=60))
st.plotly_chart(fig3, use_container_width=True)

st.markdown("---")

# ── Full Results Table ────────────────────────────────────────────────────────
st.markdown('<div class="section-title">📋 Full Simulation Results</div>', unsafe_allow_html=True)
st.markdown('<div style="color:#A0A0A5; margin-bottom:12px;">Review the exact probability for all 48 participating teams. Use the column headers to sort.</div>', unsafe_allow_html=True)

display_df = df[["Rank", "Team", "Probability (%)"]].copy()
display_df["Probability (%)"] = display_df["Probability (%)"].round(2)
display_df["Flag"] = display_df["Team"].apply(lambda t: FLAG_MAP.get(t, "🏳️"))
display_df = display_df[["Rank", "Flag", "Team", "Probability (%)"]]

# Streamlit native dataframe allows search and download inherently
st.dataframe(display_df, use_container_width=True, hide_index=True)

csv = display_df.to_csv(index=False)
st.download_button("⬇️ Download CSV", csv, "data/champion_probabilities.csv", "text/csv")

render_footer()
