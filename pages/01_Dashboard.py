"""
01_Dashboard.py — Executive Dashboard for the FIFA WC 2026 Prediction Platform.
"""
import streamlit as st
import pandas as pd
import json
import plotly.graph_objects as go
import os

from theme import inject_theme, COLORS, apply_plotly_theme, render_footer
from config.config import FLAG_MAP

inject_theme()

st.markdown('<div class="hero-title">Executive Dashboard</div>', unsafe_allow_html=True)
st.markdown("Overview of the FIFA World Cup 2026 Prediction Model, driven by 10,000 Monte Carlo simulations and XGBoost.")

# ── Load Data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    try:
        prob_df = pd.read_csv("data/champion_probabilities.csv")
        prob_df = prob_df.sort_values("Probability (%)", ascending=False).reset_index(drop=True)
    except Exception:
        prob_df = pd.DataFrame()

    try:
        with open("models/model_metrics.json") as f:
            metrics = json.load(f)
    except Exception:
        metrics = {}
        
    try:
        archive_df = pd.read_csv("data/prediction_archive.csv").tail(5).iloc[::-1]
    except Exception:
        archive_df = pd.DataFrame()

    return prob_df, metrics, archive_df

prob_df, metrics, archive_df = load_data()

# ── Hero Section (Phase 3) ────────────────────────────────────────────────────
if not prob_df.empty:
    top1 = prob_df.iloc[0]
    top2 = prob_df.iloc[1] if len(prob_df) > 1 else None
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        flag = FLAG_MAP.get(top1["Team"], "🏳️")
        st.markdown(f"""
        <div class="champion-card">
            <div class="card-title">🏆 Predicted Champion</div>
            <div style="font-size:38px;">{flag}</div>
            <div class="card-value" style="color:{COLORS['champion']};">{top1['Team']}</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="card-title">Championship Probability</div>
            <div class="card-value">{top1['Probability (%)']:.1f}%</div>
            <div style="color:{COLORS['text_secondary']}; font-size:13px; margin-top:8px;">Based on 10,000 simulations</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col3:
        if top2 is not None:
            flag2 = FLAG_MAP.get(top2["Team"], "🏳️")
            st.markdown(f"""
            <div class="metric-card">
                <div class="card-title">Most Likely Finalist</div>
                <div style="font-size:24px; margin-bottom:4px;">{flag2}</div>
                <div class="card-value" style="font-size:24px;">{top2['Team']}</div>
                <div style="color:{COLORS['text_secondary']}; font-size:13px; margin-top:8px;">{top2['Probability (%)']:.1f}% Championship Prob</div>
            </div>
            """, unsafe_allow_html=True)

st.markdown("---")

# ── Key Metrics ───────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">Model Confidence & Simulation Specs</div>', unsafe_allow_html=True)

m_col1, m_col2, m_col3, m_col4 = st.columns(4)

# Get metrics
acc = metrics.get("calibrated", {}).get("test", {}).get("accuracy", 0.60)
logloss = metrics.get("calibrated", {}).get("test", {}).get("log_loss", 0.87)

with m_col1:
    st.markdown(f"""
    <div class="metric-card" style="text-align:center;">
        <div class="card-title">Test Accuracy</div>
        <div class="card-value">{acc*100:.1f}%</div>
    </div>
    """, unsafe_allow_html=True)
    
with m_col2:
    st.markdown(f"""
    <div class="metric-card" style="text-align:center;">
        <div class="card-title">Log Loss</div>
        <div class="card-value">{logloss:.2f}</div>
    </div>
    """, unsafe_allow_html=True)
    
with m_col3:
    st.markdown(f"""
    <div class="metric-card" style="text-align:center;">
        <div class="card-title">Base Model</div>
        <div class="card-value" style="font-size:22px; padding-top:10px;">XGBoost</div>
    </div>
    """, unsafe_allow_html=True)
    
with m_col4:
    st.markdown(f"""
    <div class="metric-card" style="text-align:center;">
        <div class="card-title">Simulations / Run</div>
        <div class="card-value">10,000</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ── Analytics Charts ──────────────────────────────────────────────────────────
c_col1, c_col2 = st.columns([2, 1])

with c_col1:
    st.markdown('<div class="card-title" style="margin-bottom:16px;">Top 10 Contenders</div>', unsafe_allow_html=True)
    if not prob_df.empty:
        top10 = prob_df.head(10).copy()
        top10 = top10.sort_values("Probability (%)", ascending=True) # For horizontal bar chart
        
        fig = go.Figure(go.Bar(
            x=top10["Probability (%)"],
            y=top10["Team"],
            orientation="h",
            marker_color=COLORS['primary'],
            text=[f"{v:.1f}%" for v in top10["Probability (%)"]],
            textposition="outside",
            textfont=dict(color=COLORS['text_primary'], size=11),
        ))
        # Highlight champion in gold
        colors = [COLORS['champion'] if t == top1["Team"] else COLORS['primary'] for t in top10["Team"]]
        fig.update_traces(marker_color=colors)
        
        fig = apply_plotly_theme(fig, height=350)
        fig.update_layout(xaxis=dict(title="Win Probability (%)", range=[0, max(top10["Probability (%)"]) * 1.2]))
        st.plotly_chart(fig, use_container_width=True)

with c_col2:
    st.markdown('<div class="card-title" style="margin-bottom:16px;">Recent Predictions</div>', unsafe_allow_html=True)
    if not archive_df.empty:
        for _, row in archive_df.iterrows():
            win_prob = row.get("Win Prob", 0) * 100
            pred_winner = row.get("Predicted Winner", "Draw")
            color = COLORS['success'] if pred_winner != "Draw" else COLORS['warning']
            st.markdown(f"""
            <div style="background:{COLORS['bg_surface']}; border-left:3px solid {color}; padding:10px; margin-bottom:8px; border-radius:4px; font-size:13px;">
                <div style="color:{COLORS['text_secondary']};">{row.get('Team A')} vs {row.get('Team B')}</div>
                <div style="font-weight:700; color:{COLORS['text_primary']}; margin-top:4px;">{pred_winner} ({win_prob:.1f}%)</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No recent predictions in archive. Try using the Match Predictor!")

render_footer()
