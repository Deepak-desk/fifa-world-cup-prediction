"""
02_Match_Predictor.py — Match Predictor page
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import pickle
import sys
import os
sys.path.append(os.getcwd())

from config.config import FLAG_MAP
from utils.utils import predict_match_probs
from theme import inject_theme, COLORS, apply_plotly_theme, render_footer

inject_theme()

st.markdown('<div class="hero-title">Match Predictor</div>', unsafe_allow_html=True)
st.markdown('<div style="color:#A0A0A5; margin-bottom: 20px;">Run a minute-by-minute match simulation powered by the XGBoost model.</div>', unsafe_allow_html=True)

@st.cache_data
def load_resources():
    try:
    from simulation.simulator import load_latest_stats
        stats = load_latest_stats()
        model_path = 'models/best_model_calibrated.pkl' if os.path.exists('models/best_model_calibrated.pkl') else 'models/best_model.pkl'
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        with open('models/model_features.pkl', 'rb') as f:
            features = pickle.load(f)
        prob_df = pd.read_csv('data/champion_probabilities.csv')
        return stats, model, features, prob_df['Team'].tolist()
    except Exception as e:
        st.error(f"Failed to load resources: {e}")
        return {}, None, [], []

stats, model, features, teams = load_resources()

if not teams or model is None:
    st.info("Loading model... Please run data processing first.")
    st.stop()

# ── Select Teams ──────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">Select Teams</div>', unsafe_allow_html=True)
col1, col2 = st.columns(2)
with col1:
    team1 = st.selectbox("Home Team (Team 1)", teams, index=teams.index("Argentina") if "Argentina" in teams else 0)
with col2:
    team2 = st.selectbox("Away Team (Team 2)", teams, index=teams.index("France") if "France" in teams else 1)

n_sims = st.slider("Number of Simulations (Monte Carlo)", 100, 5000, 1000, 100)

if st.button("⚽ Run Match Simulation", type="primary", use_container_width=True):
    if team1 == team2:
        st.error("Please select two different teams.")
    else:
        with st.spinner(f"Loading Match Predictions for {team1} vs {team2}..."):
            p_loss, p_draw, p_win = predict_match_probs(team1, team2, model, features, stats)
            
            fa = FLAG_MAP.get(team1,"🏳️")
            fb = FLAG_MAP.get(team2,"🏳️")

            st.markdown("---")
            
            # ── Prediction & Win Probabilities ────────────────────────────────
            st.markdown(f'<div class="section-title">Prediction: {fa} {team1} vs {fb} {team2}</div>', unsafe_allow_html=True)
            
            r1, r2, r3 = st.columns(3)
            with r1:
                st.markdown(f"""
                <div class="metric-card" style="border-left: 4px solid {COLORS['primary']};">
                    <div class="card-title">{fa} {team1} Win</div>
                    <div class="card-value">{p_win*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
            with r2:
                st.markdown(f"""
                <div class="metric-card" style="border-left: 4px solid {COLORS['text_secondary']};">
                    <div class="card-title">🤝 Draw</div>
                    <div class="card-value">{p_draw*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
            with r3:
                st.markdown(f"""
                <div class="metric-card" style="border-left: 4px solid {COLORS['error']};">
                    <div class="card-title">{fb} {team2} Win</div>
                    <div class="card-value">{p_loss*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)

            # Probability bar chart
            fig_bar = go.Figure(go.Bar(
                x=[p_win*100, p_draw*100, p_loss*100],
                y=[team1, "Draw", team2],
                orientation='h',
                marker_color=[COLORS['primary'], COLORS['text_secondary'], COLORS['error']],
                text=[f"{v:.1f}%" for v in [p_win*100, p_draw*100, p_loss*100]],
                textposition='auto',
                textfont=dict(color="white", size=12)
            ))
            fig_bar = apply_plotly_theme(fig_bar, height=200)
            fig_bar.update_layout(xaxis=dict(range=[0, 100], showgrid=False))
            st.plotly_chart(fig_bar, use_container_width=True)

            # ── Match Statistics (Monte Carlo) ────────────────────────────────
            st.markdown('<div class="section-title">Match Statistics (Monte Carlo)</div>', unsafe_allow_html=True)
            
            rng = np.random.default_rng(42)
            _p = np.array([p_win, p_draw, p_loss], dtype=np.float64)
            _p = np.clip(_p, 0, None)
            _p /= _p.sum()
            outcomes = rng.choice(['win', 'draw', 'loss'], size=n_sims, p=_p)

            lambda1 = stats.get(team1, {}).get('avg_scored', 1.2)
            lambda2 = stats.get(team2, {}).get('avg_scored', 1.0)
            goals1 = rng.poisson(lambda1, n_sims)
            goals2 = rng.poisson(lambda2, n_sims)

            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="card-title">Expected Goals: {fa} {team1}</div>
                    <div class="card-value">{goals1.mean():.2f}</div>
                </div>
                """, unsafe_allow_html=True)
            with c2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="card-title">Expected Goals: {fb} {team2}</div>
                    <div class="card-value">{goals2.mean():.2f}</div>
                </div>
                """, unsafe_allow_html=True)

            # ── Timeline ──────────────────────────────────────────────────────
            st.markdown('<div class="section-title">Simulated Match Timeline</div>', unsafe_allow_html=True)
            g1 = int(rng.poisson(lambda1))
            g2 = int(rng.poisson(lambda2))
            minutes1 = sorted(rng.integers(1, 91, size=g1).tolist()) if g1 > 0 else []
            minutes2 = sorted(rng.integers(1, 91, size=g2).tolist()) if g2 > 0 else []

            events = [(m, f"⚽ GOAL — {team1} ({m}')", COLORS['primary']) for m in minutes1] + \
                     [(m, f"⚽ GOAL — {team2} ({m}')", COLORS['error']) for m in minutes2]
            events.sort()

            if events:
                for _, text, color in events:
                    st.markdown(f"""
                    <div style='background:{COLORS["bg_surface"]}; border-left:4px solid {color}; padding:12px 16px; margin:8px 0; border-radius:6px; color:{COLORS["text_primary"]}; font-weight:500; font-size:14px;'>
                        {text}
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div style='background:{COLORS["bg_surface"]}; border-left:4px solid {COLORS["text_secondary"]}; padding:12px 16px; margin:8px 0; border-radius:6px; color:{COLORS["text_secondary"]}; font-size:14px;'>
                    No goals in this sample match (0-0 draw).
                </div>
                """, unsafe_allow_html=True)

            st.markdown(f'<div class="card-title" style="margin-top: 16px; text-align:center; font-size: 18px;">Final Score: {fa} {team1} {g1} — {g2} {fb} {team2}</div>', unsafe_allow_html=True)
            
            # ── Prediction Confidence / Explanation Hint ──────────────────────
            st.info("💡 To understand why the model made this specific prediction, visit the **SHAP Explainability** page in the Analytics section.")

render_footer()
