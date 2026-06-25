"""
06_Tournament_Bracket.py — Tournament Bracket page
"""
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import sys, os
sys.path.append(os.getcwd())

from config.config import FLAG_MAP
from theme import inject_theme, COLORS, render_footer

inject_theme()

st.markdown('<div class="hero-title">Tournament Bracket</div>', unsafe_allow_html=True)
st.markdown('<div style="color:#A0A0A5; margin-bottom: 20px;">Predicted knockout bracket matchups based on the highest Elo rating seeds, with championship probabilities.</div>', unsafe_allow_html=True)

@st.cache_data
def load_data():
    try:
    from config.config import QUALIFIED_TEAMS_48
        prob_df = pd.read_csv('data/champion_probabilities.csv')
        prob_dict = dict(zip(prob_df['Team'], prob_df['Probability (%)']))
    from simulation.simulator import load_latest_stats
        stats = load_latest_stats()
        return prob_dict, stats, QUALIFIED_TEAMS_48
    except Exception:
        return {}, {}, []

prob_dict, stats, teams = load_data()

if not teams:
    st.info("Data not available. Please run data processing and simulations first.")
    st.stop()

sorted_teams = sorted(teams, key=lambda t: stats.get(t, {}).get('elo', 1500), reverse=True)

# Build 8 R32 matchups from top seeds
r32 = [(sorted_teams[i], sorted_teams[47-i]) for i in range(8)]

def team_card(team, prob_dict):
    flag = FLAG_MAP.get(team, "🏳️")
    prob = prob_dict.get(team, 0)
    return f"""
    <div style="background:{COLORS['bg_surface']}; border:1px solid {COLORS['border']}; border-radius:6px; padding:8px 12px; margin:4px 0; display:flex; justify-content:space-between; align-items:center;">
        <span style="font-size:14px; color:{COLORS['text_primary']}; font-weight:600;">{flag} {team}</span>
        <span style="font-size:12px; color:{COLORS['champion']}; font-weight:700;">{prob:.1f}%</span>
    </div>"""

def matchup_html(t1, t2):
    return f"""
    <div class="metric-card" style="padding:12px; margin-bottom:16px;">
        {team_card(t1, prob_dict)}
        <div style="text-align:center; color:{COLORS['text_secondary']}; font-size:11px; padding:4px 0; font-weight:700;">VS</div>
        {team_card(t2, prob_dict)}
    </div>"""

st.markdown('<div class="section-title">Round of 16 — Predicted Matchups</div>', unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)
cols = [col1, col2, col3, col4]
for i, (t1, t2) in enumerate(r32):
    with cols[i % 4]:
        st.markdown(matchup_html(t1, t2), unsafe_allow_html=True)

st.markdown("---")

st.markdown('<div class="section-title">Championship Probability — Top 10 Bracket</div>', unsafe_allow_html=True)
top10 = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)[:10]

for rank, (team, prob) in enumerate(top10, 1):
    flag = FLAG_MAP.get(team, "🏳️")
    bar_width = int(prob / top10[0][1] * 100) if top10[0][1] > 0 else 0
    st.markdown(f"""
    <div style="display:flex; align-items:center; margin:8px 0; background:{COLORS['bg_surface']}; padding:10px 16px; border-radius:8px; border-left:3px solid {COLORS['champion']};">
        <span style="width:30px; color:{COLORS['text_secondary']}; font-size:13px; font-weight:700;">#{rank}</span>
        <span style="width:160px; font-size:15px; font-weight:600; color:{COLORS['text_primary']};">{flag} {team}</span>
        <div style="flex:1; background:{COLORS['bg_dark']}; border-radius:4px; height:12px; margin:0 15px; overflow:hidden;">
            <div style="width:{bar_width}%; background:{COLORS['primary']}; height:100%; border-radius:4px;"></div>
        </div>
        <span style="width:60px; text-align:right; color:{COLORS['champion']}; font-weight:800; font-size:15px;">{prob:.1f}%</span>
    </div>""", unsafe_allow_html=True)

render_footer()
