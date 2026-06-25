"""
03_Team_Comparison.py — Team Comparison page
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import sys, os
sys.path.append(os.getcwd())

from config.config import FLAG_MAP
from theme import inject_theme, COLORS, apply_plotly_theme, render_footer

inject_theme()

st.markdown('<div class="hero-title">Team Comparison</div>', unsafe_allow_html=True)
st.markdown('<div style="color:#A0A0A5; margin-bottom: 20px;">Head-to-head analysis of attack, defense, form, Elo, and championship probability.</div>', unsafe_allow_html=True)

@st.cache_data
def load_data():
    try:
        feat_df = pd.read_csv('data/processed_features.csv')
        feat_df['date'] = pd.to_datetime(feat_df['date'])
        prob_df = pd.read_csv('data/champion_probabilities.csv')
        return feat_df, prob_df
    except Exception:
        return pd.DataFrame(), pd.DataFrame()

feat_df, prob_df = load_data()

if feat_df.empty or prob_df.empty:
    st.info("Data not available. Please run data processing and simulations first.")
    st.stop()

teams = prob_df['Team'].tolist()

st.markdown('<div class="section-title">Select Teams</div>', unsafe_allow_html=True)
col1, col2 = st.columns(2)
with col1:
    team_a = st.selectbox("Home Team (Team A)", teams, index=teams.index("Argentina") if "Argentina" in teams else 0)
with col2:
    team_b = st.selectbox("Away Team (Team B)", teams, index=teams.index("France") if "France" in teams else 1)

def get_stats(team):
    td = feat_df[(feat_df['team_A']==team)|(feat_df['team_B']==team)].sort_values('date',ascending=False)
    if td.empty:
        return {'elo':1500,'attack':1.0,'defense':1.0,'win_rate':0.5,'gd':0,'last_10_pts':15,'clean_sheet_rate':0.25}
    last = td.iloc[0]
    isA = last['team_A'] == team

    def g(col_a, col_b, default=0.0):
        col = col_a if isA else col_b
        return float(last[col]) if col in last.index else default

    return {
        'elo':              g('elo_team_A',               'elo_team_B',               1500),
        'attack':           g('team_A_avg_goals_scored',  'team_B_avg_goals_scored',  1.0),
        'defense':          g('team_A_avg_goals_conceded','team_B_avg_goals_conceded', 1.0),
        'win_rate':         g('team_A_last_5_win_rate',   'team_B_last_5_win_rate',   0.5),
        'gd':               g('team_A_last_10_goal_difference','team_B_last_10_goal_difference', 0),
        'last_10_pts':      g('last_10_pts_A',            'last_10_pts_B',            15.0),
        'clean_sheet_rate': g('clean_sheet_rate_A',       'clean_sheet_rate_B',       0.25),
    }

sa = get_stats(team_a)
sb = get_stats(team_b)
prob_a = prob_df.loc[prob_df['Team']==team_a,'Probability (%)'].values
prob_b = prob_df.loc[prob_df['Team']==team_b,'Probability (%)'].values
prob_a = prob_a[0] if len(prob_a) else 0.0
prob_b = prob_b[0] if len(prob_b) else 0.0

fa = FLAG_MAP.get(team_a,"🏳️")
fb = FLAG_MAP.get(team_b,"🏳️")

st.markdown("---")

# ── Head-to-Head Header ───────────────────────────────────────────────────────
h1, h2, h3 = st.columns([2,1,2])
with h1:
    st.markdown(f"""
    <div style="text-align:center; padding:20px; background:{COLORS['bg_surface']}; border-radius:12px; border-top:4px solid {COLORS['primary']};">
        <div style="font-size:48px;">{fa}</div>
        <div style="font-size:24px; font-weight:800; color:{COLORS['text_primary']}; margin:8px 0;">{team_a}</div>
        <div style="font-size:32px; font-weight:900; color:{COLORS['champion']};">{prob_a:.1f}%</div>
        <div class="card-title">Championship %</div>
    </div>
    """, unsafe_allow_html=True)
with h2:
    st.markdown(f"""
    <div style="display:flex; height:100%; align-items:center; justify-content:center;">
        <div style="font-size:24px; font-weight:800; color:{COLORS['text_secondary']};">VS</div>
    </div>
    """, unsafe_allow_html=True)
with h3:
    st.markdown(f"""
    <div style="text-align:center; padding:20px; background:{COLORS['bg_surface']}; border-radius:12px; border-top:4px solid {COLORS['error']};">
        <div style="font-size:48px;">{fb}</div>
        <div style="font-size:24px; font-weight:800; color:{COLORS['text_primary']}; margin:8px 0;">{team_b}</div>
        <div style="font-size:32px; font-weight:900; color:{COLORS['champion']};">{prob_b:.1f}%</div>
        <div class="card-title">Championship %</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ── Radar Chart ───────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">Attribute Radar</div>', unsafe_allow_html=True)

categories = ['Elo (norm)', 'Attack', 'Defense (inv)', 'Win Rate', 'GD (norm)', 'Momentum']

def normalize(val, lo, hi):
    return max(0, min(1, (val - lo) / (hi - lo + 0.001))) * 100

vals_a = [
    normalize(sa['elo'],   1400, 2000),
    normalize(sa['attack'], 0.5,  3.0),
    normalize(1/(sa['defense']+0.01), 0, 2),
    sa['win_rate'] * 100,
    normalize(sa['gd'], -30, 30),
    normalize(sa['last_10_pts'], 0, 30),
]
vals_b = [
    normalize(sb['elo'],   1400, 2000),
    normalize(sb['attack'], 0.5,  3.0),
    normalize(1/(sb['defense']+0.01), 0, 2),
    sb['win_rate'] * 100,
    normalize(sb['gd'], -30, 30),
    normalize(sb['last_10_pts'], 0, 30),
]

def hex_to_rgba(hex_color: str, alpha: float = 0.15) -> str:
    h = hex_color.lstrip('#')
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"

fig_radar = go.Figure()
for team_name, vals, color in [(team_a, vals_a, COLORS['primary']), (team_b, vals_b, COLORS['error'])]:
    fig_radar.add_trace(go.Scatterpolar(
        r=vals + [vals[0]], theta=categories + [categories[0]],
        fill='toself', name=team_name,
        line=dict(color=color, width=2),
        fillcolor=hex_to_rgba(color, 0.2),
        marker=dict(color=color)
    ))

fig_radar = apply_plotly_theme(fig_radar, height=500)
fig_radar.update_layout(
    polar=dict(
        radialaxis=dict(visible=True, range=[0, 100], gridcolor=COLORS['border']),
        angularaxis=dict(gridcolor=COLORS['border'], tickfont=dict(color=COLORS['text_secondary']))
    ),
    legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="center", x=0.5)
)
st.plotly_chart(fig_radar, use_container_width=True)

st.markdown("---")

# ── Head-to-Head Stats Table ──────────────────────────────────────────────────
st.markdown('<div class="section-title">Head-to-Head Statistics</div>', unsafe_allow_html=True)
stats_df = pd.DataFrame({
    'Metric': ['Elo Rating', 'Avg Goals Scored', 'Avg Goals Conceded', 'Last 5 Win Rate', 'Last 10 GD', 'Championship %'],
    team_a: [f"{sa['elo']:.0f}", f"{sa['attack']:.2f}", f"{sa['defense']:.2f}",
             f"{sa['win_rate']*100:.1f}%", f"{sa['gd']:+.0f}", f"{prob_a:.1f}%"],
    team_b: [f"{sb['elo']:.0f}", f"{sb['attack']:.2f}", f"{sb['defense']:.2f}",
             f"{sb['win_rate']*100:.1f}%", f"{sb['gd']:+.0f}", f"{prob_b:.1f}%"],
})
st.dataframe(stats_df, use_container_width=True, hide_index=True)

render_footer()
