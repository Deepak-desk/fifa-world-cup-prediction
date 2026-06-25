"""
04_Team_Profiles.py — Team Profiles page
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import sys, os
sys.path.append(os.getcwd())

from config.config import FLAG_MAP, WC_TITLES
from theme import inject_theme, COLORS, apply_plotly_theme, render_footer

inject_theme()

st.markdown('<div class="hero-title">Team Profiles</div>', unsafe_allow_html=True)
st.markdown('<div style="color:#A0A0A5; margin-bottom: 20px;">Deep dive into performance metrics, recent form, and predicted trajectory.</div>', unsafe_allow_html=True)

@st.cache_data
def load_data():
    from config.config import QUALIFIED_TEAMS_48
    from simulation.simulator import load_latest_stats
    stats = load_latest_stats()
    try:
        prob_df = pd.read_csv('data/champion_probabilities.csv')
    except Exception:
        prob_df = pd.DataFrame(columns=['Team','Probability (%)'])
    try:
        feat_df = pd.read_csv('data/processed_features.csv')
        feat_df['date'] = pd.to_datetime(feat_df['date'])
    except Exception:
        feat_df = pd.DataFrame()
    return stats, prob_df, feat_df, QUALIFIED_TEAMS_48

stats, prob_df, feat_df, QUALIFIED_TEAMS_48 = load_data()

if not stats:
    st.info("Data not loaded. Please run data processing.")
    st.stop()

# ── Selection ────────────────────────────────────────────────────────────────
team = st.selectbox("Select a Team", QUALIFIED_TEAMS_48,
                    index=QUALIFIED_TEAMS_48.index("Argentina") if "Argentina" in QUALIFIED_TEAMS_48 else 0)

flag       = FLAG_MAP.get(team,"🏳️")
team_stats = stats.get(team,{})
win_prob_r = prob_df[prob_df['Team']==team]
win_prob   = win_prob_r['Probability (%)'].values[0] if not win_prob_r.empty else 0.0
titles     = WC_TITLES.get(team,0)

prob_df_sorted = prob_df.sort_values('Probability (%)', ascending=False).reset_index(drop=True)
rank_row = prob_df_sorted[prob_df_sorted['Team']==team]
sim_rank = rank_row.index[0]+1 if not rank_row.empty else "N/A"

# ── Recent Form ──────────────────────────────────────────────────────────────
form_letters = []
if not feat_df.empty:
    team_matches = feat_df[(feat_df['team_A']==team) | (feat_df['team_B']==team)].tail(5)
    for _,row in team_matches.iterrows():
        t = row['target'] if row['team_A']==team else (2-int(row['target']))
        form_letters.append('W' if t==2 else ('D' if t==1 else 'L'))

# ── Profile Header ───────────────────────────────────────────────────────────
st.markdown(f"""
<div class="champion-card" style="display:flex; justify-content:space-between; align-items:center;">
    <div>
        <div style="font-size:64px; line-height:1;">{flag}</div>
        <div style="font-size:42px; font-weight:900; color:{COLORS['text_primary']}; margin-top:8px;">{team}</div>
        <div style="color:{COLORS['text_secondary']}; font-size:16px;">Simulation Rank: #{sim_rank}</div>
    </div>
    <div style="text-align:right;">
        <div style="font-size:14px; color:{COLORS['text_secondary']}; text-transform:uppercase;">Championship Probability</div>
        <div style="font-size:48px; font-weight:900; color:{COLORS['champion']};">{win_prob:.1f}%</div>
        <div style="font-size:14px; color:{COLORS['text_secondary']}; text-transform:uppercase; margin-top:16px;">Elo Rating</div>
        <div style="font-size:32px; font-weight:900; color:{COLORS['text_primary']};">{team_stats.get('elo',1500):.0f}</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── KPI Badges ───────────────────────────────────────────────────────────────
cols = st.columns(4)
badges = [
    ("🏆", "World Cup Titles", str(titles) if titles else "0", COLORS['champion']),
    ("⚔️", "Attack (Avg Goals)", f"{team_stats.get('avg_scored',1.0):.2f}", COLORS['primary']),
    ("🛡️", "Defense (Conceded)", f"{team_stats.get('avg_conceded',1.0):.2f}", COLORS['warning']),
    ("🔥", "Unbeaten Streak", str(int(team_stats.get('unbeaten',0))), COLORS['success']),
]
for col,(icon,lbl,val,color) in zip(cols,badges):
    with col:
        st.markdown(f"""
        <div class="metric-card" style="border-top:4px solid {color}; text-align:center;">
            <div style="font-size:24px; margin-bottom:8px;">{icon}</div>
            <div class="card-title">{lbl}</div>
            <div class="card-value">{val}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("---")

left_col, right_col = st.columns(2)

with left_col:
    st.markdown('<div class="section-title">Radar Profile</div>', unsafe_allow_html=True)
    # Simple radar chart for team profile
    radar_categories = ['Win Rate', 'Attack (xG)', 'Defense', 'Clean Sheets', 'Momentum']
    
    # Normalize for radar (0 to 1 roughly)
    wr = min(1.0, team_stats.get('win_rate', 0.5))
    att = min(1.0, team_stats.get('avg_scored', 1.0) / 3.0)
    # Defense is inverse (lower goals conceded is better)
    defense = min(1.0, max(0.0, 1.0 - (team_stats.get('avg_conceded', 1.0) / 2.5)))
    cs = min(1.0, team_stats.get('clean_sheet_rate', 0.25))
    mom = min(1.0, team_stats.get('last_10_pts', 15) / 30.0)
    
    radar_values = [wr, att, defense, cs, mom]
    
    fig_radar = go.Figure(data=go.Scatterpolar(
        r=radar_values + [radar_values[0]],
        theta=radar_categories + [radar_categories[0]],
        fill='toself',
        fillcolor='rgba(0, 122, 255, 0.2)',
        line=dict(color=COLORS['primary'], width=2),
        marker=dict(size=6, color=COLORS['primary']),
    ))
    fig_radar.update_layout(
        polar=dict(
            radialaxis=dict(visible=False, range=[0, 1]),
            angularaxis=dict(tickfont=dict(color=COLORS['text_secondary'], size=12)),
            bgcolor='rgba(0,0,0,0)'
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        height=300, margin=dict(l=40, r=40, t=20, b=20)
    )
    st.plotly_chart(fig_radar, use_container_width=True)

with right_col:
    st.markdown('<div class="section-title">Recent Form & Stats</div>', unsafe_allow_html=True)
    
    if form_letters:
        html = "".join([
            f'<span style="background:{COLORS["success"] if l=="W" else (COLORS["border"] if l=="D" else COLORS["error"])};'
            f'color:{"#000" if l=="W" else "#fff"}; padding:6px 12px; border-radius:4px;'
            f'font-weight:bold; margin-right:6px; display:inline-block;">{l}</span>'
            for l in form_letters
        ])
        st.markdown(html, unsafe_allow_html=True)
    else:
        st.write("No recent match data.")

    st.markdown("<br>", unsafe_allow_html=True)
    
    # Key Stats Table
    stats_df = pd.DataFrame({
        "Statistic":  ["Last 5 Win Rate", "Last 10 Goal Difference", "Last 10 Points", "Opponent Quality (Elo)", "Days Since Last Match"],
        "Value": [
            f"{team_stats.get('win_rate',0.5)*100:.1f}%",
            f"{team_stats.get('gd',0):+.0f}",
            f"{team_stats.get('last_10_pts',15):.0f} / 30",
            f"{team_stats.get('avg_opp_elo',1500):.0f}",
            f"{team_stats.get('days_since',30):.0f} days",
        ]
    })
    st.dataframe(stats_df, use_container_width=True, hide_index=True)

st.markdown("---")

# ── Predicted Tournament Path ──────────────────────────────────────────────────
st.markdown('<div class="section-title">Predicted Tournament Path</div>', unsafe_allow_html=True)

rounds = ["🏟️ Group Stage", "🔵 Round of 32", "⚽ Round of 16", "🏅 Quarter-Final", "🥈 Semi-Final", "🏆 Final", "🎊 Champion"]
if win_prob >= 15: depth = 7
elif win_prob >= 8: depth = 6
elif win_prob >= 4: depth = 5
elif win_prob >= 2: depth = 4
elif win_prob >= 1: depth = 3
else: depth = 2

path_cols = st.columns(len(rounds))
for i, stage in enumerate(rounds):
    with path_cols[i]:
        if i < depth:
            bg_color = COLORS['primary'] if i == depth-1 else COLORS['bg_surface']
            border = COLORS['primary'] if i == depth-1 else COLORS['success']
            st.markdown(f"""
            <div style="border-top:4px solid {border}; background:{bg_color}; border-radius:8px; padding:12px 8px; text-align:center; height:100%;">
                <div style="font-size:12px; font-weight:700;">{stage}</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="border-top:4px solid {COLORS['border']}; opacity:0.3; border-radius:8px; padding:12px 8px; text-align:center; height:100%;">
                <div style="font-size:12px; font-weight:700;">{stage}</div>
            </div>""", unsafe_allow_html=True)

st.caption(f"Path estimate based on {win_prob:.1f}% championship probability from 10,000 Monte Carlo simulations.")

render_footer()
