import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import sys, os
sys.path.append(os.getcwd())

st.title("🪪 Team Profile")
st.markdown("Football Manager-style deep dive into any qualified team.")

FLAG_MAP = {
    "Argentina":"🇦🇷","France":"🇫🇷","Brazil":"🇧🇷","England":"🏴󠁧󠁢󠁥󠁮󠁧󠁿","Belgium":"🇧🇪","Croatia":"🇭🇷",
    "Netherlands":"🇳🇱","Italy":"🇮🇹","Portugal":"🇵🇹","Spain":"🇪🇸","United States":"🇺🇸","Switzerland":"🇨🇭",
    "Morocco":"🇲🇦","Colombia":"🇨🇴","Uruguay":"🇺🇾","Germany":"🇩🇪","Senegal":"🇸🇳","Japan":"🇯🇵",
    "Mexico":"🇲🇽","Denmark":"🇩🇰","South Korea":"🇰🇷","Australia":"🇦🇺","Iran":"🇮🇷","Serbia":"🇷🇸",
    "Ukraine":"🇺🇦","Poland":"🇵🇱","Wales":"🏴󠁧󠁢󠁷󠁬󠁳󠁿","Sweden":"🇸🇪","Ecuador":"🇪🇨","Peru":"🇵🇪",
    "Chile":"🇨🇱","Austria":"🇦🇹","Hungary":"🇭🇺","Tunisia":"🇹🇳","Algeria":"🇩🇿","Egypt":"🇪🇬",
    "Saudi Arabia":"🇸🇦","Nigeria":"🇳🇬","Cameroon":"🇨🇲","Canada":"🇨🇦","Costa Rica":"🇨🇷","Panama":"🇵🇦",
    "Ivory Coast":"🇨🇮","Mali":"🇲🇱","Turkey":"🇹🇷","Norway":"🇳🇴","Scotland":"🏴󠁧󠁢󠁳󠁣󠁴󠁿","Greece":"🇬🇷",
}
WC_TITLES = {"Brazil":5,"Germany":4,"Italy":4,"Argentina":3,"France":2,"Uruguay":2,"England":1,"Spain":1}

@st.cache_data
def load_data():
    from simulator import load_latest_stats, QUALIFIED_TEAMS_48
    stats = load_latest_stats()
    try:
        prob_df = pd.read_csv('champion_probabilities.csv')
    except Exception:
        prob_df = pd.DataFrame(columns=['Team','Probability (%)'])
    try:
        feat_df = pd.read_csv('processed_features.csv')
        feat_df['date'] = pd.to_datetime(feat_df['date'])
    except Exception:
        feat_df = pd.DataFrame()
    return stats, prob_df, feat_df, QUALIFIED_TEAMS_48

stats, prob_df, feat_df, QUALIFIED_TEAMS_48 = load_data()

team = st.selectbox("Select a Team", QUALIFIED_TEAMS_48,
                    index=QUALIFIED_TEAMS_48.index("Argentina") if "Argentina" in QUALIFIED_TEAMS_48 else 0)

flag       = FLAG_MAP.get(team,"🏳️")
team_stats = stats.get(team,{})
win_prob_r = prob_df[prob_df['Team']==team]
win_prob   = win_prob_r['Probability (%)'].values[0] if not win_prob_r.empty else 0.0
titles     = WC_TITLES.get(team,0)

prob_df_sorted = prob_df.sort_values('Probability (%)',ascending=False).reset_index(drop=True)
rank_row = prob_df_sorted[prob_df_sorted['Team']==team]
sim_rank = rank_row.index[0]+1 if not rank_row.empty else "N/A"

# Recent form
form_letters = []
if not feat_df.empty:
    team_matches = feat_df[(feat_df['team_A']==team)|(feat_df['team_B']==team)].tail(5)
    for _,row in team_matches.iterrows():
        t = row['target'] if row['team_A']==team else (2-int(row['target']))
        form_letters.append('W' if t==2 else ('D' if t==1 else 'L'))

# ── Profile Header ───────────────────────────────────────────────────────────
st.markdown(f"""
<div style="background:linear-gradient(135deg,#1e2130,#252b3b);border:2px solid #FFD700;
            border-radius:15px;padding:30px;box-shadow:0 0 20px rgba(255,215,0,0.1);">
    <h2 style="font-size:48px;margin:0;color:white;">{flag} {team}</h2>
    <p style="color:#888;margin-top:5px;font-size:16px;">FIFA World Cup 2026 Participant — Simulation Rank: #{sim_rank}</p>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── KPI Badges ───────────────────────────────────────────────────────────────
cols = st.columns(6)
badges = [
    ("🏆","WC Titles",         str(titles) if titles else "0"),
    ("📊","Elo Rating",         f"{team_stats.get('elo',1500):.0f}"),
    ("🎯","Championship %",     f"{win_prob:.1f}%"),
    ("⚔️","Attack (Avg Goals)", f"{team_stats.get('avg_scored',1.0):.2f}"),
    ("🛡️","Goals Conceded",    f"{team_stats.get('avg_conceded',1.0):.2f}"),
    ("🔥","Unbeaten Streak",    str(int(team_stats.get('unbeaten',0)))),
]
for col,(icon,lbl,val) in zip(cols,badges):
    with col:
        st.markdown(f"""
        <div style="background:#1e2130;border:1px solid #444;border-radius:8px;
                    padding:12px;text-align:center;margin-bottom:10px;">
            <div style="font-size:24px;">{icon}</div>
            <div style="font-size:26px;font-weight:900;color:#FFD700;">{val}</div>
            <div style="font-size:11px;color:#aaa;text-transform:uppercase;">{lbl}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("---")
left_col, right_col = st.columns(2)

with left_col:
    st.subheader("Recent Form (Last 5 Matches)")
    if form_letters:
        html = "".join([
            f'<span style="background:{"#00ff88" if l=="W" else ("#888" if l=="D" else "#ff4444")};'
            f'color:{"#000" if l=="W" else "#fff"};padding:4px 10px;border-radius:4px;'
            f'font-weight:bold;margin:3px;display:inline-block;">{l}</span>'
            for l in form_letters
        ])
        st.markdown(html, unsafe_allow_html=True)
    else:
        st.write("No recent match data.")

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("Key Stats")
    stats_df = pd.DataFrame({
        "Stat":  ["Elo Rating","Last 5 Win Rate","Last 10 GD","Last 10 Match Pts","Opp Quality (Elo)","Days Since Last Match"],
        "Value": [
            f"{team_stats.get('elo',1500):.0f}",
            f"{team_stats.get('win_rate',0.5)*100:.1f}%",
            f"{team_stats.get('gd',0):+.0f}",
            f"{team_stats.get('last_10_pts',15):.0f} / 30",
            f"{team_stats.get('avg_opp_elo',1500):.0f}",
            f"{team_stats.get('days_since',30):.0f} days",
        ]
    })
    st.dataframe(stats_df, use_container_width=True, hide_index=True)

with right_col:
    st.subheader("Predicted Tournament Path")
    rounds = ["🏟️ Group Stage","🔵 Round of 32","⚽ Round of 16","🏅 Quarter-Final","🥈 Semi-Final","🏆 Final","🎊 Champion"]
    if win_prob>=15: depth=7
    elif win_prob>=8: depth=6
    elif win_prob>=4: depth=5
    elif win_prob>=2: depth=4
    elif win_prob>=1: depth=3
    else: depth=2

    for i,stage in enumerate(rounds):
        if i < depth:
            color = "#FFD700" if i==depth-1 else "#00ff88"
            st.markdown(f"""
            <div style="border-left:3px solid {color};color:{color};background:#1e2130;
                        border-radius:8px;padding:8px 15px;margin-bottom:6px;">
                {stage}
            </div>""", unsafe_allow_html=True)

    st.markdown(f"<br><p style='color:#888;font-size:12px;'>Based on {win_prob:.1f}% championship probability from 10,000 Monte Carlo simulations.</p>", unsafe_allow_html=True)

st.markdown("---")
st.subheader("Championship Win Probability vs Top 10")
top10 = prob_df.head(10)
colors = ["#FFD700" if t==team else "#4a5568" for t in top10['Team']]
fig = go.Figure(go.Bar(
    x=top10['Team'], y=top10['Probability (%)'],
    marker_color=colors,
    text=[f"{v:.1f}%" for v in top10['Probability (%)']],
    textposition="outside",
))
fig.update_layout(template="plotly_dark",paper_bgcolor="#0e1117",plot_bgcolor="#1e2130",
                  yaxis=dict(title="Championship Probability (%)"),height=350,showlegend=False)
st.plotly_chart(fig, use_container_width=True)
