import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import pickle

st.title("🏆 Tournament Bracket")
st.markdown("Official-style FIFA World Cup 2026 knockout bracket with championship probabilities.")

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

@st.cache_data
def load_data():
    try:
        prob_df = pd.read_csv('champion_probabilities.csv')
        prob_dict = dict(zip(prob_df['Team'], prob_df['Probability (%)']))
        feat_df = pd.read_csv('processed_features.csv')
        from simulator import load_latest_stats, QUALIFIED_TEAMS_48
        stats = load_latest_stats()
        return prob_dict, stats, QUALIFIED_TEAMS_48
    except Exception as e:
        return {}, {}, []

prob_dict, stats, teams = load_data()

if teams:
    sorted_teams = sorted(teams, key=lambda t: stats.get(t, {}).get('elo', 1500), reverse=True)
    
    # Build 8 R32 matchups from top seeds
    r32 = [(sorted_teams[i], sorted_teams[47-i]) for i in range(8)]
    
    def team_card(team, prob_dict):
        flag = FLAG_MAP.get(team, "🏳️")
        prob = prob_dict.get(team, 0)
        return f"""
        <div style="background:#1e2130;border:1px solid #333;border-radius:6px;padding:8px 12px;margin:3px 0;display:flex;justify-content:space-between;align-items:center;">
            <span style="font-size:14px;color:white;">{flag} {team}</span>
            <span style="font-size:11px;color:#FFD700;font-weight:bold;">{prob:.1f}%</span>
        </div>"""
    
    def matchup_html(t1, t2):
        return f"""
        <div style="background:#252b3b;border:1px solid #444;border-radius:8px;padding:10px;margin:6px 0;">
            {team_card(t1, prob_dict)}
            <div style="text-align:center;color:#666;font-size:11px;padding:2px 0;">vs</div>
            {team_card(t2, prob_dict)}
        </div>"""

    st.subheader("🔵 Round of 16 — Predicted Matchups")
    st.caption("Teams ranked by Elo rating. Championship probability shown per team.")
    
    col1, col2, col3, col4 = st.columns(4)
    cols = [col1, col2, col3, col4]
    for i, (t1, t2) in enumerate(r32):
        with cols[i % 4]:
            components.html(matchup_html(t1, t2), height=140)

    st.markdown("---")
    st.subheader("🏆 Championship Probability — Top 10")
    top10 = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)[:10]
    for rank, (team, prob) in enumerate(top10, 1):
        flag = FLAG_MAP.get(team, "🏳️")
        bar_width = int(prob / top10[0][1] * 100)
        st.markdown(f"""
        <div style="display:flex;align-items:center;margin:4px 0;">
            <span style="width:30px;color:#888;font-size:12px;">#{rank}</span>
            <span style="width:160px;font-size:14px;">{flag} {team}</span>
            <div style="flex:1;background:#1e2130;border-radius:4px;height:20px;margin:0 10px;">
                <div style="width:{bar_width}%;background:linear-gradient(90deg,#FF6B35,#FFD700);height:100%;border-radius:4px;"></div>
            </div>
            <span style="width:50px;color:#FFD700;font-weight:bold;font-size:14px;">{prob:.1f}%</span>
        </div>""", unsafe_allow_html=True)
else:
    st.warning("Data not available. Run simulator.py first.")
