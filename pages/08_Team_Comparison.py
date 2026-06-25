import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

st.title("⚖️ Team Comparison")
st.markdown("Compare any two teams head-to-head across attack, defense, form, Elo, and championship probability.")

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
        feat_df = pd.read_csv('processed_features.csv')
        feat_df['date'] = pd.to_datetime(feat_df['date'])
        prob_df = pd.read_csv('champion_probabilities.csv')
        return feat_df, prob_df
    except Exception as e:
        return pd.DataFrame(), pd.DataFrame()

feat_df, prob_df = load_data()

if not feat_df.empty and not prob_df.empty:
    teams = prob_df['Team'].tolist()

    col1, col2 = st.columns(2)
    with col1:
        team_a = st.selectbox("🔵 Team A", teams, index=teams.index("Argentina") if "Argentina" in teams else 0)
    with col2:
        team_b = st.selectbox("🔴 Team B", teams, index=teams.index("France") if "France" in teams else 1)

    def get_stats(team):
        td = feat_df[(feat_df['team_A']==team)|(feat_df['team_B']==team)].sort_values('date',ascending=False)
        if td.empty:
            return {'elo':1500,'attack':1.0,'defense':1.0,'win_rate':0.5,'gd':0,'last_10_pts':15}
        last = td.iloc[0]
        isA = last['team_A'] == team
        return {
            'elo':      last['elo_team_A']               if isA else last['elo_team_B'],
            'attack':   last['team_A_avg_goals_scored']  if isA else last['team_B_avg_goals_scored'],
            'defense':  last['team_A_avg_goals_conceded'] if isA else last['team_B_avg_goals_conceded'],
            'win_rate': last['team_A_last_5_win_rate']   if isA else last['team_B_last_5_win_rate'],
            'gd':       last['team_A_last_10_goal_difference'] if isA else last['team_B_last_10_goal_difference'],
            'last_10_pts': last.get('last_10_pts_A' if isA else 'last_10_pts_B', 15),
        }

    sa = get_stats(team_a)
    sb = get_stats(team_b)
    prob_a = prob_df.loc[prob_df['Team']==team_a,'Probability (%)'].values
    prob_b = prob_df.loc[prob_df['Team']==team_b,'Probability (%)'].values
    prob_a = prob_a[0] if len(prob_a) else 0.0
    prob_b = prob_b[0] if len(prob_b) else 0.0

    fa = FLAG_MAP.get(team_a,"🏳️")
    fb = FLAG_MAP.get(team_b,"🏳️")

    # Header comparison
    h1, h2, h3 = st.columns([2,1,2])
    with h1:
        st.markdown(f"<h2 style='color:#00BFFF;text-align:center;'>{fa} {team_a}</h2>", unsafe_allow_html=True)
        st.markdown(f"<p style='color:#FFD700;text-align:center;font-size:24px;font-weight:900;'>{prob_a:.1f}%</p>", unsafe_allow_html=True)
        st.markdown("<p style='color:#aaa;text-align:center;font-size:12px;'>CHAMPIONSHIP %</p>", unsafe_allow_html=True)
    with h2:
        st.markdown("<h3 style='text-align:center;color:#888;margin-top:20px;'>VS</h3>", unsafe_allow_html=True)
    with h3:
        st.markdown(f"<h2 style='color:#FF4500;text-align:center;'>{fb} {team_b}</h2>", unsafe_allow_html=True)
        st.markdown(f"<p style='color:#FFD700;text-align:center;font-size:24px;font-weight:900;'>{prob_b:.1f}%</p>", unsafe_allow_html=True)
        st.markdown("<p style='color:#aaa;text-align:center;font-size:12px;'>CHAMPIONSHIP %</p>", unsafe_allow_html=True)

    st.markdown("---")

    # Radar Chart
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

    fig_radar = go.Figure()
    for team_name, vals, color in [(team_a, vals_a, '#00BFFF'), (team_b, vals_b, '#FF4500')]:
        fig_radar.add_trace(go.Scatterpolar(
            r=vals + [vals[0]], theta=categories + [categories[0]],
            fill='toself', name=team_name,
            line=dict(color=color, width=2),
            fillcolor=color.replace('#','rgba(') + ',0.15)' if '#' in color else color,
        ))

    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True,range=[0,100],gridcolor='#2a2e3e'),
                   angularaxis=dict(gridcolor='#2a2e3e')),
        template='plotly_dark', paper_bgcolor='#0e1117', plot_bgcolor='#0e1117',
        height=450, legend=dict(bgcolor='#1e2130'),
        title=f"{team_a} vs {team_b} — Attribute Radar",
    )
    st.plotly_chart(fig_radar, use_container_width=True)

    st.markdown("---")
    st.subheader("Head-to-Head Stats")
    stats_df = pd.DataFrame({
        'Attribute': ['Elo Rating','Avg Goals Scored','Avg Goals Conceded','Last 5 Win Rate','Last 10 GD','Championship %'],
        team_a: [f"{sa['elo']:.0f}", f"{sa['attack']:.2f}", f"{sa['defense']:.2f}",
                 f"{sa['win_rate']*100:.1f}%", f"{sa['gd']:+.0f}", f"{prob_a:.1f}%"],
        team_b: [f"{sb['elo']:.0f}", f"{sb['attack']:.2f}", f"{sb['defense']:.2f}",
                 f"{sb['win_rate']*100:.1f}%", f"{sb['gd']:+.0f}", f"{prob_b:.1f}%"],
    })
    st.dataframe(stats_df, use_container_width=True, hide_index=True)
else:
    st.warning("Data not available. Run data_processing.py and simulator.py first.")
