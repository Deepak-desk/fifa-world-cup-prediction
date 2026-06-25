import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

st.title("⚽ Team Strength Intelligence Map")
st.markdown("**X** = Attack Strength (avg goals scored) | **Y** = Defense Strength (higher = better) | **Bubble Size** = Championship % | **Color** = Continent")

CONTINENT_COLORS = {
    "Europe":"#4ECDC4","South America":"#FFD700","North America":"#FF6B6B",
    "Africa":"#A8E063","Asia/Oceania":"#C387E0","Other":"#888888",
}

def get_continent(team):
    europe = {"France","Germany","Spain","England","Italy","Portugal","Netherlands","Belgium","Croatia",
              "Switzerland","Serbia","Denmark","Sweden","Poland","Ukraine","Hungary","Austria","Norway",
              "Scotland","Wales","Greece","Turkey"}
    sa = {"Brazil","Argentina","Colombia","Uruguay","Chile","Ecuador","Peru"}
    na = {"United States","Mexico","Canada","Costa Rica","Panama"}
    africa = {"Morocco","Senegal","Nigeria","Ghana","Cameroon","Egypt","Algeria","Tunisia","Ivory Coast","Mali"}
    if team in europe: return "Europe"
    if team in sa: return "South America"
    if team in na: return "North America"
    if team in africa: return "Africa"
    return "Asia/Oceania"

@st.cache_data
def load_data():
    try:
        feat_df = pd.read_csv('processed_features.csv')
        feat_df['date'] = pd.to_datetime(feat_df['date'])
        prob_df = pd.read_csv('champion_probabilities.csv')
        teams = prob_df['Team'].tolist()
        rows = []
        for team in teams:
            td = feat_df[(feat_df['team_A']==team)|(feat_df['team_B']==team)].sort_values('date',ascending=False)
            if not td.empty:
                last = td.iloc[0]
                isA = last['team_A'] == team
                attack   = last['team_A_avg_goals_scored']   if isA else last['team_B_avg_goals_scored']
                defense  = last['team_A_avg_goals_conceded'] if isA else last['team_B_avg_goals_conceded']
                elo      = last['elo_team_A']                if isA else last['elo_team_B']
            else:
                attack, defense, elo = 1.0, 1.0, 1500
            win_prob = prob_df.loc[prob_df['Team']==team,'Probability (%)'].values
            win_prob = win_prob[0] if len(win_prob) else 0.0
            rows.append({'Team':team,'Attack':round(attack,3),'Defense_Conceded':round(defense,3),
                         'Defense_Strength':round(1/(defense+0.1),3),'Elo':round(elo,0),
                         'Championship %':round(win_prob,2),'Continent':get_continent(team)})
        return pd.DataFrame(rows)
    except Exception as e:
        st.error(f"Error: {e}"); return pd.DataFrame()

df = load_data()

if not df.empty:
    continents = ["All"] + sorted(df['Continent'].unique().tolist())
    selected = st.selectbox("🌍 Filter by Continent", continents)
    plot_df = df if selected == "All" else df[df['Continent']==selected]
    plot_df = plot_df.copy()
    max_prob = df['Championship %'].max()
    plot_df['bubble_size'] = np.sqrt(plot_df['Championship %']/(max_prob+0.01))*60 + 8

    fig = go.Figure()
    for continent, group in plot_df.groupby('Continent'):
        color = CONTINENT_COLORS.get(continent,"#888")
        fig.add_trace(go.Scatter(
            x=group['Attack'], y=group['Defense_Strength'],
            mode='markers+text', name=continent,
            text=group['Team'], textposition='top center',
            textfont=dict(size=10,color='white'),
            marker=dict(size=group['bubble_size'],color=color,opacity=0.85,line=dict(width=1.5,color='white')),
            customdata=np.stack([group['Team'],group['Elo'],group['Championship %'],group['Attack'],group['Defense_Conceded']],axis=-1),
            hovertemplate="<b>%{customdata[0]}</b><br>Elo: %{customdata[1]:.0f}<br>Championship: %{customdata[2]:.1f}%<br>Attack: %{customdata[3]:.2f}<br>Goals Conceded: %{customdata[4]:.2f}<extra></extra>",
        ))

    mid_x, mid_y = df['Attack'].median(), df['Defense_Strength'].median()
    fig.add_vline(x=mid_x,line_dash="dash",line_color="#444")
    fig.add_hline(y=mid_y,line_dash="dash",line_color="#444")
    fig.update_layout(template="plotly_dark",paper_bgcolor="#0e1117",plot_bgcolor="#1e2130",height=650,
                      xaxis=dict(title="Attack Strength (Avg Goals Scored)",gridcolor="#2a2e3e"),
                      yaxis=dict(title="Defense Strength (Higher = Better)",gridcolor="#2a2e3e"),
                      legend=dict(title="Continent",bgcolor="#1e2130",bordercolor="#FFD700",borderwidth=1),
                      margin=dict(l=60,r=60,t=40,b=60))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("---")
    st.dataframe(df[['Team','Continent','Elo','Attack','Defense_Conceded','Championship %']]
                 .sort_values('Championship %',ascending=False).rename(columns={'Defense_Conceded':'Avg Goals Conceded'}),
                 use_container_width=True, hide_index=True)
else:
    st.warning("Data not available. Run data_processing.py and simulator.py first.")
