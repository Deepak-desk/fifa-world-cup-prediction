import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.title("📈 Elo Rating Evolution")
st.markdown("Track how team Elo ratings have changed over time. Higher Elo = stronger team.")

@st.cache_data
def load_data():
    try:
        elo_df = pd.read_csv('elo_history.csv')
        elo_df['date'] = pd.to_datetime(elo_df['date'])
        prob_df = pd.read_csv('champion_probabilities.csv')
        return elo_df, prob_df['Team'].tolist()
    except Exception as e:
        return pd.DataFrame(), []

elo_df, top_teams = load_data()

if not elo_df.empty:
    all_teams = sorted(elo_df['team'].unique().tolist())

    # Default: top 10 from champion_probabilities
    default_teams = [t for t in top_teams[:8] if t in all_teams]

    selected_teams = st.multiselect(
        "Select Teams to Compare", all_teams,
        default=default_teams[:6],
        max_selections=10,
    )

    if selected_teams:
        filtered = elo_df[elo_df['team'].isin(selected_teams)].copy()
        filtered = filtered.sort_values('date')

        fig = px.line(
            filtered, x='date', y='elo_after', color='team',
            title="Elo Rating Evolution",
            labels={'elo_after':'Elo Rating','date':'Date','team':'Team'},
            template='plotly_dark',
        )
        fig.update_layout(
            paper_bgcolor='#0e1117', plot_bgcolor='#1e2130',
            height=500,
            xaxis=dict(gridcolor='#2a2e3e'),
            yaxis=dict(gridcolor='#2a2e3e', title='Elo Rating'),
            legend=dict(bgcolor='#1e2130', bordercolor='#FFD700', borderwidth=1),
            hovermode='x unified',
        )
        fig.update_traces(line=dict(width=2))
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        st.subheader("Current Elo Ratings")
        latest = elo_df.sort_values('date', ascending=False).drop_duplicates(subset=['team'])
        latest = latest[latest['team'].isin(selected_teams)][['team','elo_after']].rename(
            columns={'team':'Team','elo_after':'Current Elo'})
        latest['Current Elo'] = latest['Current Elo'].round(1)
        st.dataframe(latest.sort_values('Current Elo', ascending=False), use_container_width=True, hide_index=True)
    else:
        st.info("Select at least one team above.")
else:
    st.warning("Elo history not found. Run data_processing.py first.")
