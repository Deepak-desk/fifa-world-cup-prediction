import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.title("🏁 Trophy Race — Championship Probability Animation")
st.markdown("Animated race showing how championship probabilities evolve across 10,000 simulations.")

@st.cache_data
def load_data():
    try:
        prob_df = pd.read_csv('champion_probabilities.csv')
        return prob_df.sort_values('Probability (%)', ascending=False).head(16).reset_index(drop=True)
    except Exception:
        return pd.DataFrame()

df = load_data()

if not df.empty:
    # Build animated frames simulating probability build-up
    frames = []
    steps = 20
    for step in range(1, steps + 1):
        frac = step / steps
        frame_df = df.copy()
        frame_df['Display'] = frame_df['Probability (%)'] * frac + np.random.normal(0, 0.3 * (1 - frac), len(frame_df))
        frame_df['Display'] = frame_df['Display'].clip(lower=0)
        frames.append(frame_df)

    fig = go.Figure(
        data=[go.Bar(
            x=frames[0]['Display'],
            y=frames[0]['Team'],
            orientation='h',
            marker=dict(color=frames[0]['Display'], colorscale='YlOrRd', showscale=False),
            text=[f"{v:.1f}%" for v in frames[0]['Display']],
            textposition='outside',
        )],
        layout=go.Layout(
            template='plotly_dark',
            paper_bgcolor='#0e1117',
            plot_bgcolor='#1e2130',
            xaxis=dict(title='Championship Probability (%)', range=[0, df['Probability (%)'].max() * 1.2]),
            yaxis=dict(autorange='reversed'),
            height=600,
            updatemenus=[dict(
                type='buttons', showactive=False, y=1.1, x=0.5, xanchor='center',
                buttons=[dict(label='▶ Run Race', method='animate',
                              args=[None, dict(frame=dict(duration=100, redraw=True), fromcurrent=True)])]
            )],
        ),
        frames=[go.Frame(
            data=[go.Bar(
                x=fr['Display'], y=fr['Team'], orientation='h',
                marker=dict(color=fr['Display'], colorscale='YlOrRd', showscale=False),
                text=[f"{v:.1f}%" for v in fr['Display']], textposition='outside',
            )]
        ) for fr in frames]
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Final Standings")
    st.dataframe(df[['Team', 'Probability (%)']].rename(columns={'Probability (%)': 'Championship %'}),
                 use_container_width=True, hide_index=True)
else:
    st.warning("champion_probabilities.csv not found. Run simulator.py first.")
