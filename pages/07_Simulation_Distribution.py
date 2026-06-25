import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.title("📊 Simulation Distribution")
st.markdown("Distribution of championship probabilities across 10,000 Monte Carlo simulations.")

@st.cache_data
def load_data():
    try:
        prob_df = pd.read_csv('champion_probabilities.csv')
        return prob_df.sort_values('Probability (%)', ascending=False).reset_index(drop=True)
    except Exception:
        return pd.DataFrame()

df = load_data()

if not df.empty:
    df['Rank'] = range(1, len(df)+1)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("🏆 Favourite", df.iloc[0]['Team'], f"{df.iloc[0]['Probability (%)']:.1f}%")
    with col2:
        st.metric("🥈 2nd Favourite", df.iloc[1]['Team'], f"{df.iloc[1]['Probability (%)']:.1f}%")
    with col3:
        st.metric("🥉 3rd Favourite", df.iloc[2]['Team'], f"{df.iloc[2]['Probability (%)']:.1f}%")

    st.markdown("---")

    # Full bar chart
    st.subheader("All Teams — Championship Probability")
    fig = go.Figure(go.Bar(
        x=df['Team'], y=df['Probability (%)'],
        marker=dict(color=df['Probability (%)'], colorscale='YlOrRd', showscale=True,
                    colorbar=dict(title=dict(text="Win %",font=dict(color="white")), tickfont=dict(color="white"))),
        text=[f"{v:.1f}%" for v in df['Probability (%)']],
        textposition='outside', textfont=dict(color='white', size=10),
    ))
    fig.update_layout(
        template='plotly_dark', paper_bgcolor='#0e1117', plot_bgcolor='#1e2130',
        yaxis=dict(title='Championship Probability (%)', gridcolor='#2a2e3e'),
        xaxis=dict(tickangle=-45, tickfont=dict(size=10)),
        height=500, margin=dict(t=20, b=120),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Histogram distribution of probabilities
    st.subheader("Probability Distribution Histogram")
    fig2 = px.histogram(
        df, x='Probability (%)', nbins=20,
        color_discrete_sequence=['#FFD700'],
        template='plotly_dark',
        labels={'Probability (%)':'Championship Probability (%)'},
    )
    fig2.update_layout(paper_bgcolor='#0e1117', plot_bgcolor='#1e2130', height=350)
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    st.subheader("Full Results Table")
    st.dataframe(
        df[['Rank','Team','Probability (%)']].rename(columns={'Probability (%)':'Championship %'}),
        use_container_width=True, hide_index=True
    )
else:
    st.warning("champion_probabilities.csv not found. Run simulator.py first.")
