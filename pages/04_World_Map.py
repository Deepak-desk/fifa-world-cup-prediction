import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.title("🌍 Global Football Intelligence Map")
st.markdown("Interactive world map showing championship probabilities, Elo ratings, and World Cup history per country.")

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
CONTINENT_MAP = {
    "France":"Europe","Germany":"Europe","Spain":"Europe","England":"Europe","Italy":"Europe","Portugal":"Europe",
    "Netherlands":"Europe","Belgium":"Europe","Croatia":"Europe","Switzerland":"Europe","Serbia":"Europe",
    "Denmark":"Europe","Sweden":"Europe","Poland":"Europe","Ukraine":"Europe","Hungary":"Europe","Austria":"Europe",
    "Norway":"Europe","Scotland":"Europe","Wales":"Europe","Greece":"Europe","Turkey":"Europe",
    "Brazil":"South America","Argentina":"South America","Colombia":"South America","Uruguay":"South America",
    "Chile":"South America","Ecuador":"South America","Peru":"South America",
    "United States":"North America","Mexico":"North America","Canada":"North America",
    "Costa Rica":"North America","Panama":"North America",
    "Morocco":"Africa","Senegal":"Africa","Nigeria":"Africa","Cameroon":"Africa","Egypt":"Africa",
    "Algeria":"Africa","Tunisia":"Africa","Ivory Coast":"Africa","Mali":"Africa",
    "Japan":"Asia/Oceania","South Korea":"Asia/Oceania","Iran":"Asia/Oceania",
    "Saudi Arabia":"Asia/Oceania","Australia":"Asia/Oceania",
}

@st.cache_data
def load_map_data():
    try:
        prob_df = pd.read_csv('champion_probabilities.csv')
        elo_df  = pd.read_csv('elo_history.csv')
        latest_elo = elo_df.sort_values('date', ascending=False).drop_duplicates(subset=['team'])[['team','elo_after']]
        merged = pd.merge(prob_df, latest_elo, left_on='Team', right_on='team', how='left')
        merged['Elo Rating']  = merged['elo_after'].round(0)
        merged['Flag']        = merged['Team'].map(FLAG_MAP).fillna("🏳️")
        merged['WC Titles']   = merged['Team'].map(WC_TITLES).fillna(0).astype(int)
        merged['Continent']   = merged['Team'].map(CONTINENT_MAP).fillna("Other")
        merged['Rank']        = range(1, len(merged)+1)
        return merged
    except Exception as e:
        st.error(f"Error: {e}")
        return pd.DataFrame()

map_df = load_map_data()

if not map_df.empty:
    continents = ["All"] + sorted(map_df['Continent'].dropna().unique().tolist())
    selected = st.selectbox("🌍 Filter by Continent", continents)
    filter_df = map_df if selected == "All" else map_df[map_df['Continent'] == selected]

    fig = px.choropleth(
        filter_df, locations="Team", locationmode="country names",
        color="Probability (%)", hover_name="Team",
        hover_data={'Team':False,'Probability (%)':':.2f','Elo Rating':True,'WC Titles':True,'Continent':True},
        color_continuous_scale=["#1a1a2e","#16213e","#0f3460","#533483","#e94560","#FFD700"],
        template='plotly_dark',
    )
    fig.update_layout(
        geo=dict(showframe=False,showcoastlines=True,showland=True,landcolor='#1a1f2e',
                 showocean=True,oceancolor='#0e1117',showcountries=True,countrycolor='#333',
                 projection_type='natural earth',bgcolor='#0e1117'),
        plot_bgcolor='#0e1117', paper_bgcolor='#0e1117',
        coloraxis_colorbar=dict(title=dict(text="Win %",font=dict(color="white")),tickfont=dict(color="white")),
        margin=dict(l=0,r=0,t=40,b=0), height=580,
    )
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("---")
    st.subheader("Country Details")
    display_df = filter_df[['Flag','Team','Continent','Elo Rating','Probability (%)','WC Titles','Rank']].copy()
    display_df = display_df.rename(columns={'Probability (%)':'Championship %'})
    st.dataframe(display_df.sort_values('Championship %', ascending=False), use_container_width=True, hide_index=True)
else:
    st.warning("Data not found. Run data_processing.py and simulator.py first.")
