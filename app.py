import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import json

# ── Use the new st.navigation API (Streamlit 1.28+) ──────────────────────────
pages = [
    st.Page("pages/01_Trophy_Race.py",             title="Trophy Race",           icon="🏁"),
    st.Page("pages/02_Tournament_Bracket.py",      title="Tournament Bracket",    icon="🏆"),
    st.Page("pages/04_World_Map.py",               title="World Map",             icon="🌍"),
    st.Page("pages/05_Football_Pitch.py",          title="Football Pitch",        icon="⚽"),
    st.Page("pages/06_Elo_Evolution.py",           title="Elo Evolution",         icon="📈"),
    st.Page("pages/07_Simulation_Distribution.py", title="Simulation Dist.",      icon="📊"),
    st.Page("pages/08_Team_Comparison.py",         title="Team Comparison",       icon="⚖️"),
    st.Page("pages/09_Match_Prediction.py",        title="Match Simulator",       icon="🔴"),
    st.Page("pages/10_Model_Performance.py",       title="Model Performance",     icon="📋"),
    st.Page("pages/11_Model_Comparison.py",        title="Model Comparison",      icon="🤖"),
    st.Page("pages/12_Explainability.py",          title="Explainability",        icon="🧠"),
    st.Page("pages/13_Team_Profile.py",            title="Team Profile",          icon="🪪"),
]
pg = st.navigation(pages, position="sidebar")

# ── Page config (must be before any other st call) ───────────────────────────
st.set_page_config(
    page_title="FIFA World Cup 2026 Analytics",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar branding ─────────────────────────────────────────────────────────
st.sidebar.markdown("""
<div style="text-align:center; padding: 10px 0 20px 0;">
    <span style="font-size:36px;">🏆</span><br>
    <span style="font-size:15px; font-weight:900; color:#FFD700; letter-spacing:1px;">FIFA WC 2026</span><br>
    <span style="font-size:11px; color:#666;">Analytics Platform</span>
</div>
<hr style="border-color:#333; margin-bottom:10px;">
""", unsafe_allow_html=True)

# ── Load data for sidebar quick stats ────────────────────────────────────────
@st.cache_data
def load_sidebar_data():
    try:
        prob_df = pd.read_csv('champion_probabilities.csv')
        return prob_df
    except Exception:
        return pd.DataFrame()

prob_df = load_sidebar_data()
if not prob_df.empty:
    top = prob_df.iloc[0]
    st.sidebar.markdown(f"""
    <div style="background:#1e2130; border-radius:8px; padding:12px; margin-bottom:16px; border-left:3px solid #FFD700;">
        <div style="font-size:10px; color:#888; text-transform:uppercase;">Predicted Champion</div>
        <div style="font-size:18px; font-weight:900; color:#FFD700;">{top['Team']}</div>
        <div style="font-size:12px; color:#aaa;">{top['Probability (%)']:.1f}% probability</div>
    </div>
    """, unsafe_allow_html=True)

# ── Run the selected page ─────────────────────────────────────────────────────
pg.run()
