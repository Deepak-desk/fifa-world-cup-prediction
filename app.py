"""
app.py — Main Entry Point for FIFA WC 2026 Prediction Platform.
Handles navigation routing and global theme injection.
"""
import streamlit as st
import pandas as pd
import json

from theme import inject_theme, COLORS

# ── Page configuration ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FIFA World Cup 2026 Analytics",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject Global CSS Theme
inject_theme()

# ── Navigation Grouping (Phase 7) ──────────────────────────────────────────────
pages = {
    "HOME": [
        st.Page("pages/01_Dashboard.py", title="Executive Dashboard", icon="📊", default=True)
    ],
    "PREDICTIONS": [
        st.Page("pages/02_Match_Predictor.py",      title="Match Predictor",      icon="⚽"),
        st.Page("pages/05_Tournament_Simulator.py", title="Tournament Simulator", icon="🎲"),
        st.Page("pages/06_Tournament_Bracket.py",   title="Tournament Bracket",   icon="🏆"),
    ],
    "ANALYTICS": [
        st.Page("pages/07_Model_Performance.py",    title="Model Performance",    icon="📈"),
        st.Page("pages/08_SHAP_Explainability.py",  title="SHAP Explainability",  icon="🧠"),
        st.Page("pages/09_Prediction_Archive.py",   title="Prediction Archive",   icon="📚"),
    ],
    "TEAMS": [
        st.Page("pages/03_Team_Comparison.py",      title="Team Comparison",      icon="⚖️"),
        st.Page("pages/04_Team_Profiles.py",        title="Team Profiles",        icon="🪪"),
    ],
    "SYSTEM": [
        st.Page("pages/10_Settings_About.py",       title="Settings & About",     icon="⚙️"),
    ]
}

pg = st.navigation(pages, position="sidebar")

# ── Sidebar branding ───────────────────────────────────────────────────────────
st.sidebar.markdown(f"""
<div style="text-align:center; padding: 10px 0 20px 0;">
    <span style="font-size:36px;">🏆</span><br>
    <span style="font-size:15px; font-weight:900; color:{COLORS['champion']}; letter-spacing:1px;">FIFA WC 2026</span><br>
    <span style="font-size:11px; color:{COLORS['text_secondary']};">Analytics Platform</span>
</div>
<hr style="border-color:{COLORS['border']}; margin-bottom:10px;">
""", unsafe_allow_html=True)

# ── Sidebar Mini-Metrics ───────────────────────────────────────────────────────
@st.cache_data
def load_sidebar_data():
    try:
        prob_df = pd.read_csv("data/champion_probabilities.csv")
        return prob_df.sort_values("Probability (%)", ascending=False).reset_index(drop=True)
    except Exception:
        return pd.DataFrame()

prob_df = load_sidebar_data()

if not prob_df.empty:
    top = prob_df.iloc[0]
    st.sidebar.markdown(f"""
    <div style="background:{COLORS['bg_surface']}; border-radius:8px; padding:12px; margin-bottom:16px; border-left:3px solid {COLORS['champion']};">
        <div style="font-size:10px; color:{COLORS['text_secondary']}; text-transform:uppercase;">Model Favourite</div>
        <div style="font-size:16px; font-weight:800; color:{COLORS['champion']};">{top['Team']}</div>
        <div style="font-size:11px; color:{COLORS['text_secondary']};">{top['Probability (%)']:.1f}% Win Probability</div>
    </div>
    """, unsafe_allow_html=True)

# Run the selected page
pg.run()
