import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import pickle
import sys, os
sys.path.append(os.getcwd())

st.title("🔴 Match Simulator")
st.markdown("Run a minute-by-minute match simulation powered by the ML model.")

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
def load_resources():
    try:
        from simulator import load_latest_stats, QUALIFIED_TEAMS_48, predict_match
        stats = load_latest_stats()
        with open('best_model.pkl','rb') as f:
            model = pickle.load(f)
        with open('model_features.pkl','rb') as f:
            features = pickle.load(f)
        prob_df = pd.read_csv('champion_probabilities.csv')
        return stats, model, features, prob_df['Team'].tolist()
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        return {}, None, [], []

stats, model, features, teams = load_resources()

if teams and model is not None:
    col1, col2 = st.columns(2)
    with col1:
        team1 = st.selectbox("🔵 Team 1", teams, index=teams.index("Argentina") if "Argentina" in teams else 0)
    with col2:
        team2 = st.selectbox("🔴 Team 2", teams, index=teams.index("France") if "France" in teams else 1)

    n_sims = st.slider("Number of Simulations", 100, 5000, 1000, 100)

    if st.button("⚽ Run Match Simulation", type="primary"):
        if team1 == team2:
            st.error("Please select two different teams.")
        else:
            from simulator import predict_match as pm
            probs = pm(team1, team2, model, features, stats)
            p_loss, p_draw, p_win = probs[0], probs[1], probs[2]

            fa = FLAG_MAP.get(team1,"🏳️")
            fb = FLAG_MAP.get(team2,"🏳️")

            st.markdown("---")
            st.subheader(f"{fa} {team1} vs {fb} {team2} — Match Simulation: {team1} Win Prob: {p_win*100:.1f}%")

            r1, r2, r3 = st.columns(3)
            with r1: st.metric(f"{fa} {team1} Win", f"{p_win*100:.1f}%")
            with r2: st.metric("🤝 Draw",           f"{p_draw*100:.1f}%")
            with r3: st.metric(f"{fb} {team2} Win",  f"{p_loss*100:.1f}%")

            # Probability bar
            fig_bar = go.Figure(go.Bar(
                x=[p_win*100, p_draw*100, p_loss*100],
                y=[team1,"Draw",team2],
                orientation='h',
                marker_color=['#00BFFF','#888','#FF4500'],
                text=[f"{v:.1f}%" for v in [p_win*100,p_draw*100,p_loss*100]],
                textposition='auto',
            ))
            fig_bar.update_layout(template='plotly_dark',paper_bgcolor='#0e1117',plot_bgcolor='#1e2130',
                                  height=200,xaxis=dict(range=[0,100]),margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig_bar, use_container_width=True)

            # Monte Carlo goal simulation
            st.markdown("---")
            st.subheader("⚡ Monte Carlo Match Results")
            rng = np.random.default_rng(42)
            # Normalize to prevent floating-point drift causing sum != 1.0
            _p = np.array([p_win, p_draw, p_loss], dtype=np.float64)
            _p = np.clip(_p, 0, None)
            _p /= _p.sum()
            outcomes = rng.choice(['win','draw','loss'], size=n_sims, p=_p)

            # Simulate goals using Poisson
            lambda1 = stats.get(team1,{}).get('avg_scored',1.2)
            lambda2 = stats.get(team2,{}).get('avg_scored',1.0)
            goals1 = rng.poisson(lambda1, n_sims)
            goals2 = rng.poisson(lambda2, n_sims)

            win_count  = np.sum(outcomes=='win')
            draw_count = np.sum(outcomes=='draw')
            loss_count = np.sum(outcomes=='loss')

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric(f"{team1} Wins", f"{win_count/n_sims*100:.1f}%")
            c2.metric("Draws",         f"{draw_count/n_sims*100:.1f}%")
            c3.metric(f"{team2} Wins", f"{loss_count/n_sims*100:.1f}%")
            c4.metric(f"Avg Goals {team1}", f"{goals1.mean():.2f}")
            c5.metric(f"Avg Goals {team2}", f"{goals2.mean():.2f}")

            # Goal timeline simulation (single match)
            st.markdown("---")
            st.subheader("📋 Sample Match Timeline")
            g1 = int(rng.poisson(lambda1))
            g2 = int(rng.poisson(lambda2))
            minutes1 = sorted(rng.integers(1,91,size=g1).tolist()) if g1 > 0 else []
            minutes2 = sorted(rng.integers(1,91,size=g2).tolist()) if g2 > 0 else []

            events = [(m, f"⚽ GOAL — {team1} ({m}')", "#00BFFF") for m in minutes1] + \
                     [(m, f"⚽ GOAL — {team2} ({m}')", "#FF4500") for m in minutes2]
            events.sort()

            if events:
                for _, text, color in events:
                    st.markdown(f"<div style='background:#1e2130;border-left:4px solid {color};padding:8px 14px;margin:4px 0;border-radius:4px;color:white;'>{text}</div>", unsafe_allow_html=True)
            else:
                st.info("No goals in this sample match (0-0 draw).")

            st.markdown(f"**Final Score:** {fa} {team1} **{g1} — {g2}** {fb} {team2}")
else:
    st.warning("Model or data not found. Run model_training.py and simulator.py first.")
