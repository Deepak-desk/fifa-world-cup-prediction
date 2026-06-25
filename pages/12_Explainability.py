import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import plotly.graph_objects as go
import sys, os
sys.path.append(os.getcwd())

st.title("🧠 Model Explainability")
st.markdown("Understand *why* the model makes its predictions — global feature importance and per-match breakdowns.")

@st.cache_data
def load_everything():
    try:
        with open('best_model.pkl','rb') as f:
            model = pickle.load(f)
        with open('model_features.pkl','rb') as f:
            features = pickle.load(f)
        with open('model_metrics.json') as f:
            metrics = json.load(f)
        prob_df = pd.read_csv('champion_probabilities.csv')
        return model, features, metrics, prob_df
    except Exception as e:
        return None, None, None, None

model, features, metrics_data, prob_df = load_everything()

if model is None:
    st.error("Model files not found. Run `model_training.py` first.")
    st.stop()

# ── Section 1: Global Feature Importance ────────────────────────────────────
st.subheader("🌍 Global Feature Importance")
best_name = metrics_data.get("best_model","Model")
st.caption(f"Model: **{best_name}** — {len(features)} engineered features")

try:
    if hasattr(model,'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model,'coef_'):
        importances = np.abs(model.coef_).mean(axis=0)
    else:
        importances = np.ones(len(features))/len(features)
except Exception:
    importances = np.ones(len(features))/len(features)

importances = importances / importances.sum() * 100
feat_imp_df = pd.DataFrame({'Feature':features,'Importance (%)':importances}).sort_values('Importance (%)',ascending=True)

fig_imp = go.Figure(go.Bar(
    x=feat_imp_df['Importance (%)'], y=feat_imp_df['Feature'],
    orientation='h',
    marker=dict(color=feat_imp_df['Importance (%)'],colorscale='YlOrRd',showscale=False),
    text=[f"{v:.1f}%" for v in feat_imp_df['Importance (%)']],
    textposition="outside", textfont=dict(color="white"),
))
fig_imp.update_layout(
    template="plotly_dark", paper_bgcolor="#0e1117", plot_bgcolor="#1e2130",
    height=max(500,len(features)*22),
    xaxis=dict(title="Relative Importance (%)"),
    margin=dict(l=260,r=80),
)
st.plotly_chart(fig_imp, use_container_width=True)

st.markdown("---")

# ── Section 2: Per-Match Explanation ────────────────────────────────────────
st.subheader("🔍 Per-Match Prediction Explained")
st.caption("Select two teams to see *why* the model predicts a specific outcome.")

from simulator import load_latest_stats
HOST_TEAMS = {"United States","Canada","Mexico"}

def get_continent(t):
    europe = {"France","Germany","Spain","England","Italy","Portugal","Netherlands","Belgium","Croatia",
              "Switzerland","Serbia","Denmark","Sweden","Poland","Ukraine","Hungary","Austria","Norway",
              "Scotland","Wales","Greece","Turkey"}
    sa = {"Brazil","Argentina","Colombia","Uruguay","Chile","Ecuador","Peru"}
    na = {"United States","Mexico","Canada","Costa Rica","Panama"}
    africa = {"Morocco","Senegal","Nigeria","Cameroon","Egypt","Algeria","Tunisia","Ivory Coast","Mali"}
    if t in europe: return "Europe"
    if t in sa: return "South America"
    if t in na: return "North America"
    if t in africa: return "Africa"
    return "Asia/Oceania"

@st.cache_data
def get_stats():
    return load_latest_stats()

stats = get_stats()
teams = prob_df['Team'].tolist() if prob_df is not None else list(stats.keys())

col1, col2 = st.columns(2)
with col1:
    team_a = st.selectbox("Team A", teams, index=teams.index("Argentina") if "Argentina" in teams else 0)
with col2:
    team_b = st.selectbox("Team B", teams, index=teams.index("France") if "France" in teams else 1)

if st.button("🔍 Explain This Match", type="primary"):
    if team_a == team_b:
        st.error("Select two different teams.")
    else:
        sa = stats.get(team_a,{})
        sb = stats.get(team_b,{})

        feature_dict = {
            'elo_team_A':sa.get('elo',1500),'elo_team_B':sb.get('elo',1500),
            'elo_difference':sa.get('elo',1500)-sb.get('elo',1500),
            'team_A_last_5_win_rate':sa.get('win_rate',0.5),'team_B_last_5_win_rate':sb.get('win_rate',0.5),
            'team_A_avg_goals_scored':sa.get('avg_scored',1.0),'team_B_avg_goals_scored':sb.get('avg_scored',1.0),
            'team_A_avg_goals_conceded':sa.get('avg_conceded',1.0),'team_B_avg_goals_conceded':sb.get('avg_conceded',1.0),
            'team_A_last_10_goal_difference':sa.get('gd',0),'team_B_last_10_goal_difference':sb.get('gd',0),
            'neutral_ground':1,'tournament_importance':1.0,
            'world_cup_experience_A':sa.get('wc_exp',0),'world_cup_experience_B':sb.get('wc_exp',0),
            'avg_opp_elo_A':sa.get('avg_opp_elo',1500),'avg_opp_elo_B':sb.get('avg_opp_elo',1500),
            'last_3_pts_A':sa.get('last_3_pts',4.5),'last_3_pts_B':sb.get('last_3_pts',4.5),
            'last_10_pts_A':sa.get('last_10_pts',15.0),'last_10_pts_B':sb.get('last_10_pts',15.0),
            'unbeaten_streak_A':sa.get('unbeaten',0),'unbeaten_streak_B':sb.get('unbeaten',0),
            'host_A':1 if team_a in HOST_TEAMS else 0,'host_B':1 if team_b in HOST_TEAMS else 0,
            'same_continent':1 if get_continent(team_a)==get_continent(team_b) else 0,
            'days_since_last_match_A':sa.get('days_since',30),'days_since_last_match_B':sb.get('days_since',30),
            'goals_scored_last5_A':sa.get('goals_sc_last5',1.0),'goals_scored_last5_B':sb.get('goals_sc_last5',1.0),
            'goals_conceded_last5_A':sa.get('goals_co_last5',1.0),'goals_conceded_last5_B':sb.get('goals_co_last5',1.0),
        }

        X = pd.DataFrame([feature_dict])
        X_model = X[[f for f in features if f in X.columns]].fillna(0)
        probs = model.predict_proba(X_model)[0]
        classes = list(model.classes_)
        p_map = {c:pr for c,pr in zip(classes,probs)}
        p_win  = p_map.get(2,0)
        p_draw = p_map.get(1,0)
        p_loss = p_map.get(0,0)

        st.markdown("---")
        c1,c2,c3 = st.columns(3)
        c1.metric(f"🔵 {team_a} Win", f"{p_win*100:.1f}%")
        c2.metric("⬜ Draw",           f"{p_draw*100:.1f}%")
        c3.metric(f"🔴 {team_b} Win",  f"{p_loss*100:.1f}%")

        fig_bar = go.Figure(go.Bar(
            x=[p_win*100,p_draw*100,p_loss*100], y=[team_a,"Draw",team_b],
            orientation='h', marker_color=['#00BFFF','#888','#FF4500'],
            text=[f"{v:.1f}%" for v in [p_win*100,p_draw*100,p_loss*100]],
            textposition='auto',
        ))
        fig_bar.update_layout(template="plotly_dark",paper_bgcolor="#0e1117",plot_bgcolor="#1e2130",
                              height=200,xaxis=dict(range=[0,100]),margin=dict(l=10,r=10,t=10,b=10))
        st.plotly_chart(fig_bar, use_container_width=True)

        # Key factor breakdown
        st.subheader(f"Why does the model predict this way?")
        key_features = {
            'elo_difference':          (feature_dict.get('elo_difference',0),              "Elo Advantage"),
            'team_A_last_5_win_rate':  (sa.get('win_rate',0)-sb.get('win_rate',0),         "Recent Win Rate"),
            'team_A_avg_goals_scored': (sa.get('avg_scored',0)-sb.get('avg_scored',0),     "Attack Strength"),
            'team_A_avg_goals_conceded':(sb.get('avg_conceded',0)-sa.get('avg_conceded',0),"Defense Strength"),
            'unbeaten_streak_A':       (sa.get('unbeaten',0)-sb.get('unbeaten',0),         "Unbeaten Streak"),
            'last_10_pts_A':           (sa.get('last_10_pts',0)-sb.get('last_10_pts',0),   "Last 10 Match Points"),
            'avg_opp_elo_A':           (sa.get('avg_opp_elo',0)-sb.get('avg_opp_elo',0),  "Opponent Quality"),
            'host_A':                  (feature_dict.get('host_A',0)-feature_dict.get('host_B',0),"Host Advantage"),
        }

        contrib_rows = []
        for feat_key,(raw_diff,label) in key_features.items():
            imp = importances[features.index(feat_key)] if feat_key in features else 0
            contrib_rows.append({'Factor':label,'Favours':team_a if raw_diff>0 else (team_b if raw_diff<0 else "Neutral"),
                                 'Raw Diff':raw_diff,'Importance (%)':imp})

        contrib_df = pd.DataFrame(contrib_rows).sort_values('Importance (%)',ascending=True)
        contrib_df["color"] = contrib_df["Raw Diff"].apply(lambda x:"#00ff88" if x>0 else ("#ff4444" if x<0 else "#888"))

        fig_c = go.Figure(go.Bar(
            x=contrib_df["Importance (%)"], y=contrib_df["Factor"], orientation='h',
            marker_color=contrib_df["color"].tolist(),
            text=contrib_df["Favours"], textposition="outside", textfont=dict(color="white",size=11),
        ))
        fig_c.update_layout(template="plotly_dark",paper_bgcolor="#0e1117",plot_bgcolor="#1e2130",
                            height=350,xaxis=dict(title="Feature Importance (%) — Green=Favours Team A"),
                            margin=dict(l=200,r=80))
        st.plotly_chart(fig_c, use_container_width=True)
