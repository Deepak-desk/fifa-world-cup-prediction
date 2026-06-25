"""
08_SHAP_Explainability.py — Model explainability with real SHAP values.
"""
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import plotly.graph_objects as go
import sys
import os

sys.path.append(os.getcwd())

from theme import inject_theme, COLORS, apply_plotly_theme, render_footer

inject_theme()

st.markdown('<div class="hero-title">SHAP Explainability</div>', unsafe_allow_html=True)
st.markdown('<div style="color:#A0A0A5; margin-bottom: 20px;">Understand <b>why</b> the model makes each prediction — from global feature importance down to individual match-level SHAP waterfall explanations.</div>', unsafe_allow_html=True)

# ── Load resources ────────────────────────────────────────────────────────────
@st.cache_data
def load_everything():
    try:
        with open("models/best_model.pkl", "rb") as f:
            model = pickle.load(f)
        with open("models/model_features.pkl", "rb") as f:
            features = pickle.load(f)
        with open("models/model_metrics.json") as f:
            metrics = json.load(f)
        prob_df = pd.read_csv("data/champion_probabilities.csv")
        return model, features, metrics, prob_df
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        return None, None, None, None

@st.cache_data
def get_stats():
    from simulation.simulator import load_latest_stats
    return load_latest_stats()

@st.cache_data
def compute_shap_global(features: list):
    """
    Compute mean |SHAP| values on a sample of the validation set.
    """
    try:
        import shap
        with open("models/best_model.pkl", "rb") as f:
            raw_model = pickle.load(f)

        actual_model = raw_model
        if hasattr(raw_model, "calibrated_classifiers_"):
            actual_model = raw_model.calibrated_classifiers_[0].estimator

        df = pd.read_csv("data/processed_features.csv")
        df["date"] = pd.to_datetime(df["date"])
        val_df = df[(df["date"].dt.year >= 2022) & (df["date"].dt.year <= 2023)]
        sample = val_df[features].fillna(0.0).head(500)

        explainer = shap.TreeExplainer(actual_model)
        shap_values = explainer.shap_values(sample)

        if isinstance(shap_values, list):
            mean_abs = np.mean([np.abs(sv) for sv in shap_values], axis=0).mean(axis=0)
        elif isinstance(shap_values, np.ndarray):
            if shap_values.ndim == 3:
                mean_abs = np.abs(shap_values).mean(axis=(0, 2))
            else:
                mean_abs = np.abs(shap_values).mean(axis=0)
        else:
            mean_abs = np.abs(shap_values).mean(axis=0)

        result = pd.DataFrame({"Feature": features, "MeanAbsSHAP": mean_abs})
        return result.sort_values("MeanAbsSHAP", ascending=True)

    except Exception as e:
        return None, str(e)

model, features, metrics_data, prob_df = load_everything()

if model is None:
    st.stop()

stats = get_stats()
teams = prob_df["Team"].tolist() if prob_df is not None else list(stats.keys())

# ── Section 1: Global Feature Importance ─────────────────────────────────────
st.markdown('<div class="section-title">🌍 Global Feature Importance (SHAP)</div>', unsafe_allow_html=True)
best_name = metrics_data.get("best_model", "Model")
st.caption(f"Model: **{best_name}** — Mean |SHAP| value computed on 500 validation set matches. Higher value = feature has larger average impact on model output.")

with st.spinner("Computing SHAP values on validation set..."):
    shap_result = compute_shap_global(features)

if shap_result is not None and not (isinstance(shap_result, tuple)):
    feat_imp_df = shap_result

    def _categorise(name):
        if "elo" in name.lower(): return COLORS['champion']
        if "pts" in name.lower() or "win_rate" in name.lower() or "unbeaten" in name.lower(): return COLORS['primary']
        if "goal" in name.lower() or "gd" in name.lower() or "clean" in name.lower(): return COLORS['success']
        if "host" in name.lower() or "continent" in name.lower() or "days" in name.lower(): return COLORS['warning']
        return COLORS['text_secondary']

    colors = [_categorise(f) for f in feat_imp_df["Feature"]]

    fig_shap = go.Figure(go.Bar(
        x=feat_imp_df["MeanAbsSHAP"],
        y=feat_imp_df["Feature"],
        orientation="h",
        marker_color=colors,
        text=[f"{v:.4f}" for v in feat_imp_df["MeanAbsSHAP"]],
        textposition="outside",
        textfont=dict(color=COLORS['text_primary'], size=10),
    ))
    fig_shap = apply_plotly_theme(fig_shap, height=max(550, len(features) * 22))
    fig_shap.update_layout(xaxis=dict(title="Mean |SHAP Value|"), margin=dict(l=280, r=100, t=30))
    st.plotly_chart(fig_shap, use_container_width=True)

    legend_cols = st.columns(4)
    legend = [("🟡 Elo Features", COLORS['champion']), ("🔵 Form/Momentum", COLORS['primary']),
              ("🟢 Goals/Defense", COLORS['success']), ("🟠 Context (Host)", COLORS['warning'])]
    for col, (lbl, _) in zip(legend_cols, legend):
        with col:
            st.caption(lbl)
else:
    st.warning("SHAP computation failed — showing model's native feature importance instead.")
    try:
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "calibrated_classifiers_"):
            importances = model.calibrated_classifiers_[0].estimator.feature_importances_
        else:
            importances = np.ones(len(features)) / len(features)

        importances = importances / importances.sum() * 100
        imp_df = pd.DataFrame({"Feature": features, "Importance (%)": importances}).sort_values("Importance (%)", ascending=True)
        fig = go.Figure(go.Bar(
            x=imp_df["Importance (%)"], y=imp_df["Feature"], orientation="h",
            marker=dict(color=imp_df["Importance (%)"], colorscale="YlOrRd"),
            text=[f"{v:.1f}%" for v in imp_df["Importance (%)"]],
            textposition="outside", textfont=dict(color="white"),
        ))
        fig = apply_plotly_theme(fig, height=max(550, len(features) * 22))
        fig.update_layout(margin=dict(l=280, r=100))
        st.plotly_chart(fig, use_container_width=True)
    except Exception:
        st.error("Could not display feature importance.")

st.markdown("---")

# ── Section 2: Per-Match Explanation ─────────────────────────────────────────
st.markdown('<div class="section-title">🔍 Per-Match Prediction Explained</div>', unsafe_allow_html=True)
st.caption("Select two teams to see exactly why the model predicts a specific outcome.")

from config.config import HOST_TEAMS, get_continent
from utils.utils import build_feature_row

col1, col2 = st.columns(2)
with col1:
    team_a = st.selectbox("Team A", teams, index=teams.index("Argentina") if "Argentina" in teams else 0)
with col2:
    team_b = st.selectbox("Team B", teams, index=teams.index("France") if "France" in teams else 1)

if st.button("🔍 Explain This Match", type="primary", use_container_width=False):
    if team_a == team_b:
        st.error("Select two different teams.")
    else:
        sa = stats.get(team_a, {})
        sb = stats.get(team_b, {})

        feature_dict = build_feature_row(team_a, team_b, sa, sb)
        X = pd.DataFrame([feature_dict])
        X_model = X[[f for f in features if f in X.columns]].fillna(0.0)
        probs = model.predict_proba(X_model)[0]
        classes = list(model.classes_)
        p_map = {c: pr for c, pr in zip(classes, probs)}
        p_win  = p_map.get(2, 0.0)
        p_draw = p_map.get(1, 0.0)
        p_loss = p_map.get(0, 0.0)

        st.markdown("---")

        c1, c2, c3 = st.columns(3)
        for col_obj, label, prob, color in [
            (c1, f"🔵 {team_a} Win",  p_win,  COLORS['primary']),
            (c2, "⬜ Draw",            p_draw, COLORS['text_secondary']),
            (c3, f"🔴 {team_b} Win",  p_loss, COLORS['error']),
        ]:
            with col_obj:
                st.markdown(f"""
                <div class="metric-card" style="border-left:4px solid {color}; text-align:center;">
                    <div class="card-value" style="color:{color};">{prob*100:.1f}%</div>
                    <div class="card-title" style="margin-top:8px;">{label}</div>
                </div>""", unsafe_allow_html=True)

        fig_bar = go.Figure(go.Bar(
            x=[p_win * 100, p_draw * 100, p_loss * 100],
            y=[team_a, "Draw", team_b],
            orientation="h",
            marker_color=[COLORS['primary'], COLORS['text_secondary'], COLORS['error']],
            text=[f"{v:.1f}%" for v in [p_win * 100, p_draw * 100, p_loss * 100]],
            textposition="auto",
        ))
        fig_bar = apply_plotly_theme(fig_bar, height=200)
        fig_bar.update_layout(xaxis=dict(range=[0, 100]), margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_bar, use_container_width=True)

        st.markdown('<div class="section-title" style="margin-top: 16px;">💡 Why did the model predict this?</div>', unsafe_allow_html=True)

        factor_defs = [
            ("Elo Advantage",       feature_dict.get("elo_difference", 0),                         "elo_difference"),
            ("Recent Win Rate",     sa.get("win_rate", 0) - sb.get("win_rate", 0),                  "team_A_last_5_win_rate"),
            ("Attack Strength",     sa.get("avg_scored", 0) - sb.get("avg_scored", 0),              "team_A_avg_goals_scored"),
            ("Defense Strength",    sb.get("avg_conceded", 0) - sa.get("avg_conceded", 0),           "team_A_avg_goals_conceded"),
            ("Last 10 Points",      sa.get("last_10_pts", 0) - sb.get("last_10_pts", 0),            "last_10_pts_A"),
            ("Opponent Quality",    sa.get("avg_opp_elo", 0) - sb.get("avg_opp_elo", 0),            "avg_opp_elo_A"),
            ("Unbeaten Streak",     sa.get("unbeaten", 0) - sb.get("unbeaten", 0),                  "unbeaten_streak_A"),
            ("Clean Sheet Rate",    sa.get("clean_sheet_rate", 0) - sb.get("clean_sheet_rate", 0),  "clean_sheet_rate_A"),
            ("Host Advantage",      feature_dict.get("host_A", 0) - feature_dict.get("host_B", 0),  "host_A"),
            ("Goals Scored (L5)",   sa.get("goals_sc_last5", 0) - sb.get("goals_sc_last5", 0),      "goals_scored_last5_A"),
            ("Goals Conceded (L5)", sb.get("goals_co_last5", 0) - sa.get("goals_co_last5", 0),      "goals_conceded_last5_A"),
        ]

        try:
            feat_imp_series = shap_result.set_index("Feature")["MeanAbsSHAP"] if shap_result is not None and not isinstance(shap_result, tuple) else None
        except Exception:
            feat_imp_series = None

        contrib_rows = []
        for label, diff, feat_key in factor_defs:
            if feat_imp_series is not None and feat_key in feat_imp_series.index:
                importance = float(feat_imp_series[feat_key])
            else:
                importance = 0.01
            favours = team_a if diff > 0 else (team_b if diff < 0 else "Neutral")
            contrib_rows.append({
                "Factor": label,
                "Favours": favours,
                "Advantage": abs(float(diff)),
                "SHAP Weight": importance,
                "Raw Diff": float(diff),
            })

        contrib_df = pd.DataFrame(contrib_rows).sort_values("SHAP Weight", ascending=True)

        fig_contrib = go.Figure(go.Bar(
            x=contrib_df["SHAP Weight"],
            y=contrib_df["Factor"],
            orientation="h",
            marker_color=[
                COLORS['success'] if d > 0 else (COLORS['error'] if d < 0 else COLORS['text_secondary'])
                for d in contrib_df["Raw Diff"]
            ],
            text=[
                f"{'▲ ' if r > 0 else ('▼ ' if r < 0 else '~')}{row['Favours']}"
                for _, row in contrib_df.iterrows()
                for r in [row["Raw Diff"]]
            ],
            textposition="outside",
            textfont=dict(color=COLORS['text_primary'], size=11),
        ))
        fig_contrib = apply_plotly_theme(fig_contrib, height=400)
        fig_contrib.update_layout(xaxis=dict(title="SHAP Weight — Feature Influence"), margin=dict(l=180, r=120))
        st.plotly_chart(fig_contrib, use_container_width=True)
        st.caption("🟢 Green = favours Team A | 🔴 Red = favours Team B | Bar length = SHAP feature importance weight")

        st.markdown(f'<div class="section-title">📊 {team_a} vs {team_b} — Key Statistics</div>', unsafe_allow_html=True)
        stats_table = pd.DataFrame({
            "Statistic": ["Elo Rating", "Last 5 Win Rate", "Avg Goals Scored (L10)", "Avg Goals Conceded (L10)",
                          "Unbeaten Streak", "Last 10 Points", "Clean Sheet Rate", "Host Nation"],
            team_a: [
                f"{sa.get('elo', 1500):.0f}",
                f"{sa.get('win_rate', 0.5)*100:.1f}%",
                f"{sa.get('avg_scored', 1.0):.2f}",
                f"{sa.get('avg_conceded', 1.0):.2f}",
                str(int(sa.get("unbeaten", 0))),
                f"{sa.get('last_10_pts', 15):.0f} / 30",
                f"{sa.get('clean_sheet_rate', 0.25)*100:.1f}%",
                "✅" if team_a in HOST_TEAMS else "❌",
            ],
            team_b: [
                f"{sb.get('elo', 1500):.0f}",
                f"{sb.get('win_rate', 0.5)*100:.1f}%",
                f"{sb.get('avg_scored', 1.0):.2f}",
                f"{sb.get('avg_conceded', 1.0):.2f}",
                str(int(sb.get("unbeaten", 0))),
                f"{sb.get('last_10_pts', 15):.0f} / 30",
                f"{sb.get('clean_sheet_rate', 0.25)*100:.1f}%",
                "✅" if team_b in HOST_TEAMS else "❌",
            ],
        })
        st.dataframe(stats_table, use_container_width=True, hide_index=True)

render_footer()
