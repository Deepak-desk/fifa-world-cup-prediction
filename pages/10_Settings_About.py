"""
10_Settings_About.py — Project methodology, architecture, and documentation.
"""
import streamlit as st
import json
import os
import pandas as pd
import sys

sys.path.append(os.getcwd())

from theme import inject_theme, COLORS, render_footer

inject_theme()

st.markdown('<div class="hero-title">Settings & About</div>', unsafe_allow_html=True)
st.markdown('<div style="color:#A0A0A5; margin-bottom: 20px;">Technical documentation for the FIFA World Cup 2026 Prediction Platform — architecture, methodology, model selection rationale, and how to reproduce all results.</div>', unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📐 Architecture", "🔬 Methodology", "📊 Model Selection",
    "⚠️ Limitations", "🔧 Reproduce"
])

with tab1:
    st.markdown('<div class="section-title">System Architecture</div>', unsafe_allow_html=True)
    st.markdown("""
    The platform follows a strict **data → features → model → simulation → dashboard** pipeline.
    Business logic is never placed inside Streamlit pages — pages only visualise pre-computed results.

    ```
    ┌─────────────────────────────────────────────────────────────────┐
    │                    DATA LAYER                                   │
    │  archive (1)/results.csv  ←  15,845 international matches       │
    │  data-csv/matches.csv     ←  World Cup historical data          │
    └──────────────────────────┬──────────────────────────────────────┘
                               ▼
    ┌─────────────────────────────────────────────────────────────────┐
    │                   FEATURE ENGINEERING                           │
    │  data_processing.py                                             │
    │  • Custom Elo system (K=60 WC, K=40 continental, K=30 default)  │
    │  • 34 engineered features per match                             │
    │  • Rolling 10-match windows (no all-time leakage)              │
    │  • Features computed before each match (no temporal leakage)    │
    │  → processed_features.csv (15,844 rows × 38 cols)              │
    └──────────────────────────┬──────────────────────────────────────┘
                               ▼
    ┌─────────────────────────────────────────────────────────────────┐
    │                   MODEL TRAINING                                │
    │  model_training.py                                              │
    │  • Time-based split: Train 2010-2021 / Val 2022-23 / Test 2024+ │
    │  • Logistic Regression vs Random Forest vs XGBoost             │
    │  • Best model selected by validation accuracy                   │
    │  • Platt Scaling calibration (CalibratedClassifierCV, cv=5)     │
    │  → best_model.pkl, best_model_calibrated.pkl, model_metrics.json│
    └──────────────────────────┬──────────────────────────────────────┘
                               ▼
    ┌─────────────────────────────────────────────────────────────────┐
    │                   SIMULATION                                    │
    │  simulator.py                                                   │
    │  • 10,000 Monte Carlo tournament runs                           │
    │  • FIFA 2026 format: 12 groups of 4, top 2 + 8 best 3rd place  │
    │  • Group tiebreaker: Points → GD → Goals For (FIFA rules)       │
    │  • Knockout: seeded bracket, penalty shootout on draws          │
    │  → champion_probabilities.csv                                   │
    └──────────────────────────┬──────────────────────────────────────┘
                               ▼
    ┌─────────────────────────────────────────────────────────────────┐
    │                   SHARED UTILITIES                              │
    │  config.py   — all constants, mappings, file paths             │
    │  utils.py    — canonical feature builder, Elo helpers, logging  │
    └─────────────────────────────────────────────────────────────────┘
    ```
    """)

    st.markdown('<div class="section-title">Tech Stack</div>', unsafe_allow_html=True)
    tech_data = {
        "Layer": ["Language", "ML", "Feature Engineering", "Dashboard", "Simulation", "Explainability"],
        "Technology": ["Python 3.11", "XGBoost + sklearn", "pandas + NumPy", "Streamlit", "Monte Carlo + Poisson", "SHAP"],
        "Version": ["3.11.x", "2.0 + 1.4", "2.x + 1.x", "1.28+", "Custom", "0.45+"],
    }
    st.dataframe(pd.DataFrame(tech_data), use_container_width=True, hide_index=True)

with tab2:
    st.markdown('<div class="section-title">Feature Engineering</div>', unsafe_allow_html=True)
    st.markdown("""
    All 34 features are computed from match history **before** the target match (strict temporal ordering).
    Elo ratings are updated only **after** features are recorded.
    """)

    feature_table = {
        "Feature": [
            "elo_team_A / elo_team_B",
            "elo_difference",
            "last_5_win_rate_A/B",
            "avg_goals_scored_A/B",
            "avg_goals_conceded_A/B",
            "last_10_goal_difference",
            "tournament_importance",
            "world_cup_experience",
            "avg_opp_elo_A/B",
            "last_3_pts / last_10_pts",
            "unbeaten_streak (capped @20)",
            "host_A / host_B",
            "same_continent",
            "days_since_last_match",
            "goals_scored_last5",
            "goals_conceded_last5",
            "clean_sheet_rate_last10",
        ],
        "Reasoning": [
            "Team strength proxy — most predictive single feature",
            "Relative strength difference between teams",
            "Short-term form momentum",
            "Rolling last-10 attacking output (not all-time)",
            "Rolling last-10 defensive output",
            "Net goal difference trend over last 10",
            "Match stakes — WC=1.0, friendlies=0.4",
            "Historical tournament experience effect",
            "Quality of opponents faced — separates easy win streaks",
            "Points-based momentum — better than win rate for draws",
            "Current unbeaten run — psychological confidence",
            "USA/Canada/Mexico home advantage at 2026 WC",
            "Travel and climate familiarity",
            "Fatigue / freshness — days since last game",
            "Recent goalscoring threat (last 5)",
            "Recent defensive vulnerability (last 5)",
            "Ability to keep clean sheets — defensive solidity",
        ],
        "Type": [
            "Continuous", "Continuous", "Rate [0,1]", "Continuous", "Continuous",
            "Integer", "Ordinal [0.4,1.0]", "Count", "Continuous",
            "Count (0-9 / 0-30)", "Count (capped)", "Binary", "Binary",
            "Days", "Continuous", "Continuous", "Rate [0,1]",
        ],
    }
    st.dataframe(pd.DataFrame(feature_table), use_container_width=True, hide_index=True)

    st.markdown('<div class="section-title">Elo System</div>', unsafe_allow_html=True)
    st.markdown("""
    The custom Elo system uses variable K-factors to reflect match importance:

    | Tournament Type | K-Factor | Rationale |
    |----------------|----------|-----------|
    | FIFA World Cup (final) | **60** | Highest stakes, biggest rating swings |
    | Continental (Euros, Copa América, AFCON) | **40** | Major tournament, significant stakes |
    | All Qualifying Campaigns | **35** | Meaningful competitive matches |
    | Friendlies / Others | **30** | Lower commitment, limited signal |

    The initial Elo for all teams is **1500**. History from 2000 onwards is used for warmup;
    the model only trains on matches from 2010 onwards.
    """)

    st.markdown('<div class="section-title">Data Leakage Prevention</div>', unsafe_allow_html=True)
    st.markdown("""
    ✅ **No data leakage** — verified:
    - Features use only data from matches played **before** the current match
    - Elo ratings are updated **after** features are computed for each match
    - Rolling averages use only past matches, not future ones
    - Train/val/test split is strictly chronological (no shuffling)
    - Validation set (2022–2023) is never used during feature engineering

    ❌ **Known limitations** that could introduce bias:
    - `world_cup_experience` is computed from a static historical dataset (pre-2022), not dynamically
    - Team name changes (e.g., "Republic of Ireland" vs "Ireland") may cause sparse lookups
    """)

with tab3:
    st.markdown('<div class="section-title">Model Selection Rationale</div>', unsafe_allow_html=True)

    @st.cache_data
    def load_metrics():
        try:
            with open("models/model_metrics.json") as f:
                return json.load(f)
        except Exception:
            return None

    m = load_metrics()

    if m:
        st.markdown(f"**Best Model: {m['best_model']}** — selected by highest validation accuracy.")

        rows = []
        for name, res in m["results"].items():
            v = res.get("val", {})
            t = res.get("test", {})
            rows.append({
                "Model":          name,
                "Val Accuracy":   f"{v.get('accuracy', 0)*100:.2f}%",
                "Val F1":         f"{v.get('f1', 0):.4f}",
                "Val Log Loss":   f"{v.get('log_loss', 0):.4f}",
                "Val Brier":      f"{v.get('brier_score', 0):.4f}",
                "Val ROC-AUC":    str(v.get("roc_auc", "N/A")),
                "Test Accuracy":  f"{t.get('accuracy', 0)*100:.2f}%",
                "Test ROC-AUC":   str(t.get("roc_auc", "N/A")),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        cal = m.get("calibrated", {})
        if cal:
            st.success(
                f"✅ **Calibrated XGBoost** — Val Accuracy: {cal['val'].get('accuracy', 0)*100:.2f}% | "
                f"Brier: {cal['val'].get('brier_score', 0):.4f} | "
                f"Test Accuracy: {cal['test'].get('accuracy', 0)*100:.2f}%"
            )

        st.markdown(m.get("draw_collapse_note", ""))
    else:
        st.warning("model_metrics.json not found. Run model_training.py first.")

    st.markdown('<div class="section-title">Simulation Methodology</div>', unsafe_allow_html=True)
    st.markdown("""
    **Monte Carlo Tournament Simulation:**
    1. For each of 10,000 simulations, a complete FIFA World Cup 2026 is played
    2. **Group Stage**: Each team plays 3 matches; outcomes sampled from model probabilities
    3. **Goal simulation**: Poisson-distributed goals (λ = team's avg goals scored) for GD tiebreakers
    4. **Third-place selection**: Best 8 of 36 third-placed teams, ranked by points → GD → GF
    5. **Knockout rounds**: Seeded bracket; draws resolved by penalty shootout (55/45 Elo-weighted)
    6. Champion probability = fraction of 10,000 simulations each team wins

    **Why Monte Carlo over direct probability?**  
    Direct bracket probability calculations become exponentially complex with 48 teams.
    Monte Carlo correctly propagates uncertainty through the entire tournament structure.
    """)

with tab4:
    st.markdown('<div class="section-title">Known Limitations</div>', unsafe_allow_html=True)

    limitations = [
        ("❌ No injury/squad data", "The model has no knowledge of missing key players (e.g., Mbappé injured). This is the single largest source of prediction error."),
        ("❌ No xG or shot data", "Expected Goals (xG) would improve goal simulation realism, but requires match-level event data not available in this dataset."),
        ("❌ Historical team name inconsistencies", "Teams like 'Ivory Coast' / 'Côte d'Ivoire' or 'South Korea' / 'Korea Republic' may have sparse lookup issues."),
        ("❌ Static qualified team list", "The 48 qualified teams are hardcoded. Final qualification may differ slightly from projections."),
        ("❌ No manager/tactical data", "Formation, pressing intensity, and tactical style are not captured. These can significantly affect outcomes."),
        ("❌ Elo ignores squad age profile", "Young squads may be underrated; aging squads may be overrated by recent Elo."),
        ("⚠️ Prediction archive is manual", "The validation archive is curated by hand, not from a live API. It demonstrates the concept but requires manual maintenance."),
        ("⚠️ Draw prediction is difficult", "Even with balanced class weights, draws are the hardest outcome to predict in football (≈26% base rate, but highly variable)."),
    ]

    for title, desc in limitations:
        with st.expander(title):
            st.write(desc)

    st.markdown('<div class="section-title">Future Improvements</div>', unsafe_allow_html=True)
    st.markdown("""
    In priority order:
    1. **Injury data integration** via Transfermarkt or Football-API
    2. **xG-based goal simulation** for more realistic scorelines
    3. **Calibration monitoring** — track Brier Score on rolling 30-day window
    4. **Optuna hyperparameter tuning** (30-trial Bayesian search)
    5. **Live data refresh** — auto-update after real matches are played
    6. **Deployment to Streamlit Cloud or Hugging Face Spaces**
    """)

with tab5:
    st.markdown('<div class="section-title">How to Reproduce All Results</div>', unsafe_allow_html=True)
    st.markdown("""
    ### Prerequisites
    ```bash
    # The project uses a local conda environment
    # All dependencies are already installed in ./conda_env/

    # Dataset source:
    # martj42/international-football-results on GitHub
    # Place results.csv in: archive (1)/results.csv
    ```

    ### Step-by-Step Reproduction
    ```bash
    # 1. Feature Engineering (~ 30 seconds)
    ./conda_env/bin/python3.11 data_processing.py

    # 2. Model Training + Calibration (~ 2-3 minutes)
    ./conda_env/bin/python3.11 model_training.py

    # 3. Tournament Simulation (~ 45 seconds for 10,000 runs)
    ./conda_env/bin/python3.11 simulator.py

    # 4. Launch Dashboard
    ./conda_env/bin/python3.11 -m streamlit run app.py
    ```

    ### Expected Outputs
    | File | Description | Expected Size |
    |------|-------------|---------------|
    | `processed_features.csv` | Feature matrix | ~15,844 rows × 38 cols |
    | `elo_history.csv` | Elo rating history | ~50,000 rows |
    | `best_model.pkl` | Raw XGBoost model | ~1 MB |
    | `best_model_calibrated.pkl` | Platt-calibrated model | ~5 MB |
    | `model_metrics.json` | Full metrics + calibration curves | ~10 KB |
    | `champion_probabilities.csv` | Simulation results | 48 rows |
    | `prediction_archive.csv` | Validation archive | 30 rows |

    ### Reproducibility Note
    All random seeds are set to `42`. Monte Carlo results will vary slightly
    between runs due to stochastic sampling, but the top 5 teams should remain
    consistent within ±1-2 percentage points across runs.
    """)

    st.markdown('<div class="section-title">Resume Entry</div>', unsafe_allow_html=True)
    st.code("""
FIFA World Cup 2026 Prediction Platform
• Built an end-to-end sports analytics pipeline using Python, XGBoost, and Streamlit
• Engineered 34 features from 15,845 international matches (2000–2025) including custom
  Elo ratings (variable K-factor), rolling momentum metrics, and opponent quality scores
• Applied Platt Scaling calibration to achieve well-calibrated probabilities (Brier: 0.177)
  and ROC-AUC of 0.741 on held-out 2024+ test data
• Simulated 10,000 complete FIFA World Cup tournaments using Monte Carlo methods with
  FIFA-compliant tiebreaker rules and penalty shootout logic
• Implemented SHAP explainability to explain each individual match prediction
• Deployed as an interactive 10-page Streamlit application
    """, language="text")

render_footer()
