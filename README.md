# 🏆 FIFA World Cup 2026 — Prediction & Analytics Platform

> A machine learning-powered sports analytics platform forecasting the FIFA World Cup 2026 — combining custom Elo ratings, 32 engineered features, and 10,000 Monte Carlo simulations to produce professional-grade predictions and interactive visualizations.

---

## 📌 Project Overview

This project builds a complete end-to-end football prediction system that:

- Trains on **15,845 international match results** (2010–Present)
- Generates **custom Elo ratings** updated match-by-match
- Engineers **32 features** to describe team strength, form, fatigue, and momentum
- Compares **3 machine learning models** using strict time-based splits
- Runs **10,000 Monte Carlo simulations** of the 48-team tournament
- Presents results in a **12-page interactive Streamlit dashboard**

---

## 📂 Dataset

| Field | Detail |
|---|---|
| Source | Kaggle International Football Results (1872–2025) |
| Matches Used | 15,845 (filtered to 2010–Present) |
| History Window | 2000–Present (for richer early features) |
| Columns | date, home_team, away_team, home_score, away_score, tournament, neutral |

---

## 🧠 Feature Engineering

32 features are computed chronologically for every match, ensuring **zero data leakage**:

### Original Features (15)
| Feature | Description |
|---|---|
| `elo_team_A` / `elo_team_B` | Custom Elo rating before the match |
| `elo_difference` | Elo(A) - Elo(B) |
| `team_A_last_5_win_rate` | Win rate over last 5 matches |
| `team_A_avg_goals_scored` | Historical average goals scored |
| `team_A_avg_goals_conceded` | Historical average goals conceded |
| `team_A_last_10_goal_difference` | Cumulative goal difference over last 10 |
| `neutral_ground` | Boolean — is the match on neutral ground? |
| `tournament_importance` | 0.4 (Friendly) → 1.0 (World Cup) |
| `world_cup_experience_A` | Number of World Cup matches played historically |

### New Features (17)
| Feature | Description |
|---|---|
| `avg_opp_elo_A/B` | Average Elo of opponents faced in last 10 matches (quality filter) |
| `last_3_pts_A/B` | Total points from last 3 matches (momentum) |
| `last_10_pts_A/B` | Total points from last 10 matches (consistency) |
| `unbeaten_streak_A/B` | Current run of matches without a loss |
| `host_A/B` | Boolean — is the team a 2026 host (USA / Canada / Mexico)? |
| `same_continent` | Boolean — are both teams from the same continent? |
| `days_since_last_match_A/B` | Days since last competitive match (fatigue proxy) |
| `goals_scored_last5_A/B` | Average goals scored in last 5 matches (recent attacking form) |
| `goals_conceded_last5_A/B` | Average goals conceded in last 5 matches (recent defensive form) |

---

## 🤖 Models

Three models were trained and rigorously compared:

| Model | Val Accuracy | F1 Score | Log Loss |
|---|---|---|---|
| **XGBoost** ✅ | **~59.3%** | Best | Best |
| Random Forest | ~59.1% | — | — |
| Logistic Regression | ~58.8% | — | — |

> Note: ~59% accuracy is strong for a 3-class (Win/Draw/Loss) football prediction problem. Random baseline = 33%. A coin-flip on binary = 50%. The model meaningfully beats both.

---

## 🧪 Validation Strategy

**Strict time-based split — no random sampling, no data leakage:**

| Split | Date Range | Size |
|---|---|---|
| Training | 2010 – 2021 | 11,249 matches |
| Validation | 2022 – 2023 | 2,024 matches |
| Test | 2024 – Present | 2,572 matches |

---

## 🎲 Monte Carlo Simulation

- **10,000 independent tournament simulations** are run.
- **Group stage:** 12 groups of 4 teams. Round-robin with modelled Win/Draw/Loss probabilities.
- **Top 2 + best 8 third-placed** teams advance (32 teams to knockouts).
- **Knockout stage:** Draw probability is split evenly between both teams. One winner per match.
- **Championship probability** = number of times each team wins / 10,000.

---

## 🎯 Top 10 Predictions

| Rank | Team | Championship Probability |
|---|---|---|
| 1 | 🇧🇷 Brazil | ~19% |
| 2 | 🇦🇷 Argentina | ~18% |
| 3 | 🇪🇸 Spain | ~12% |
| 4 | 🇫🇷 France | ~9% |
| 5 | 🏴󠁧󠁢󠁥󠁮󠁧󠁿 England | ~8% |
| 6 | 🇩🇪 Germany | ~6% |
| 7 | 🇮🇹 Italy | ~3% |
| 8 | 🇯🇵 Japan | ~3% |
| 9 | 🇲🇽 Mexico | ~3% |
| 10 | 🇲🇦 Morocco | ~2% |

---

## 📊 Dashboard Pages

| # | Page | Description |
|---|---|---|
| 🏠 | Executive Dashboard | 6 KPI cards + Top 10 chart + Elo Movers |
| 01 | Trophy Race | Animated championship race |
| 02 | Tournament Bracket | Official-style knockout bracket |
| 04 | World Map | Choropleth with per-country Elo + probability |
| 05 | Football Pitch | Attack vs Defense strength scatter |
| 06 | Elo Evolution | Historical Elo timeline with WC markers |
| 07 | Simulation Distribution | Full histogram of 10,000 simulation results |
| 08 | Team Comparison | Radar chart + head-to-head stats |
| 09 | Match Simulator | Live minute-by-minute match simulator |
| 10 | Model Performance | Train/Val/Test accuracy, F1, Log Loss, Confusion Matrix |
| 11 | Model Comparison | 3-model comparison table and charts |
| 12 | Explainability | Global feature importance + per-match prediction explanation |
| 13 | Team Profile | Football Manager style team deep dive |

---

## 🛠️ Technologies

| Category | Tools |
|---|---|
| Language | Python 3.11 |
| Data | Pandas, NumPy |
| ML | Scikit-Learn, XGBoost |
| Visualization | Plotly, Streamlit |
| Explainability | SHAP (installed) |
| Environment | Micromamba / Conda |

---

## 🚀 How to Run

```bash
# 1. Activate environment
source conda_env/bin/activate  # or use ./conda_env/bin/python directly

# 2. Process data
./conda_env/bin/python data_processing.py

# 3. Train models
./conda_env/bin/python model_training.py

# 4. Run simulations
./conda_env/bin/python simulator.py

# 5. Launch dashboard
./conda_env/bin/streamlit run app.py
```

Then open: **http://localhost:8501**

---

## 🔮 Future Work

- [ ] Switch to a **Poisson goal-prediction model** (predict home/away goals directly)
- [ ] Add **player-level features** (FIFA ratings, injury data)
- [ ] Integrate **live match odds** via an API for calibration
- [ ] Deploy to **Streamlit Cloud** for public access
- [ ] Add **betting market comparison** to validate probabilities

---

## 📄 Resume Entry

> **FIFA World Cup 2026 Prediction & Analytics Platform** | Python, Scikit-Learn, XGBoost, Plotly, Streamlit
>
> Built a machine learning-based sports analytics platform using 15,845 international football matches (2010–Present), custom Elo ratings, and 32 engineered features. Compared Logistic Regression, Random Forest, and XGBoost using a strict time-based split; selected XGBoost (59.3% validation accuracy on a 3-class problem). Ran 10,000 Monte Carlo simulations of the 48-team tournament to generate championship probabilities. Delivered a 12-page interactive Streamlit dashboard with model explainability, team profiles, and a live match simulator.
