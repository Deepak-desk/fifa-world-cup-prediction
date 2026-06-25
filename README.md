# 🏆 FIFA World Cup 2026 Prediction Platform

<div align="center">
  <img src="assets/screenshots/dashboard.png" alt="Executive Dashboard" width="100%">
</div>
<br>

An end-to-end machine learning pipeline and interactive sports analytics dashboard that predicts the outcome of the FIFA World Cup 2026. 

This project integrates a custom variable K-factor Elo rating system, feature engineering on 15,845 historical international matches (2010–Present), a calibrated XGBoost classification model, and 10,000 Monte Carlo tournament simulations mapped to the new 48-team World Cup format.

---

## ✨ Features

- **Custom Elo Engine:** Dynamic rating system warming up from 2000, adjusting K-factors dynamically based on match stakes (World Cup Final = 60, Friendlies = 30).
- **Time-Split Machine Learning Pipeline:** Strict chronological train/validation/test split preventing temporal data leakage.
- **Calibrated XGBoost Model:** Platt Scaling ensures predicted probabilities align closely with true real-world frequencies (Brier Score: 0.177).
- **Monte Carlo Tournament Simulator:** Plays out 10,000 full tournaments mapping the complex 48-team format, 12 groups, third-place qualification rules, and penalty shootouts.
- **SHAP Explainability:** Transparent predictions showing exactly which features (form, elo, momentum) drove specific match outcomes.
- **Production Dashboard:** 10-page interactive Streamlit UI styled with a cohesive professional design system.

---

## 🏗️ Architecture

```
project/
├── app.py                      # Main Streamlit router
├── config/                     # Global constants and file paths
├── data/                       # CSV datasets and precomputed metrics
├── features/                   # Data preprocessing and Elo generation
├── models/                     # XGBoost model training and evaluation
├── pages/                      # 10 interactive Streamlit dashboard views
├── simulation/                 # 10,000-run Monte Carlo simulation logic
├── tests/                      # Unit tests
└── utils/                      # Shared utility functions and logging
```

---

## 🔬 Machine Learning Pipeline

### Feature Engineering
34 discrete features are computed for every match, **prior** to kickoff, eliminating data leakage.
- **Relative Strength:** Custom Elo difference
- **Attacking/Defensive Form:** Rolling 10-match goals scored and conceded
- **Momentum:** Rolling win rate, unbeaten streaks, and points per match
- **Contextual:** Tournament importance weight, continent, and host advantage

### Model Selection: Why XGBoost?
We evaluated Logistic Regression, Random Forest, and XGBoost.
XGBoost yielded the highest Discriminative Ability (ROC-AUC) and Log Loss performance on the validation set (2022-2023 matches).
Because standard Gradient Boosted Trees tend to push probabilities away from 0 and 1, **Platt Scaling (CalibratedClassifierCV)** was applied to produce highly calibrated match probabilities.

### Explainability
Using **SHAP (SHapley Additive exPlanations)**, the model provides a waterfall decomposition of any simulated match, quantifying exactly how much Elo advantage or recent defensive form influenced the prediction.

---

## 📸 Dashboard Previews

<div align="center">
  <img src="assets/screenshots/match_predictor.png" width="45%" alt="Match Predictor">
  <img src="assets/screenshots/team_profiles.png" width="45%" alt="Team Profiles">
</div>
<br>
<div align="center">
  <img src="assets/screenshots/shap_explainability.png" width="90%" alt="SHAP Explainability">
</div>

---

## 🚀 How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/fifa-world-cup-prediction.git
cd fifa-world-cup-prediction
```

### 2. Install Dependencies
Ensure you have Python 3.11 installed.
```bash
pip install -r requirements.txt
```

### 3. Reproduce the Pipeline
You can re-run the entire pipeline from scratch. (Data files are already provided in `data/`, but running these scripts will regenerate them).

```bash
# 1. Feature Engineering (Computes Elo and rolling features)
python features/data_processing.py

# 2. Model Training (Trains XGBoost and applies Platt Scaling)
python models/model_training.py

# 3. Tournament Simulation (Runs 10,000 Monte Carlo iterations)
python simulation/simulator.py
```

### 4. Launch the Dashboard
```bash
python -m streamlit run app.py
```

---

## ⚠️ Known Limitations

- **No Squad/Injury Data:** The model uses historic team form but cannot account for current key player injuries.
- **No xG Metrics:** Expected Goals (xG) data is not uniformly available for all international matches over the last 15 years, so Poisson distributions rely on actual goals.
- **Managerial/Tactical Changes:** The model is purely data-driven and does not explicitly account for sudden shifts in coaching staff.

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
