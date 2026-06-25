import pandas as pd
import numpy as np
import pickle
import json
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss, confusion_matrix
import xgboost as xgb
import warnings

warnings.filterwarnings('ignore')

FEATURES = [
    # Original features
    'elo_team_A', 'elo_team_B', 'elo_difference',
    'team_A_last_5_win_rate', 'team_B_last_5_win_rate',
    'team_A_avg_goals_scored', 'team_B_avg_goals_scored',
    'team_A_avg_goals_conceded', 'team_B_avg_goals_conceded',
    'team_A_last_10_goal_difference', 'team_B_last_10_goal_difference',
    'neutral_ground', 'tournament_importance',
    'world_cup_experience_A', 'world_cup_experience_B',
    # New features
    'avg_opp_elo_A', 'avg_opp_elo_B',
    'last_3_pts_A', 'last_3_pts_B',
    'last_10_pts_A', 'last_10_pts_B',
    'unbeaten_streak_A', 'unbeaten_streak_B',
    'host_A', 'host_B',
    'same_continent',
    'days_since_last_match_A', 'days_since_last_match_B',
    'goals_scored_last5_A', 'goals_scored_last5_B',
    'goals_conceded_last5_A', 'goals_conceded_last5_B',
]

def train_and_evaluate():
    print("Loading processed features...")
    df = pd.read_csv('processed_features.csv')
    df['date'] = pd.to_datetime(df['date'])

    # Use only features that exist in this dataset (robust to old csvs)
    available_features = [f for f in FEATURES if f in df.columns]
    print(f"Using {len(available_features)} features.")

    target = 'target'

    # Time-Based Split (no data leakage)
    print("Splitting data based on time...")
    train_mask = (df['date'].dt.year >= 2010) & (df['date'].dt.year <= 2021)
    val_mask   = (df['date'].dt.year >= 2022) & (df['date'].dt.year <= 2023)
    test_mask  = (df['date'].dt.year >= 2024)

    X_train, y_train = df[train_mask][available_features].fillna(0), df[train_mask][target]
    X_val,   y_val   = df[val_mask][available_features].fillna(0),   df[val_mask][target]
    X_test,  y_test  = df[test_mask][available_features].fillna(0),  df[test_mask][target]

    print(f"Train size: {len(X_train)}, Val size: {len(X_val)}, Test size: {len(X_test)}")

    models = {
        'Logistic Regression': LogisticRegression(max_iter=2000, C=1.0, random_state=42),
        'Random Forest':       RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
        'XGBoost':             xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                                                  eval_metric='mlogloss', use_label_encoder=False,
                                                  random_state=42),
    }

    best_model = None
    best_accuracy = 0
    best_model_name = ""
    all_results = {}

    print("\n--- Model Evaluation ---")
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)

        metrics = {}
        for split_name, X_split, y_split in [("train", X_train, y_train),
                                               ("val",   X_val,   y_val),
                                               ("test",  X_test,  y_test)]:
            if len(y_split) == 0:
                metrics[split_name] = {"accuracy": None, "f1": None, "log_loss": None, "confusion_matrix": None}
                continue
            preds = model.predict(X_split)
            probs = model.predict_proba(X_split)
            metrics[split_name] = {
                "accuracy":         round(accuracy_score(y_split, preds), 4),
                "f1":               round(f1_score(y_split, preds, average='weighted'), 4),
                "log_loss":         round(log_loss(y_split, probs), 4),
                "confusion_matrix": confusion_matrix(y_split, preds).tolist(),
            }

        all_results[name] = metrics

        val_acc = metrics["val"]["accuracy"] or 0
        print(f"  Val Accuracy: {val_acc:.4f}  |  F1: {metrics['val']['f1']}  |  Log Loss: {metrics['val']['log_loss']}")

        if val_acc > best_accuracy:
            best_accuracy = val_acc
            best_model = model
            best_model_name = name

    print(f"\nBest Model: {best_model_name} — Val Accuracy: {best_accuracy:.4f}")

    # Save best model + feature list
    with open('best_model.pkl', 'wb') as f:
        pickle.dump(best_model, f)
    with open('model_features.pkl', 'wb') as f:
        pickle.dump(available_features, f)

    # Save all metrics for the dashboard
    metrics_payload = {
        "best_model": best_model_name,
        "feature_count": len(available_features),
        "features": available_features,
        "results": all_results,
    }
    with open('model_metrics.json', 'w') as f:
        json.dump(metrics_payload, f, indent=2)

    print("Saved: best_model.pkl, model_features.pkl, model_metrics.json")

if __name__ == "__main__":
    train_and_evaluate()
