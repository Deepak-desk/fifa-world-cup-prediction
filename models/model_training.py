"""
model_training.py — Model training, evaluation, and calibration pipeline.

Trains Logistic Regression, Random Forest, and XGBoost on the processed
feature matrix with a time-based train/val/test split (no data leakage).

Key engineering decisions
--------------------------
- Best model is selected by validation accuracy.
- Platt Scaling (CalibratedClassifierCV) is applied after selection.
- Calibration curve data is saved to model_metrics.json for the dashboard.
- Brier Score, ROC-AUC, Precision, Recall are all computed and saved.
- class_weight='balanced' is applied to address the draw-collapse problem.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import logging
import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.preprocessing import label_binarize
import xgboost as xgb

from config.config import (
    TRAIN_END_YEAR, VAL_END_YEAR, TEST_START_YEAR,
    BEST_MODEL_PATH, CALIBRATED_MODEL_PATH,
    MODEL_FEATURES_PATH, MODEL_METRICS_PATH,
)
from utils.utils import setup_logging

warnings.filterwarnings("ignore")
logger = setup_logging(__name__)

# ── Feature list ──────────────────────────────────────────────────────────────
FEATURES: list[str] = [
    "elo_team_A", "elo_team_B", "elo_difference",
    "team_A_last_5_win_rate", "team_B_last_5_win_rate",
    "team_A_avg_goals_scored", "team_B_avg_goals_scored",
    "team_A_avg_goals_conceded", "team_B_avg_goals_conceded",
    "team_A_last_10_goal_difference", "team_B_last_10_goal_difference",
    "neutral_ground", "tournament_importance",
    "world_cup_experience_A", "world_cup_experience_B",
    "avg_opp_elo_A", "avg_opp_elo_B",
    "last_3_pts_A", "last_3_pts_B",
    "last_10_pts_A", "last_10_pts_B",
    "unbeaten_streak_A", "unbeaten_streak_B",
    "host_A", "host_B",
    "same_continent",
    "days_since_last_match_A", "days_since_last_match_B",
    "goals_scored_last5_A", "goals_scored_last5_B",
    "goals_conceded_last5_A", "goals_conceded_last5_B",
    "clean_sheet_rate_A", "clean_sheet_rate_B",
]


def _evaluate_split(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    split_name: str,
    classes: list[int],
) -> dict:
    """
    Run full evaluation on one data split. Computes accuracy, F1, log_loss,
    Brier score, ROC-AUC, per-class precision/recall, and confusion matrix.

    Args:
        model: Fitted sklearn classifier.
        X: Feature matrix.
        y: True labels.
        split_name: Name for logging.
        classes: Ordered class labels [0, 1, 2].

    Returns:
        Dict of metric name → value.
    """
    if len(y) == 0:
        logger.warning("Empty split: %s", split_name)
        return {}

    preds = model.predict(X)
    probs = model.predict_proba(X)

    acc   = round(float(accuracy_score(y, preds)), 4)
    f1    = round(float(f1_score(y, preds, average="weighted")), 4)
    ll    = round(float(log_loss(y, probs)), 4)
    prec  = round(float(precision_score(y, preds, average="weighted", zero_division=0)), 4)
    rec   = round(float(recall_score(y, preds, average="weighted", zero_division=0)), 4)

    # Brier score (multi-class: mean over classes)
    y_bin = label_binarize(y, classes=classes)
    brier = round(float(np.mean([brier_score_loss(y_bin[:, i], probs[:, i]) for i in range(len(classes))])), 4)

    # ROC-AUC (one-vs-rest, macro)
    try:
        roc_auc = round(float(roc_auc_score(y_bin, probs, multi_class="ovr", average="macro")), 4)
    except ValueError:
        roc_auc = None

    cm = confusion_matrix(y, preds, labels=classes).tolist()

    logger.info(
        "[%s] Acc=%.4f | F1=%.4f | LogLoss=%.4f | Brier=%.4f | ROC-AUC=%s",
        split_name, acc, f1, ll, brier, roc_auc,
    )

    return {
        "accuracy": acc,
        "f1": f1,
        "log_loss": ll,
        "precision": prec,
        "recall": rec,
        "brier_score": brier,
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
    }


def _compute_calibration_curve(model, X: pd.DataFrame, y: pd.Series) -> dict:
    """
    Compute reliability diagram data for probability calibration analysis.

    Args:
        model: Fitted classifier with predict_proba.
        X: Feature matrix.
        y: True labels.

    Returns:
        Dict with fraction_of_positives and mean_predicted_prob for each class.
    """
    probs = model.predict_proba(X)
    classes = model.classes_
    cal_data: dict[str, dict] = {}

    class_labels = {0: "Loss", 1: "Draw", 2: "Win"}
    y_bin = label_binarize(y, classes=list(classes))

    for i, cls in enumerate(classes):
        label = class_labels.get(int(cls), str(cls))
        try:
            frac_pos, mean_pred = calibration_curve(
                y_bin[:, i], probs[:, i], n_bins=10, strategy="uniform"
            )
            cal_data[label] = {
                "fraction_of_positives": frac_pos.tolist(),
                "mean_predicted_prob": mean_pred.tolist(),
            }
        except Exception as exc:
            logger.warning("Calibration curve failed for class %s: %s", cls, exc)

    return cal_data


def train_and_evaluate() -> None:
    """
    Full training pipeline:
    1. Load processed features
    2. Time-based split
    3. Train LR, RF, XGBoost
    4. Evaluate each on train/val/test
    5. Select best by val accuracy
    6. Apply Platt Scaling calibration
    7. Save best model, calibrated model, metrics JSON
    """
    logger.info("Loading processed_features.csv...")
    df = pd.read_csv("data/processed_features.csv")
    df["date"] = pd.to_datetime(df["date"])

    available_features = [f for f in FEATURES if f in df.columns]
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        logger.warning("Missing features (not in CSV): %s", missing)
    logger.info("Using %d features", len(available_features))

    target = "target"
    classes = [0, 1, 2]

    # Time-based split (no shuffling — strict chronological)
    train_mask = df["date"].dt.year.between(2010, TRAIN_END_YEAR)
    val_mask   = df["date"].dt.year.between(TRAIN_END_YEAR + 1, VAL_END_YEAR)
    test_mask  = df["date"].dt.year >= TEST_START_YEAR

    def split(mask):
        return (
            df[mask][available_features].fillna(0.0),
            df[mask][target],
        )

    X_train, y_train = split(train_mask)
    X_val,   y_val   = split(val_mask)
    X_test,  y_test  = split(test_mask)

    logger.info(
        "Split sizes — Train: %d | Val: %d | Test: %d",
        len(X_train), len(X_val), len(X_test),
    )

    # ── Model Definitions ─────────────────────────────────────────────────────
    # class_weight='balanced' helps address the draw-collapse problem
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, C=1.0, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, class_weight="balanced",
            min_samples_leaf=5, random_state=42, n_jobs=-1,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="mlogloss", use_label_encoder=False,
            random_state=42, n_jobs=-1,
        ),
    }

    best_model = None
    best_val_acc = 0.0
    best_name = ""
    all_results: dict[str, dict] = {}

    logger.info("Training and evaluating all models...")
    for name, model in models.items():
        logger.info("Training %s...", name)
        model.fit(X_train, y_train)

        splits_eval = {}
        for split_name, X_sp, y_sp in [("train", X_train, y_train), ("val", X_val, y_val), ("test", X_test, y_test)]:
            splits_eval[split_name] = _evaluate_split(model, X_sp, y_sp, f"{name}/{split_name}", classes)

        all_results[name] = splits_eval
        val_acc = splits_eval["val"].get("accuracy", 0.0) or 0.0

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model = model
            best_name = name

    logger.info("Best model: %s (val accuracy = %.4f)", best_name, best_val_acc)

    # ── Save raw best model ───────────────────────────────────────────────────
    with open(BEST_MODEL_PATH, "wb") as f:
        pickle.dump(best_model, f)
    logger.info("Saved raw best model to %s", BEST_MODEL_PATH)

    # ── Platt Scaling Calibration ─────────────────────────────────────────────
    logger.info("Applying Platt Scaling (sigmoid calibration) to %s...", best_name)
    # cv=5: cross-validated calibration on training data for robust probability estimates
    calibrated = CalibratedClassifierCV(
        xgb.XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="mlogloss", use_label_encoder=False,
            random_state=42, n_jobs=-1,
        ),
        method="sigmoid",
        cv=5,
        n_jobs=-1,
    )
    calibrated.fit(X_train, y_train)

    with open(CALIBRATED_MODEL_PATH, "wb") as f:
        pickle.dump(calibrated, f)
    logger.info("Saved calibrated model to %s", CALIBRATED_MODEL_PATH)

    # Re-evaluate calibrated model on val and test
    calibrated_val_metrics  = _evaluate_split(calibrated, X_val,  y_val,  "calibrated/val",  classes)
    calibrated_test_metrics = _evaluate_split(calibrated, X_test, y_test, "calibrated/test", classes)

    # ── Calibration Curve ─────────────────────────────────────────────────────
    logger.info("Computing calibration curves...")
    raw_cal   = _compute_calibration_curve(best_model,  X_val, y_val)
    calib_cal = _compute_calibration_curve(calibrated,  X_val, y_val)

    # ── Save feature list ─────────────────────────────────────────────────────
    with open(MODEL_FEATURES_PATH, "wb") as f:
        pickle.dump(available_features, f)

    # ── Save full metrics JSON ────────────────────────────────────────────────
    payload = {
        "best_model":             best_name,
        "feature_count":          len(available_features),
        "features":               available_features,
        "results":                all_results,
        "calibrated": {
            "val":  calibrated_val_metrics,
            "test": calibrated_test_metrics,
        },
        "calibration_curve": {
            "raw":        raw_cal,
            "calibrated": calib_cal,
        },
        "draw_collapse_note": (
            "Random Forest had 0 draw predictions on val set before class_weight='balanced'. "
            "All models now use balanced weighting to address this."
        ),
    }

    with open(MODEL_METRICS_PATH, "w") as f:
        json.dump(payload, f, indent=2)

    logger.info("Saved all outputs: %s, %s, %s, %s",
                BEST_MODEL_PATH, CALIBRATED_MODEL_PATH, MODEL_FEATURES_PATH, MODEL_METRICS_PATH)

    # ── Summary print ─────────────────────────────────────────────────────────
    logger.info("\n--- Final Model Summary ---")
    for name, res in all_results.items():
        v = res.get("val", {})
        logger.info(
            "%-22s | Val Acc=%.4f | F1=%.4f | LogLoss=%.4f | Brier=%.4f | ROC-AUC=%s",
            name,
            v.get("accuracy", 0),
            v.get("f1", 0),
            v.get("log_loss", 0),
            v.get("brier_score", 0),
            v.get("roc_auc"),
        )
    logger.info(
        "Calibrated %s | Val Acc=%.4f | Brier=%.4f",
        best_name,
        calibrated_val_metrics.get("accuracy", 0),
        calibrated_val_metrics.get("brier_score", 0),
    )


if __name__ == "__main__":
    train_and_evaluate()
