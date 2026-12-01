"""
train_xgboost.py
================
Implements the XGBoost model described in Ali (2024):

  • XGBoost classifier (Chen & Guestrin, 2016)
  • Hyperparameters optimised with Optuna
  • Evaluated with: Precision, Recall, F1, ROC AUC, PR AUC, MCC
  • Target paper metrics: P=0.93, R=0.93, F1=0.93, ROC=0.972,
                          PR=0.980, MCC=0.865

Paper quote: 'XGBoost was selected due to its strong performance
on structured financial data. Hyperparameters were optimised using Optuna.'
"""

import os
import json
import numpy as np
import pandas as pd
import optuna
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from xgboost import XGBClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    matthews_corrcoef, classification_report,
    confusion_matrix, ConfusionMatrixDisplay,
    RocCurveDisplay, PrecisionRecallDisplay,
)

# ── paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT  = os.path.dirname(__file__)
MODEL_PATH    = os.path.join(PROJECT_ROOT, "models", "xgboost_model.pkl")
RESULTS_DIR   = os.path.join(PROJECT_ROOT, "results")
PARAMS_PATH   = os.path.join(PROJECT_ROOT, "models", "xgboost_best_params.json")

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ── objective for Optuna ───────────────────────────────────────────────────────

def _objective(trial, X_train, y_train, X_val, y_val):
    params = {
        "n_estimators":      trial.suggest_int("n_estimators", 100, 500),
        "max_depth":         trial.suggest_int("max_depth", 3, 10),
        "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight":  trial.suggest_int("min_child_weight", 1, 10),
        "gamma":             trial.suggest_float("gamma", 0.0, 5.0),
        "reg_alpha":         trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda":        trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "use_label_encoder": False,
        "eval_metric":       "aucpr",
        "random_state":      42,
        "n_jobs":            -1,
        "tree_method":       "hist",
        "device":            "cuda",
    }
    model = XGBClassifier(**params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    y_prob = model.predict_proba(X_val)[:, 1]
    return average_precision_score(y_val, y_prob)   # optimise PR AUC


# ── main training function ─────────────────────────────────────────────────────

def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test:  pd.DataFrame,
    y_test:  pd.Series,
    n_trials: int = 50,
    random_state: int = 42,
) -> dict:
    """
    Train XGBoost with Optuna tuning and return evaluation metrics.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(os.path.join(PROJECT_ROOT, "models"), exist_ok=True)

    print("\n" + "=" * 60)
    print("  XGBoost — Optuna Hyperparameter Search")
    print(f"  Trials: {n_trials}")
    print("=" * 60)

    # 80/20 internal val split from training data
    from sklearn.model_selection import train_test_split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=random_state
    )

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(
        lambda trial: _objective(trial, X_tr, y_tr, X_val, y_val),
        n_trials=n_trials,
        show_progress_bar=True,
    )

    best_params = study.best_params
    best_params.update({"use_label_encoder": False, "eval_metric": "aucpr",
                         "random_state": random_state, "n_jobs": -1,
                         "tree_method": "hist", "device": "cuda"})
    print(f"\n[XGBoost] Best PR AUC (val): {study.best_value:.4f}")
    print(f"[XGBoost] Best params: {best_params}")

    with open(PARAMS_PATH, "w") as f:
        json.dump(best_params, f, indent=2)

    # ── final model on full train set ──────────────────────────────────────────
    model = XGBClassifier(**best_params)
    model.fit(X_train, y_train, verbose=False)
    joblib.dump(model, MODEL_PATH)
    print(f"[XGBoost] Model saved → {MODEL_PATH}")

    # ── evaluation ────────────────────────────────────────────────────────────
    y_pred  = model.predict(X_test)
    y_prob  = model.predict_proba(X_test)[:, 1]

    metrics = _compute_metrics(y_test, y_pred, y_prob, label="XGBoost")
    _save_plots(model, X_test, y_test, y_pred, y_prob, feature_names=list(X_train.columns))

    return {"model": model, "metrics": metrics}


# ── metric helpers ─────────────────────────────────────────────────────────────

def _compute_metrics(y_true, y_pred, y_prob, label="Model") -> dict:
    p   = precision_score(y_true, y_pred)
    r   = recall_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred)
    roc = roc_auc_score(y_true, y_prob)
    pr  = average_precision_score(y_true, y_prob)
    mcc = matthews_corrcoef(y_true, y_pred)

    metrics = {"Precision": p, "Recall": r, "F1": f1,
               "ROC_AUC": roc, "PR_AUC": pr, "MCC": mcc}

    print(f"\n{'─'*50}")
    print(f"  {label} — Test Set Metrics")
    print(f"{'─'*50}")
    for k, v in metrics.items():
        print(f"  {k:<12}: {v:.4f}")
    print(f"{'─'*50}")
    print(classification_report(y_true, y_pred, target_names=["Non-Fraud", "Fraud"]))

    # Compare with paper targets
    paper = {"Precision": 0.93, "Recall": 0.93, "F1": 0.93,
              "ROC_AUC": 0.972, "PR_AUC": 0.980, "MCC": 0.865}
    print("  Paper targets vs achieved:")
    for k in metrics:
        delta = metrics[k] - paper.get(k, 0)
        sign  = "+" if delta >= 0 else ""
        print(f"  {k:<12}: paper={paper.get(k,'–')}  achieved={metrics[k]:.4f}  Δ={sign}{delta:.4f}")

    # Save to CSV
    pd.DataFrame([metrics]).to_csv(
        os.path.join(RESULTS_DIR, "xgboost_metrics.csv"), index=False
    )
    return metrics


def _save_plots(model, X_test, y_test, y_pred, y_prob, feature_names):
    # Confusion matrix
    cm  = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["Non-Fraud", "Fraud"]).plot(ax=ax, colorbar=False)
    ax.set_title("XGBoost — Confusion Matrix")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "xgboost_confusion_matrix.png"), dpi=150)
    plt.close(fig)

    # ROC curve
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_test, y_prob, ax=ax, name="XGBoost")
    ax.set_title("XGBoost — ROC Curve")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "xgboost_roc_curve.png"), dpi=150)
    plt.close(fig)

    # PR curve
    fig, ax = plt.subplots(figsize=(5, 4))
    PrecisionRecallDisplay.from_predictions(y_test, y_prob, ax=ax, name="XGBoost")
    ax.set_title("XGBoost — Precision-Recall Curve")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "xgboost_pr_curve.png"), dpi=150)
    plt.close(fig)

    # Feature importance (built-in)
    importances = model.feature_importances_
    idx  = np.argsort(importances)[::-1][:15]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([feature_names[i] for i in idx[::-1]], importances[idx[::-1]])
    ax.set_xlabel("Importance")
    ax.set_title("XGBoost — Top-15 Feature Importances")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "xgboost_feature_importance.png"), dpi=150)
    plt.close(fig)

    print(f"[XGBoost] Plots saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    from preprocess import run_pipeline
    data = run_pipeline()
    train_xgboost(
        data["X_train"], data["y_train"],
        data["X_test"],  data["y_test"],
        n_trials=50,
    )
