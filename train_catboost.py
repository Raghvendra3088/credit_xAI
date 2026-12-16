import os
import numpy as np
import pandas as pd
import optuna
from catboost import CatBoostClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    matthews_corrcoef
)
import joblib

PROJECT_ROOT = os.path.dirname(__file__)
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "catboost_model.cbm")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

def objective(trial, X_train, y_train, X_test, y_test):
    params = {
        'iterations': 100,
        'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.3, log=True),
        'depth': trial.suggest_int('depth', 4, 10),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-3, 10.0, log=True),
        'random_strength': trial.suggest_float('random_strength', 1e-3, 10.0, log=True),
        'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 1.0),
        'task_type': 'GPU',
        'eval_metric': 'AUC',
        'random_seed': 42,
        'verbose': 0
    }
    
    model = CatBoostClassifier(**params)
    model.fit(X_train, y_train, eval_set=(X_test, y_test), early_stopping_rounds=20, verbose=False)
    
    y_prob = model.predict_proba(X_test)[:, 1]
    return average_precision_score(y_test, y_prob)

def train_catboost(X_train, y_train, X_test, y_test):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(os.path.join(PROJECT_ROOT, "models"), exist_ok=True)
    
    study = optuna.create_study(direction='maximize')
    study.optimize(lambda t: objective(t, X_train, y_train, X_test, y_test), n_trials=50)
    
    best_params = study.best_params
    best_params['iterations'] = 500
    best_params['task_type'] = 'GPU'
    best_params['random_seed'] = 42
    best_params['verbose'] = 0
    
    model = CatBoostClassifier(**best_params)
    model.fit(X_train, y_train, eval_set=(X_test, y_test), early_stopping_rounds=50, verbose=False)
    
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    
    metrics = {
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "ROC_AUC": roc_auc_score(y_test, y_prob),
        "PR_AUC": average_precision_score(y_test, y_prob),
        "MCC": matthews_corrcoef(y_test, y_pred)
    }
    
    print(f"\n[CatBoost] Best Params: {study.best_params}")
    print(f"[CatBoost] Test Metrics: {metrics}")
    
    model.save_model(MODEL_PATH)
    pd.DataFrame([metrics]).to_csv(os.path.join(RESULTS_DIR, "catboost_metrics.csv"), index=False)
    return model

if __name__ == "__main__":
    import sys
    sys.path.insert(0, PROJECT_ROOT)
    from preprocess import run_pipeline
    data = run_pipeline()
    train_catboost(data["X_train"], data["y_train"], data["X_test"], data["y_test"])
