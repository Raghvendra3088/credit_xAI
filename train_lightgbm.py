import os
import numpy as np
import pandas as pd
import optuna
import lightgbm as lgb
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    matthews_corrcoef
)
import joblib

PROJECT_ROOT = os.path.dirname(__file__)
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "lightgbm_model.pkl")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

def objective(trial, X_train, y_train, X_test, y_test):
    params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.3, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 20, 300),
        'max_depth': trial.suggest_int('max_depth', 3, 12),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
        'device': 'cpu', # Use cpu for small dataset to avoid gpu overhead, or gpu if preferred
        'verbose': -1,
        'random_state': 42
    }
    
    # Train
    model = lgb.LGBMClassifier(**params, n_estimators=100)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        eval_metric='auc',
        callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)]
    )
    
    y_prob = model.predict_proba(X_test)[:, 1]
    pr_auc = average_precision_score(y_test, y_prob)
    return pr_auc

def train_lightgbm(X_train, y_train, X_test, y_test):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(os.path.join(PROJECT_ROOT, "models"), exist_ok=True)
    
    study = optuna.create_study(direction='maximize')
    study.optimize(lambda t: objective(t, X_train, y_train, X_test, y_test), n_trials=50)
    
    best_params = study.best_params
    best_params['objective'] = 'binary'
    best_params['metric'] = 'auc'
    best_params['boosting_type'] = 'gbdt'
    best_params['verbose'] = -1
    best_params['random_state'] = 42
    
    model = lgb.LGBMClassifier(**best_params, n_estimators=200)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], eval_metric='auc', callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)])
    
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
    
    print(f"\n[LightGBM] Best Params: {study.best_params}")
    print(f"[LightGBM] Test Metrics: {metrics}")
    
    joblib.dump(model, MODEL_PATH)
    pd.DataFrame([metrics]).to_csv(os.path.join(RESULTS_DIR, "lightgbm_metrics.csv"), index=False)
    return model

if __name__ == "__main__":
    import sys
    sys.path.insert(0, PROJECT_ROOT)
    from preprocess import run_pipeline
    data = run_pipeline()
    train_lightgbm(data["X_train"], data["y_train"], data["X_test"], data["y_test"])
