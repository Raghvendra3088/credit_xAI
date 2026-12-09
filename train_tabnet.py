import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    matthews_corrcoef
)
import torch
from pytorch_tabnet.tab_model import TabNetClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(__file__)
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "tabnet_model")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

def train_tabnet(X_train, y_train, X_test, y_test, epochs=50, batch_size=8):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(os.path.join(PROJECT_ROOT, "models"), exist_ok=True)
    
    # Split train for internal validation
    from sklearn.model_selection import train_test_split
    X_tr, X_val, y_tr, y_val = train_test_split(X_train.values, y_train.values, test_size=0.2, random_state=42, stratify=y_train.values)
    
    clf = TabNetClassifier(
        n_d=16, n_a=16, n_steps=4,
        gamma=1.3, n_independent=2, n_shared=2,
        optimizer_fn=torch.optim.Adam,
        optimizer_params=dict(lr=1e-3),
        scheduler_params={"step_size":10, "gamma":0.9},
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        mask_type='entmax',
        verbose=1
    )
    
    print("\n" + "=" * 60)
    print("  TabNet — Training")
    print("=" * 60)
    
    clf.fit(
        X_train=X_tr, y_train=y_tr,
        eval_set=[(X_val, y_val)],
        eval_name=['val'],
        eval_metric=['auc'],
        max_epochs=epochs, patience=10,
        batch_size=batch_size, virtual_batch_size=batch_size,
        num_workers=0,
        drop_last=False
    )
    
    y_prob = clf.predict_proba(X_test.values)[:, 1]
    y_pred = clf.predict(X_test.values)
    
    metrics = {
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "ROC_AUC": roc_auc_score(y_test, y_prob),
        "PR_AUC": average_precision_score(y_test, y_prob),
        "MCC": matthews_corrcoef(y_test, y_pred)
    }
    
    print(f"\n  TabNet Test Metrics: {metrics}")
    
    clf.save_model(MODEL_PATH)
    pd.DataFrame([metrics]).to_csv(os.path.join(RESULTS_DIR, "tabnet_metrics.csv"), index=False)
    
    # Save Feature Importances
    feat_importances = clf.feature_importances_
    fig, ax = plt.subplots(figsize=(8, 5))
    cols = X_train.columns
    idx = np.argsort(feat_importances)[::-1][:15]
    ax.barh([cols[i] for i in idx[::-1]], feat_importances[idx[::-1]], color="orange")
    ax.set_title("TabNet Global Feature Importance")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "tabnet_feature_importance.png"), dpi=150)
    plt.close(fig)
    
    # Extract Masks for a test batch
    explain_matrix, masks = clf.explain(X_test.values)
    fig, axs = plt.subplots(1, len(masks), figsize=(12, 4))
    for i in range(len(masks)):
        axs[i].imshow(masks[i][:15])
        axs[i].set_title(f"Mask {i}")
    fig.suptitle("TabNet Inherent Attention Masks (15 samples)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "tabnet_masks.png"), dpi=150)
    plt.close(fig)
    
    return clf

if __name__ == "__main__":
    import sys
    sys.path.insert(0, PROJECT_ROOT)
    from preprocess import run_pipeline
    data = run_pipeline()
    train_tabnet(data["X_train"], data["y_train"], data["X_test"], data["y_test"])
