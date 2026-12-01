"""
train_dnn.py
============
Implements the Deep Neural Network described in Ali (2024):

  • Batch Normalisation after each Dense layer
  • Dropout for regularisation
  • L2 weight regularisation
  • Early stopping + learning rate reduction
  • Target paper metrics: P=0.95, R=0.95, F1=0.95, ROC=0.982,
                          PR=0.987, MCC=0.909

Paper quote: 'A deep neural network was developed incorporating
batch normalisation, dropout and L2 regularisation to improve
generalisation and mitigate overfitting.'
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras import layers, regularizers, callbacks, Model
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    matthews_corrcoef, classification_report,
    confusion_matrix, ConfusionMatrixDisplay,
    RocCurveDisplay, PrecisionRecallDisplay,
)

# ── reproducibility ────────────────────────────────────────────────────────────
SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

# ── paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(__file__)
MODEL_PATH   = os.path.join(PROJECT_ROOT, "models", "dnn_model.keras")
HIST_PATH    = os.path.join(PROJECT_ROOT, "models", "dnn_history.json")
RESULTS_DIR  = os.path.join(PROJECT_ROOT, "results")


# ── model architecture ─────────────────────────────────────────────────────────

def build_dnn(input_dim: int, l2_lambda: float = 1e-4, dropout_rate: float = 0.3) -> Model:
    """
    DNN architecture replicating the paper:
      Dense → BatchNorm → Dropout → …  × 4 layers → Output (sigmoid)
    """
    inp = tf.keras.Input(shape=(input_dim,), name="input")

    # Block 1
    x = layers.Dense(256, kernel_regularizer=regularizers.l2(l2_lambda), name="dense_1")(inp)
    x = layers.BatchNormalization(name="bn_1")(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(dropout_rate, name="drop_1")(x)

    # Block 2
    x = layers.Dense(128, kernel_regularizer=regularizers.l2(l2_lambda), name="dense_2")(x)
    x = layers.BatchNormalization(name="bn_2")(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(dropout_rate, name="drop_2")(x)

    # Block 3
    x = layers.Dense(64, kernel_regularizer=regularizers.l2(l2_lambda), name="dense_3")(x)
    x = layers.BatchNormalization(name="bn_3")(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(dropout_rate, name="drop_3")(x)

    # Block 4
    x = layers.Dense(32, kernel_regularizer=regularizers.l2(l2_lambda), name="dense_4")(x)
    x = layers.BatchNormalization(name="bn_4")(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(dropout_rate / 2, name="drop_4")(x)

    # Output
    out = layers.Dense(1, activation="sigmoid", name="output")(x)

    model = Model(inputs=inp, outputs=out, name="fraud_dnn")
    return model


# ── training ───────────────────────────────────────────────────────────────────

def train_dnn(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test:  pd.DataFrame,
    y_test:  pd.Series,
    epochs: int = 50,
    batch_size: int = 8,
    learning_rate: float = 1e-3,
    l2_lambda: float = 1e-4,
    dropout_rate: float = 0.30,
    random_state: int = SEED,
) -> dict:
    """
    Train the DNN and return model + metrics dict.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(os.path.join(PROJECT_ROOT, "models"), exist_ok=True)

    tf.random.set_seed(random_state)
    np.random.seed(random_state)

    input_dim = X_train.shape[1]
    model     = build_dnn(input_dim, l2_lambda, dropout_rate)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.AUC(curve="PR", name="pr_auc"),
            tf.keras.metrics.AUC(curve="ROC", name="roc_auc"),
            "accuracy",
        ],
    )

    model.summary()

    # ── callbacks ─────────────────────────────────────────────────────────────
    cbs = [
        callbacks.EarlyStopping(
            monitor="val_pr_auc", mode="max",
            patience=10, restore_best_weights=True, verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_pr_auc", mode="max",
            factor=0.5, patience=5, min_lr=1e-6, verbose=1,
        ),
        callbacks.ModelCheckpoint(
            MODEL_PATH, monitor="val_pr_auc", mode="max",
            save_best_only=True, verbose=0,
        ),
    ]

    print("\n" + "=" * 60)
    print("  DNN — Training")
    print(f"  Epochs: {epochs}  |  Batch: {batch_size}  |  LR: {learning_rate}")
    print("=" * 60)

    history = model.fit(
        X_train.values, y_train.values,
        validation_split=0.20,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=cbs,
        verbose=1,
    )

    # Save history
    hist_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    with open(HIST_PATH, "w") as f:
        json.dump(hist_dict, f, indent=2)

    print(f"[DNN] Model saved → {MODEL_PATH}")

    # ── evaluation ────────────────────────────────────────────────────────────
    y_prob = model.predict(X_test.values, verbose=0).flatten()
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = _compute_metrics(y_test, y_pred, y_prob, label="DNN")
    _save_plots(history, X_test, y_test, y_pred, y_prob)

    return {"model": model, "metrics": metrics, "history": history}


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

    paper = {"Precision": 0.95, "Recall": 0.95, "F1": 0.95,
             "ROC_AUC": 0.982, "PR_AUC": 0.987, "MCC": 0.909}
    print("  Paper targets vs achieved:")
    for k in metrics:
        delta = metrics[k] - paper.get(k, 0)
        sign  = "+" if delta >= 0 else ""
        print(f"  {k:<12}: paper={paper.get(k,'–')}  achieved={metrics[k]:.4f}  Δ={sign}{delta:.4f}")

    pd.DataFrame([metrics]).to_csv(
        os.path.join(RESULTS_DIR, "dnn_metrics.csv"), index=False
    )
    return metrics


def _save_plots(history, X_test, y_test, y_pred, y_prob):
    hist = history.history

    # Fig 1 — Training vs Validation Accuracy (replicates paper Fig. 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(hist["accuracy"],     label="Train Accuracy")
    ax.plot(hist["val_accuracy"], label="Validation Accuracy")
    ax.set_xlabel("Epochs")
    ax.set_ylabel("Accuracy")
    ax.set_title("Training vs Validation Accuracy for the DNN")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "dnn_train_val_accuracy.png"), dpi=150)
    plt.close(fig)

    # Fig 2 — Training vs Validation Loss (replicates paper Fig. 2)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(hist["loss"],     label="Train Loss")
    ax.plot(hist["val_loss"], label="Validation Loss")
    ax.set_xlabel("Epochs")
    ax.set_ylabel("Loss")
    ax.set_title("Training vs Validation Loss for the DNN")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "dnn_train_val_loss.png"), dpi=150)
    plt.close(fig)

    # PR AUC curve during training
    if "pr_auc" in hist:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(hist["pr_auc"],     label="Train PR AUC")
        ax.plot(hist["val_pr_auc"], label="Val PR AUC")
        ax.set_xlabel("Epochs")
        ax.set_ylabel("PR AUC")
        ax.set_title("Training vs Validation PR AUC")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, "dnn_train_val_prauc.png"), dpi=150)
        plt.close(fig)

    # Confusion matrix
    cm  = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["Non-Fraud", "Fraud"]).plot(ax=ax, colorbar=False)
    ax.set_title("DNN — Confusion Matrix")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "dnn_confusion_matrix.png"), dpi=150)
    plt.close(fig)

    # ROC
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_test, y_prob, ax=ax, name="DNN")
    ax.set_title("DNN — ROC Curve")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "dnn_roc_curve.png"), dpi=150)
    plt.close(fig)

    # PR curve
    fig, ax = plt.subplots(figsize=(5, 4))
    PrecisionRecallDisplay.from_predictions(y_test, y_prob, ax=ax, name="DNN")
    ax.set_title("DNN — Precision-Recall Curve")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "dnn_pr_curve.png"), dpi=150)
    plt.close(fig)

    print(f"[DNN] Plots saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, PROJECT_ROOT)
    from preprocess import run_pipeline
    data = run_pipeline()
    train_dnn(
        data["X_train"], data["y_train"],
        data["X_test"],  data["y_test"],
        epochs=50,
    )
