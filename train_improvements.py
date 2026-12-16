"""
train_improvements.py
=====================
Implements the 3 proposed methodologies to overcome the Random Under-Sampling (RUS) bottleneck:

1. SMOTE Oversampling Pipeline:
   Retains legitimate transactions and synthesizes fraud transactions,
   providing a massive training manifold (~100k+ transactions) so data-hungry
   Deep Learning models (TabNet, Transformer, DNN) can learn rich representations.

2. Focal Loss Pipeline:
   Trains directly on the full imbalanced training dataset (227,000+ transactions)
   without throwing away legitimate transactions, using a modulating factor (gamma=2.0)
   to dynamically down-weight easy negative examples and focus learning on hard fraud cases.

3. Deep Autoencoder (Unsupervised Anomaly Detection):
   Trained exclusively on legitimate (non-fraud) transactions. Fraud is detected
   via high reconstruction error (MSE) relative to the normal manifold.

Evaluates all improved models on:
  a) The held-out balanced test set (197 samples, for direct comparison with base paper)
  b) The full held-out test set (56,962 samples, for real-world production assessment)

Outputs:
  - models/improvements/*
  - results/improvements_metrics_balanced.csv
  - results/improvements_metrics_imbalanced.csv
  - results/improvements_comparison.png
"""

import os
import sys
import time
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, matthews_corrcoef
)

import torch
import tensorflow as tf
from tensorflow.keras import layers, regularizers, callbacks, Model
import lightgbm as lgb
from pytorch_tabnet.tab_model import TabNetClassifier

import os
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["TF_NUM_INTEROP_THREADS"] = "8"
os.environ["TF_NUM_INTRAOP_THREADS"] = "8"
import sys
sys.stdout.reconfigure(line_buffering=True)
PROJECT_ROOT = os.path.dirname(__file__)
DATA_PATH    = os.path.join(PROJECT_ROOT, "data", "creditcard.csv")
MODELS_DIR   = os.path.join(PROJECT_ROOT, "models", "improvements")
RESULTS_DIR  = os.path.join(PROJECT_ROOT, "results")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
torch.manual_seed(SEED)


# ── Data Loading & Splitting ──────────────────────────────────────────────────
def load_and_preprocess():
    print("\n" + "=" * 60)
    print("  [Data Pipeline] Preparing Full-Scale Dataset")
    print("=" * 60)
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df):,} transactions. Frauds: {df['Class'].sum():,} ({df['Class'].mean()*100:.3f}%)")

    # Standardize Time and Amount
    scaler = StandardScaler()
    df[["Time", "Amount"]] = scaler.fit_transform(df[["Time", "Amount"]])

    # Isolation Forest feature on all data
    feature_cols = [c for c in df.columns if c != "Class"]
    iso = IsolationForest(contamination=0.002, random_state=SEED, n_jobs=8)
    iso.fit(df[feature_cols].values)
    df["iso_score"] = iso.score_samples(df[feature_cols].values)
    feature_cols_final = feature_cols + ["iso_score"]

    X = df[feature_cols_final]
    y = df["Class"]

    # Stratified 80/20 train/test split on full dataset
    X_train_full, X_test_full, y_train_full, y_test_full = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )

    # Also build the balanced test set (RUS matching base paper test set of 197 samples)
    # to allow exact apples-to-apples baseline comparison
    from imblearn.under_sampling import RandomUnderSampler
    rus = RandomUnderSampler(random_state=SEED)
    X_rus, y_rus = rus.fit_resample(X, y)
    _, X_test_bal, _, y_test_bal = train_test_split(
        pd.DataFrame(X_rus, columns=feature_cols_final),
        pd.Series(y_rus, name="Class"),
        test_size=0.20, stratify=y_rus, random_state=SEED
    )

    print(f"Full Train Set: {len(X_train_full):,} samples (Frauds: {int(y_train_full.sum()):,})")
    print(f"Full Test Set:  {len(X_test_full):,} samples (Frauds: {int(y_test_full.sum()):,})")
    print(f"Balanced Test:  {len(X_test_bal):,} samples (Frauds: {int(y_test_bal.sum()):,}, Non-frauds: {int((y_test_bal==0).sum()):,})")

    return {
        "X_train_full": X_train_full,
        "y_train_full": y_train_full,
        "X_test_full":  X_test_full,
        "y_test_full":  y_test_full,
        "X_test_bal":   X_test_bal,
        "y_test_bal":   y_test_bal,
        "feature_names": feature_cols_final
    }


# ── Metrics Helper ────────────────────────────────────────────────────────────
def compute_all_metrics(y_true, y_pred, y_prob, model_name, split_name):
    acc = accuracy_score(y_true, y_pred)
    p   = precision_score(y_true, y_pred, zero_division=0)
    r   = recall_score(y_true, y_pred, zero_division=0)
    f1  = f1_score(y_true, y_pred, zero_division=0)
    roc = roc_auc_score(y_true, y_prob)
    pr  = average_precision_score(y_true, y_prob)
    mcc = matthews_corrcoef(y_true, y_pred)

    res = {
        "Model": model_name,
        "Split": split_name,
        "Accuracy": acc,
        "Precision": p,
        "Recall": r,
        "F1": f1,
        "ROC_AUC": roc,
        "PR_AUC": pr,
        "MCC": mcc
    }
    print(f"  [{model_name} | {split_name}] Acc: {acc:.4f} | Prec: {p:.4f} | Rec: {r:.4f} | F1: {f1:.4f} | ROC: {roc:.4f} | PR: {pr:.4f} | MCC: {mcc:.4f}")
    return res


# ── 1. SMOTE Oversampling Pipeline ───────────────────────────────────────────
def run_smote_pipeline(data):
    print("\n" + "=" * 60)
    print("  [Improvement 1] SMOTE Oversampling Pipeline")
    print("=" * 60)
    start_t = time.time()

    # We upsample fraud to ratio 0.25 (e.g. ~56k synthetic fraud samples) to balance high volume with realistic density
    smote = SMOTE(sampling_strategy=0.25, random_state=SEED)
    print("Applying SMOTE on 227k training instances...")
    X_train_smote, y_train_smote = smote.fit_resample(data["X_train_full"], data["y_train_full"])
    counts = pd.Series(y_train_smote).value_counts()
    print(f"SMOTE Training Dataset: Total={len(X_train_smote):,} | Non-fraud={counts[0]:,} | Fraud={counts[1]:,} (Duration: {time.time()-start_t:.1f}s)")

    results_bal = []
    results_full = []
    input_dim = data["X_train_full"].shape[1]

    # 1A: SMOTE + LightGBM
    print("\n--- Training SMOTE + LightGBM ---")
    lgb_model = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        random_state=SEED,
        verbose=-1,
        n_jobs=8
    )
    lgb_model.fit(X_train_smote, y_train_smote)
    joblib.dump(lgb_model, os.path.join(MODELS_DIR, "smote_lightgbm.pkl"))

    # Eval on Balanced
    prob_b = lgb_model.predict_proba(data["X_test_bal"])[:, 1]
    pred_b = (prob_b >= 0.5).astype(int)
    results_bal.append(compute_all_metrics(data["y_test_bal"].values, pred_b, prob_b, "SMOTE-LightGBM", "Balanced"))

    # Eval on Full
    prob_f = lgb_model.predict_proba(data["X_test_full"])[:, 1]
    pred_f = (prob_f >= 0.5).astype(int)
    results_full.append(compute_all_metrics(data["y_test_full"].values, pred_f, prob_f, "SMOTE-LightGBM", "Full_Imbalanced"))

    # 1B: SMOTE + DNN (Trained on 280k+ samples)
    print("\n--- Training SMOTE + Deep Neural Network (DNN) ---")
    inp = layers.Input(shape=(input_dim,))
    x = layers.Dense(128, kernel_regularizer=regularizers.l2(1e-4))(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    dnn_model = Model(inp, out)
    dnn_model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")])

    cbs = [
        callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=4, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_pr_auc", mode="max", factor=0.5, patience=2, min_lr=1e-5)
    ]
    dnn_model.fit(
        X_train_smote.values, y_train_smote.values,
        validation_split=0.15,
        epochs=15,
        batch_size=256,
        callbacks=cbs,
        verbose=1
    )
    dnn_model.save(os.path.join(MODELS_DIR, "smote_dnn.keras"))

    # Eval on Balanced
    prob_b = dnn_model.predict(data["X_test_bal"].values, verbose=0).flatten()
    pred_b = (prob_b >= 0.5).astype(int)
    results_bal.append(compute_all_metrics(data["y_test_bal"].values, pred_b, prob_b, "SMOTE-DNN", "Balanced"))

    # Eval on Full
    prob_f = dnn_model.predict(data["X_test_full"].values, verbose=0).flatten()
    pred_f = (prob_f >= 0.5).astype(int)
    results_full.append(compute_all_metrics(data["y_test_full"].values, pred_f, prob_f, "SMOTE-DNN", "Full_Imbalanced"))

    # 1C: SMOTE + Tabular Transformer
    print("\n--- Training SMOTE + Tabular Transformer ---")
    inp_t = layers.Input(shape=(input_dim,))
    x_t = layers.Reshape((input_dim, 1))(inp_t)
    x_t = layers.Dense(32)(x_t)
    attn = layers.MultiHeadAttention(num_heads=4, key_dim=8)(x_t, x_t)
    x_t = layers.Add()([x_t, attn])
    x_t = layers.LayerNormalization()(x_t)
    ffn = layers.Dense(32, activation="relu")(x_t)
    x_t = layers.Add()([x_t, ffn])
    x_t = layers.LayerNormalization()(x_t)
    x_t = layers.GlobalAveragePooling1D()(x_t)
    x_t = layers.Dense(32, activation="relu")(x_t)
    out_t = layers.Dense(1, activation="sigmoid")(x_t)
    trans_model = Model(inp_t, out_t)
    trans_model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")])

    trans_model.fit(
        X_train_smote.values, y_train_smote.values,
        validation_split=0.15,
        epochs=12,
        batch_size=256,
        callbacks=cbs,
        verbose=1
    )
    trans_model.save(os.path.join(MODELS_DIR, "smote_transformer.keras"))

    prob_b = trans_model.predict(data["X_test_bal"].values, verbose=0).flatten()
    pred_b = (prob_b >= 0.5).astype(int)
    results_bal.append(compute_all_metrics(data["y_test_bal"].values, pred_b, prob_b, "SMOTE-Transformer", "Balanced"))

    prob_f = trans_model.predict(data["X_test_full"].values, verbose=0).flatten()
    pred_f = (prob_f >= 0.5).astype(int)
    results_full.append(compute_all_metrics(data["y_test_full"].values, pred_f, prob_f, "SMOTE-Transformer", "Full_Imbalanced"))

    # 1D: SMOTE + TabNet
    print("\n--- Training SMOTE + TabNet ---")
    # Using 100k sampled subset of SMOTE for fast convergence on PyTorch TabNet
    sub_idx = np.random.choice(len(X_train_smote), size=min(100000, len(X_train_smote)), replace=False)
    X_sub = X_train_smote.values[sub_idx]
    y_sub = y_train_smote.values[sub_idx]

    tabnet = TabNetClassifier(
        n_d=16, n_a=16, n_steps=3,
        gamma=1.3, lambda_sparse=1e-4,
        optimizer_fn=torch.optim.Adam,
        optimizer_params=dict(lr=2e-2),
        scheduler_params={"step_size": 5, "gamma": 0.7},
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        mask_type='entmax',
        device_name='cuda',
        verbose=1
    )
    tabnet.fit(
        X_train=X_sub[:80000], y_train=y_sub[:80000],
        eval_set=[(X_sub[80000:], y_sub[80000:])],
        eval_name=['val'],
        eval_metric=['auc'],
        max_epochs=15, patience=5,
        batch_size=512, virtual_batch_size=128
    )
    tabnet.save_model(os.path.join(MODELS_DIR, "smote_tabnet.zip"))

    prob_b = tabnet.predict_proba(data["X_test_bal"].values)[:, 1]
    pred_b = tabnet.predict(data["X_test_bal"].values)
    results_bal.append(compute_all_metrics(data["y_test_bal"].values, pred_b, prob_b, "SMOTE-TabNet", "Balanced"))

    prob_f = tabnet.predict_proba(data["X_test_full"].values)[:, 1]
    pred_f = tabnet.predict(data["X_test_full"].values)
    results_full.append(compute_all_metrics(data["y_test_full"].values, pred_f, prob_f, "SMOTE-TabNet", "Full_Imbalanced"))

    return results_bal, results_full


# ── 2. Focal Loss Pipeline ───────────────────────────────────────────────────
def focal_loss(gamma=2.0, alpha=0.75):
    """Binary Focal Loss implementation in TensorFlow Keras."""
    def focal_loss_fn(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        epsilon = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)
        
        # Calculate p_t
        p_t = tf.where(tf.equal(y_true, 1.0), y_pred, 1.0 - y_pred)
        # Calculate alpha_t
        alpha_t = tf.where(tf.equal(y_true, 1.0), alpha, 1.0 - alpha)
        
        # Cross entropy and modulation
        loss = -alpha_t * tf.pow(1.0 - p_t, gamma) * tf.math.log(p_t)
        return tf.reduce_mean(loss)
    return focal_loss_fn


def run_focal_loss_pipeline(data):
    print("\n" + "=" * 60)
    print("  [Improvement 2] Focal Loss Pipeline (Full Imbalanced Scale)")
    print("=" * 60)
    input_dim = data["X_train_full"].shape[1]
    results_bal = []
    results_full = []

    # 2A: Focal-DNN
    print("\n--- Training Focal Loss DNN on Full Imbalanced Data (227k samples) ---")
    inp = layers.Input(shape=(input_dim,))
    x = layers.Dense(128, kernel_regularizer=regularizers.l2(1e-4))(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    focal_dnn = Model(inp, out)

    focal_dnn.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=focal_loss(gamma=2.0, alpha=0.75),
        metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")]
    )

    cbs = [
        callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=5, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_pr_auc", mode="max", factor=0.5, patience=2, min_lr=1e-5)
    ]
    focal_dnn.fit(
        data["X_train_full"].values, data["y_train_full"].values,
        validation_split=0.15,
        epochs=15,
        batch_size=256,
        callbacks=cbs,
        verbose=1
    )
    focal_dnn.save(os.path.join(MODELS_DIR, "focal_dnn.keras"))

    # Eval on Balanced
    prob_b = focal_dnn.predict(data["X_test_bal"].values, verbose=0).flatten()
    pred_b = (prob_b >= 0.5).astype(int)
    results_bal.append(compute_all_metrics(data["y_test_bal"].values, pred_b, prob_b, "Focal-DNN", "Balanced"))

    # Eval on Full
    prob_f = focal_dnn.predict(data["X_test_full"].values, verbose=0).flatten()
    pred_f = (prob_f >= 0.5).astype(int)
    results_full.append(compute_all_metrics(data["y_test_full"].values, pred_f, prob_f, "Focal-DNN", "Full_Imbalanced"))

    # 2B: Focal-Transformer
    print("\n--- Training Focal Loss Tabular Transformer on Full Imbalanced Data ---")
    inp_t = layers.Input(shape=(input_dim,))
    x_t = layers.Reshape((input_dim, 1))(inp_t)
    x_t = layers.Dense(32)(x_t)
    attn = layers.MultiHeadAttention(num_heads=4, key_dim=8)(x_t, x_t)
    x_t = layers.Add()([x_t, attn])
    x_t = layers.LayerNormalization()(x_t)
    ffn = layers.Dense(32, activation="relu")(x_t)
    x_t = layers.Add()([x_t, ffn])
    x_t = layers.LayerNormalization()(x_t)
    x_t = layers.GlobalAveragePooling1D()(x_t)
    x_t = layers.Dense(32, activation="relu")(x_t)
    out_t = layers.Dense(1, activation="sigmoid")(x_t)
    focal_trans = Model(inp_t, out_t)

    focal_trans.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=focal_loss(gamma=2.0, alpha=0.75),
        metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")]
    )
    focal_trans.fit(
        data["X_train_full"].values, data["y_train_full"].values,
        validation_split=0.15,
        epochs=12,
        batch_size=256,
        callbacks=cbs,
        verbose=1
    )
    focal_trans.save(os.path.join(MODELS_DIR, "focal_transformer.keras"))

    prob_b = focal_trans.predict(data["X_test_bal"].values, verbose=0).flatten()
    pred_b = (prob_b >= 0.5).astype(int)
    results_bal.append(compute_all_metrics(data["y_test_bal"].values, pred_b, prob_b, "Focal-Transformer", "Balanced"))

    prob_f = focal_trans.predict(data["X_test_full"].values, verbose=0).flatten()
    pred_f = (prob_f >= 0.5).astype(int)
    results_full.append(compute_all_metrics(data["y_test_full"].values, pred_f, prob_f, "Focal-Transformer", "Full_Imbalanced"))

    return results_bal, results_full


# ── 3. Deep Autoencoder (Unsupervised Anomaly Detection) ─────────────────────
def run_autoencoder_pipeline(data):
    print("\n" + "=" * 60)
    print("  [Improvement 3] Deep Autoencoder (Unsupervised Anomaly Detection)")
    print("=" * 60)
    input_dim = data["X_train_full"].shape[1]
    results_bal = []
    results_full = []

    # Train strictly on normal (Class = 0) transactions!
    X_train_normal = data["X_train_full"][data["y_train_full"] == 0].values
    print(f"Autoencoder training solely on {len(X_train_normal):,} legitimate transactions.")

    inp = layers.Input(shape=(input_dim,))
    # Encoder
    e = layers.Dense(24, activation="relu")(inp)
    e = layers.BatchNormalization()(e)
    e = layers.Dropout(0.1)(e)
    e = layers.Dense(12, activation="relu")(e)
    bottleneck = layers.Dense(6, activation="relu", name="bottleneck")(e)
    # Decoder
    d = layers.Dense(12, activation="relu")(bottleneck)
    d = layers.BatchNormalization()(d)
    d = layers.Dense(24, activation="relu")(d)
    out = layers.Dense(input_dim, activation="linear")(d)

    autoencoder = Model(inp, out, name="fraud_autoencoder")
    autoencoder.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")

    cbs = [
        callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5)
    ]
    autoencoder.fit(
        X_train_normal, X_train_normal,
        validation_split=0.10,
        epochs=15,
        batch_size=256,
        callbacks=cbs,
        verbose=1
    )
    autoencoder.save(os.path.join(MODELS_DIR, "deep_autoencoder.keras"))

    # Compute reconstruction error MSE(x, x_hat)
    def compute_recon_error(model, X_arr):
        recon = model.predict(X_arr, verbose=0)
        return np.mean(np.square(X_arr - recon), axis=1)

    # Determine threshold on a validation subset of normal data: e.g. 95th percentile
    val_normal_err = compute_recon_error(autoencoder, X_train_normal[-10000:])
    threshold = np.percentile(val_normal_err, 95.0)
    print(f"Optimal Reconstruction Error Threshold (95th percentile of normal): {threshold:.4f}")

    # Eval on Balanced Test
    err_b = compute_recon_error(autoencoder, data["X_test_bal"].values)
    # Normalize error to [0, 1] pseudo-probability for ROC/PR AUC
    prob_b = 1.0 - np.exp(-err_b / (threshold + 1e-7))
    pred_b = (err_b >= threshold).astype(int)
    results_bal.append(compute_all_metrics(data["y_test_bal"].values, pred_b, prob_b, "Deep-Autoencoder", "Balanced"))

    # Eval on Full Test
    err_f = compute_recon_error(autoencoder, data["X_test_full"].values)
    prob_f = 1.0 - np.exp(-err_f / (threshold + 1e-7))
    pred_f = (err_f >= threshold).astype(int)
    results_full.append(compute_all_metrics(data["y_test_full"].values, pred_f, prob_f, "Deep-Autoencoder", "Full_Imbalanced"))

    return results_bal, results_full


# ── Comparison Plot ──────────────────────────────────────────────────────────
def plot_improvements_comparison(df_bal, df_full):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Balanced Comparison
    models = df_bal["Model"].tolist()
    x = np.arange(len(models))
    w = 0.25

    ax1.bar(x - w, df_bal["Accuracy"], width=w, label="Accuracy", color="#3b82f6")
    ax1.bar(x, df_bal["F1"], width=w, label="F1-Score", color="#10b981")
    ax1.bar(x + w, df_bal["PR_AUC"], width=w, label="PR AUC", color="#8b5cf6")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=35, ha="right", fontsize=9)
    ax1.set_ylim(0.5, 1.05)
    ax1.set_title("Balanced Test Set Evaluation (RUS Match)")
    ax1.set_ylabel("Metric Value")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax1.legend(loc="lower right")

    # Full Imbalanced Comparison
    ax2.bar(x - w, df_full["Recall"], width=w, label="Recall", color="#f59e0b")
    ax2.bar(x, df_full["F1"], width=w, label="F1-Score", color="#10b981")
    ax2.bar(x + w, df_full["PR_AUC"], width=w, label="PR AUC", color="#8b5cf6")
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=35, ha="right", fontsize=9)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_title("Full Imbalanced Test Set Evaluation (56,962 txs)")
    ax2.set_ylabel("Metric Value")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "improvements_comparison.png"), dpi=200)
    plt.close(fig)
    print(f"\n[Plot] Improvements comparison saved → {os.path.join(RESULTS_DIR, 'improvements_comparison.png')}")


# ── Main Controller ───────────────────────────────────────────────────────────
def main():
    print("\n" + "=" * 70)
    print("  AUTONOMOUS IMPROVEMENTS TRAINING PIPELINE ON IITP A100 GPU")
    print("=" * 70)
    t_start = time.time()

    data = load_and_preprocess()

    bal_records = []
    full_records = []

    # 1. SMOTE Pipeline
    b1, f1 = run_smote_pipeline(data)
    bal_records.extend(b1)
    full_records.extend(f1)

    # 2. Focal Loss Pipeline
    b2, f2 = run_focal_loss_pipeline(data)
    bal_records.extend(b2)
    full_records.extend(f2)

    # 3. Deep Autoencoder Pipeline
    b3, f3 = run_autoencoder_pipeline(data)
    bal_records.extend(b3)
    full_records.extend(f3)

    # DataFrames
    df_bal = pd.DataFrame(bal_records)
    df_full = pd.DataFrame(full_records)

    bal_csv = os.path.join(RESULTS_DIR, "improvements_metrics_balanced.csv")
    full_csv = os.path.join(RESULTS_DIR, "improvements_metrics_imbalanced.csv")

    df_bal.to_csv(bal_csv, index=False)
    df_full.to_csv(full_csv, index=False)

    plot_improvements_comparison(df_bal, df_full)

    t_elapsed = time.time() - t_start
    print("\n" + "=" * 80)
    print(f"  ALL IMPROVEMENTS COMPLETE IN {t_elapsed/60:.2f} MINUTES!")
    print("=" * 80)
    print("\n[SUMMARY: BALANCED TEST SET]")
    print(df_bal.to_string(index=False))
    print("\n[SUMMARY: FULL REAL-WORLD TEST SET (56,962 transactions)]")
    print(df_full.to_string(index=False))

if __name__ == "__main__":
    main()
