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

SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

PROJECT_ROOT = os.path.dirname(__file__)
MODEL_PATH   = os.path.join(PROJECT_ROOT, "models", "transformer_model.keras")
HIST_PATH    = os.path.join(PROJECT_ROOT, "models", "transformer_history.json")
RESULTS_DIR  = os.path.join(PROJECT_ROOT, "results")

def build_transformer(input_dim: int, d_model: int = 64, num_heads: int = 4, ff_dim: int = 64, l2_lambda: float = 1e-4, dropout_rate: float = 0.3) -> Model:
    inp = tf.keras.Input(shape=(input_dim,), name="input")
    
    # Feature Tokenization: project each scalar feature to d_model space
    # Reshape to (batch, num_features, 1)
    x = layers.Reshape((input_dim, 1))(inp)
    x = layers.Dense(d_model, kernel_regularizer=regularizers.l2(l2_lambda))(x)
    
    # Feature Position Embedding
    positions = tf.range(start=0, limit=input_dim, delta=1)
    pos_emb = layers.Embedding(input_dim=input_dim, output_dim=d_model)(positions)
    x = x + pos_emb
    
    # Transformer Blocks
    for i in range(2):
        attn_out, attn_scores = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model, name=f"mha_{i}")(x, x, return_attention_scores=True)
        attn_out = layers.Dropout(dropout_rate)(attn_out)
        x = layers.LayerNormalization(epsilon=1e-6)(x + attn_out)
        
        ffn_out = layers.Dense(ff_dim, activation="relu", kernel_regularizer=regularizers.l2(l2_lambda))(x)
        ffn_out = layers.Dense(d_model, kernel_regularizer=regularizers.l2(l2_lambda))(ffn_out)
        ffn_out = layers.Dropout(dropout_rate)(ffn_out)
        x = layers.LayerNormalization(epsilon=1e-6)(x + ffn_out)
        
    # Global average pooling over features
    x = layers.GlobalAveragePooling1D()(x)
    
    x = layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(l2_lambda))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate / 2)(x)
    
    out = layers.Dense(1, activation="sigmoid", name="output")(x)
    return Model(inputs=inp, outputs=out, name="fraud_transformer")

def train_transformer(X_train, y_train, X_test, y_test, epochs=50, batch_size=8, learning_rate=1e-3):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(os.path.join(PROJECT_ROOT, "models"), exist_ok=True)
    
    model = build_transformer(X_train.shape[1])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.AUC(curve="PR", name="pr_auc"),
            tf.keras.metrics.AUC(curve="ROC", name="roc_auc"),
            "accuracy",
        ],
    )
    
    cbs = [
        callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=10, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_pr_auc", mode="max", factor=0.5, patience=5, min_lr=1e-6, verbose=1),
        callbacks.ModelCheckpoint(MODEL_PATH, monitor="val_pr_auc", mode="max", save_best_only=True, verbose=0),
    ]
    
    print("\n" + "=" * 60)
    print("  Transformer — Training")
    print(f"  Epochs: {epochs}  |  Batch: {batch_size}")
    print("=" * 60)
    
    history = model.fit(
        X_train.values, y_train.values,
        validation_split=0.20,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=cbs,
        verbose=1,
    )
    
    y_prob = model.predict(X_test.values, verbose=0).flatten()
    y_pred = (y_prob >= 0.5).astype(int)
    
    p = precision_score(y_test, y_pred)
    r = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)
    pr = average_precision_score(y_test, y_prob)
    mcc = matthews_corrcoef(y_test, y_pred)
    
    metrics = {"Precision": p, "Recall": r, "F1": f1, "ROC_AUC": roc, "PR_AUC": pr, "MCC": mcc}
    print(f"\n  Transformer Test Metrics: {metrics}")
    
    pd.DataFrame([metrics]).to_csv(os.path.join(RESULTS_DIR, "transformer_metrics.csv"), index=False)
    return {"model": model, "metrics": metrics}

if __name__ == "__main__":
    import sys
    sys.path.insert(0, PROJECT_ROOT)
    from preprocess import run_pipeline
    data = run_pipeline()
    train_transformer(data["X_train"], data["y_train"], data["X_test"], data["y_test"])
