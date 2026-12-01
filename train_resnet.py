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
    matthews_corrcoef
)

SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

PROJECT_ROOT = os.path.dirname(__file__)
MODEL_PATH   = os.path.join(PROJECT_ROOT, "models", "resnet_model.keras")
RESULTS_DIR  = os.path.join(PROJECT_ROOT, "results")

def build_resnet(input_dim: int, d_main: int = 128, d_hidden: int = 256, n_blocks: int = 2, dropout_rate: float = 0.3) -> Model:
    inp = tf.keras.Input(shape=(input_dim,), name="input")
    
    # Initial projection
    x = layers.Dense(d_main)(inp)
    x = layers.BatchNormalization()(x)
    
    # ResNet Blocks
    for _ in range(n_blocks):
        # Hidden transformation
        z = layers.Dense(d_hidden)(x)
        z = layers.BatchNormalization()(z)
        z = layers.ReLU()(z)
        z = layers.Dropout(dropout_rate)(z)
        
        # Projection back to d_main
        z = layers.Dense(d_main)(z)
        z = layers.BatchNormalization()(z)
        
        # Skip connection
        x = layers.Add()([x, z])
        x = layers.ReLU()(x)
        
    x = layers.Dense(64, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate / 2)(x)
    
    out = layers.Dense(1, activation="sigmoid", name="output")(x)
    return Model(inputs=inp, outputs=out, name="fraud_resnet")

def train_resnet(X_train, y_train, X_test, y_test, epochs=50, batch_size=8, learning_rate=1e-3):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(os.path.join(PROJECT_ROOT, "models"), exist_ok=True)
    
    model = build_resnet(X_train.shape[1])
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
    print("  Tabular ResNet — Training")
    print("=" * 60)
    
    model.fit(
        X_train.values, y_train.values,
        validation_split=0.20,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=cbs,
        verbose=1,
    )
    
    y_prob = model.predict(X_test.values, verbose=0).flatten()
    y_pred = (y_prob >= 0.5).astype(int)
    
    metrics = {
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "ROC_AUC": roc_auc_score(y_test, y_prob),
        "PR_AUC": average_precision_score(y_test, y_prob),
        "MCC": matthews_corrcoef(y_test, y_pred)
    }
    
    print(f"\n  ResNet Test Metrics: {metrics}")
    pd.DataFrame([metrics]).to_csv(os.path.join(RESULTS_DIR, "resnet_metrics.csv"), index=False)
    return model

if __name__ == "__main__":
    import sys
    sys.path.insert(0, PROJECT_ROOT)
    from preprocess import run_pipeline
    data = run_pipeline()
    train_resnet(data["X_train"], data["y_train"], data["X_test"], data["y_test"])
