"""
explain_shap.py
===============
Implements SHAP-based interpretability from Ali (2024):

  • Global feature importance  (bar plot  — replicates paper Fig. 3)
  • Beeswarm feature impact    (summary   — replicates paper Fig. 4)
  • Local explanation          (waterfall / force plot for single transactions)

Paper quote: 'SHAP was used to provide both global and local explanations,
ensuring transparent and auditable decision support.'

Paper quote: 'Global feature importance was used to identify key drivers
of fraud detection, while local explanations were used to interpret
individual flagged transactions and support investigation workflows.'
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

# ── paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(__file__)
RESULTS_DIR  = os.path.join(PROJECT_ROOT, "results")


# ── XGBoost SHAP ──────────────────────────────────────────────────────────────

def explain_xgboost(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_background: int = 200,
    max_display: int = 10,
) -> shap.Explanation:
    """
    Generate SHAP explanations for the XGBoost model.
    Uses TreeExplainer (exact, fast for tree-based models).
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("\n[SHAP] Computing SHAP values for XGBoost (TreeExplainer) …")
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer(X_test)           # returns Explanation object

    _plot_global_bar(shap_values, X_test, "XGBoost", max_display)
    _plot_beeswarm(shap_values, X_test, "XGBoost", max_display)
    _plot_local_waterfall(shap_values, X_test, y_test, "XGBoost", idx=0)
    _plot_local_force(explainer, shap_values, X_test, "XGBoost", idx=0)

    # Save mean |SHAP| table — mirrors paper Fig. 3 values
    mean_shap = pd.DataFrame({
        "feature":    X_test.columns,
        "mean_abs_shap": np.abs(shap_values.values).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    mean_shap.to_csv(os.path.join(RESULTS_DIR, "xgboost_shap_global.csv"), index=False)
    print("[SHAP] XGBoost global SHAP values saved.")
    return shap_values


def explain_dnn(
    model,
    X_train: pd.DataFrame,
    X_test:  pd.DataFrame,
    y_test:  pd.Series,
    n_background: int = 200,
    max_display: int = 10,
) -> shap.Explanation:
    """
    Generate SHAP explanations for the DNN.
    Uses DeepExplainer (gradient-based, appropriate for neural nets).
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("\n[SHAP] Computing SHAP values for DNN (DeepExplainer) …")

    # Background sample for DeepExplainer
    bg_idx  = np.random.choice(len(X_train), size=min(n_background, len(X_train)), replace=False)
    bg_data = X_train.iloc[bg_idx].values.astype(np.float32)

    # Test sample (limit to 500 for speed)
    sample_size = min(500, len(X_test))
    sample_idx  = np.random.choice(len(X_test), size=sample_size, replace=False)
    X_sample    = X_test.iloc[sample_idx].values.astype(np.float32)
    y_sample    = y_test.iloc[sample_idx]

    def predict_fn(x):
        return model.predict(x, verbose=0).flatten()
    
    bg_summary = shap.kmeans(bg_data, 10)
    explainer   = shap.KernelExplainer(predict_fn, bg_summary)
    shap_vals   = explainer.shap_values(X_sample)

    # DeepExplainer may return list; take first element for binary classification
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[0]

    explanation = shap.Explanation(
        values     = shap_vals,
        base_values= np.full(len(X_sample), explainer.expected_value
                             if not isinstance(explainer.expected_value, list)
                             else explainer.expected_value[0]),
        data       = X_sample,
        feature_names=list(X_test.columns),
    )

    _plot_global_bar(explanation, pd.DataFrame(X_sample, columns=X_test.columns), "DNN", max_display)
    _plot_beeswarm(explanation,   pd.DataFrame(X_sample, columns=X_test.columns), "DNN", max_display)
    _plot_local_waterfall(explanation, pd.DataFrame(X_sample, columns=X_test.columns), y_sample, "DNN", idx=0)

    mean_shap = pd.DataFrame({
        "feature":       X_test.columns,
        "mean_abs_shap": np.abs(shap_vals).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    mean_shap.to_csv(os.path.join(RESULTS_DIR, "dnn_shap_global.csv"), index=False)
    print("[SHAP] DNN global SHAP values saved.")
    return explanation


# ── plotting helpers ───────────────────────────────────────────────────────────

def _plot_global_bar(shap_exp, X_df, model_name, max_display):
    """
    Replicates paper Fig. 3 — SHAP Global Feature Importance bar chart.
    Shows mean(|SHAP value|) per feature.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    shap.plots.bar(shap_exp, max_display=max_display, show=False, ax=ax)
    ax.set_title(f"SHAP Global Feature Importance — {model_name}")
    fig.tight_layout()
    fname = os.path.join(RESULTS_DIR, f"{model_name.lower()}_shap_bar.png")
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f"[SHAP] Saved: {fname}")


def _plot_beeswarm(shap_exp, X_df, model_name, max_display):
    """
    Replicates paper Fig. 4 — SHAP Beeswarm Feature Impact Distribution.
    Shows how high/low feature values push the model toward fraud/non-fraud.
    """
    fig = plt.figure(figsize=(9, 6))
    shap.plots.beeswarm(shap_exp, max_display=max_display, show=False)
    ax = plt.gca()
    ax.set_title(f"SHAP Beeswarm Feature Impact — {model_name}")
    fig.tight_layout()
    fname = os.path.join(RESULTS_DIR, f"{model_name.lower()}_shap_beeswarm.png")
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f"[SHAP] Saved: {fname}")


def _plot_local_waterfall(shap_exp, X_df, y_true, model_name, idx=0):
    """
    Local explanation — waterfall plot for a single transaction.
    Paper: 'local explanations were used to interpret individual flagged transactions'.
    """
    try:
        fig = plt.figure(figsize=(9, 5))
        shap.plots.waterfall(shap_exp[idx], show=False)
        ax = plt.gca()
        true_label = "Fraud" if (list(y_true)[idx] == 1) else "Non-Fraud"
        ax.set_title(f"SHAP Local Explanation (idx={idx}, true={true_label}) — {model_name}")
        fig.tight_layout()
        fname = os.path.join(RESULTS_DIR, f"{model_name.lower()}_shap_waterfall_idx{idx}.png")
        fig.savefig(fname, dpi=150)
        plt.close(fig)
        print(f"[SHAP] Saved: {fname}")
    except Exception as e:
        print(f"[SHAP] Waterfall plot skipped: {e}")


def _plot_local_force(explainer, shap_exp, X_df, model_name, idx=0):
    """Force plot saved as HTML for interactive exploration."""
    try:
        force = shap.force_plot(
            explainer.expected_value,
            shap_exp.values[idx],
            X_df.iloc[idx],
            matplotlib=False,
        )
        fname = os.path.join(RESULTS_DIR, f"{model_name.lower()}_shap_force_idx{idx}.html")
        shap.save_html(fname, force)
        print(f"[SHAP] Saved: {fname}")
    except Exception as e:
        print(f"[SHAP] Force plot skipped: {e}")


def generate_combined_comparison(xgb_csv: str, dnn_csv: str):
    """
    Side-by-side comparison of top SHAP features from both models.
    """
    if not (os.path.exists(xgb_csv) and os.path.exists(dnn_csv)):
        return

    xgb_df = pd.read_csv(xgb_csv).head(10).set_index("feature")
    dnn_df = pd.read_csv(dnn_csv).head(10).set_index("feature")

    combined = xgb_df.join(dnn_df, lsuffix="_xgb", rsuffix="_dnn", how="outer").fillna(0)
    combined = combined.sort_values("mean_abs_shap_xgb", ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(10, 6))
    x      = np.arange(len(combined))
    width  = 0.35
    ax.barh(x - width/2, combined["mean_abs_shap_xgb"], width, label="XGBoost")
    ax.barh(x + width/2, combined["mean_abs_shap_dnn"],  width, label="DNN")
    ax.set_yticks(x)
    ax.set_yticklabels(combined.index)
    ax.set_xlabel("mean(|SHAP value|)")
    ax.set_title("SHAP Global Feature Importance — XGBoost vs DNN")
    ax.legend()
    fig.tight_layout()
    fname = os.path.join(RESULTS_DIR, "shap_comparison_xgb_vs_dnn.png")
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f"[SHAP] Comparison plot saved: {fname}")


if __name__ == "__main__":
    import sys, joblib
    sys.path.insert(0, PROJECT_ROOT)

    from preprocess import run_pipeline
    data = run_pipeline()

    # Load saved models
    import tensorflow as tf
    xgb_model = joblib.load(os.path.join(PROJECT_ROOT, "models", "xgboost_model.pkl"))
    dnn_model  = tf.keras.models.load_model(os.path.join(PROJECT_ROOT, "models", "dnn_model.keras"))

    explain_xgboost(xgb_model, data["X_test"], data["y_test"])
    explain_dnn(dnn_model, data["X_train"], data["X_test"], data["y_test"])
    generate_combined_comparison(
        os.path.join(RESULTS_DIR, "xgboost_shap_global.csv"),
        os.path.join(RESULTS_DIR, "dnn_shap_global.csv"),
    )
