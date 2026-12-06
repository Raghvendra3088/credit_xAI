import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import shap
import lime
import lime.lime_tabular
import tensorflow as tf
from tensorflow.keras.models import load_model
from catboost import CatBoostClassifier
from pytorch_tabnet.tab_model import TabNetClassifier
from alibi.explainers import IntegratedGradients

PROJECT_ROOT = os.path.dirname(__file__)
RESULTS_DIR  = os.path.join(PROJECT_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

def explain_tree_model(model, X_train, X_test, model_name):
    print(f"\n[SHAP] Explaining {model_name}...")
    try:
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer(X_test)
        
        if len(shap_vals.shape) == 3:
            shap_vals = shap_vals[:, :, 1]
            
        fig, ax = plt.subplots(figsize=(8, 5))
        shap.plots.bar(shap_vals, show=False)
        plt.title(f"{model_name} SHAP Feature Importance")
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, f"{model_name.lower()}_shap_bar.png"), dpi=150)
        plt.close(fig)
        
        fig, ax = plt.subplots(figsize=(8, 5))
        shap.plots.beeswarm(shap_vals, show=False)
        plt.title(f"{model_name} SHAP Beeswarm")
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, f"{model_name.lower()}_shap_beeswarm.png"), dpi=150)
        plt.close(fig)
        
        fig, ax = plt.subplots(figsize=(8, 5))
        shap.plots.waterfall(shap_vals[0], show=False)
        plt.title(f"{model_name} SHAP Waterfall (idx=0)")
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, f"{model_name.lower()}_shap_waterfall_idx0.png"), dpi=150)
        plt.close(fig)
        
    except Exception as e:
        print(f"Error explaining {model_name}: {e}")

def explain_dl_model(model, X_train, X_test, feature_names, model_name, is_tf=True):
    print(f"\n[LIME & IG] Explaining {model_name}...")
    try:
        explainer = lime.lime_tabular.LimeTabularExplainer(
            X_train.values,
            feature_names=feature_names,
            class_names=["Non-Fraud", "Fraud"],
            mode="classification",
        )
        
        def predict_fn(x):
            if is_tf:
                preds = model.predict(x, verbose=0).flatten()
            else:
                preds = model.predict_proba(x)[:, 1]
            return np.vstack([1 - preds, preds]).T
            
        exp = explainer.explain_instance(X_test.values[0], predict_fn, num_features=10)
        fig = exp.as_pyplot_figure()
        fig.set_size_inches(8, 5)
        plt.title(f"LIME Local Explanation (Idx=0) — {model_name}")
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, f"{model_name.lower()}_lime_idx0.png"), dpi=150)
        plt.close(fig)
        
        if is_tf:
            ig = IntegratedGradients(model, n_steps=50, method="gausslegendre")
            X_sample = X_test.values[:100]
            explanation = ig.explain(X_sample, target=np.zeros(len(X_sample), dtype=int))
            attrs = explanation.attributions[0]
            
            mean_abs_ig = np.abs(attrs).mean(axis=0)
            idx = np.argsort(mean_abs_ig)[::-1][:15]
            
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.barh([feature_names[i] for i in idx[::-1]], mean_abs_ig[idx[::-1]], color="mediumpurple")
            ax.set_xlabel("Mean Absolute IG")
            ax.set_title(f"Integrated Gradients Feature Importance — {model_name}")
            fig.tight_layout()
            fig.savefig(os.path.join(RESULTS_DIR, f"{model_name.lower()}_ig_bar.png"), dpi=150)
            plt.close(fig)
            
    except Exception as e:
        print(f"Error explaining {model_name}: {e}")

if __name__ == "__main__":
    import sys
    sys.path.insert(0, PROJECT_ROOT)
    from preprocess import run_pipeline
    data = run_pipeline()
    X_train, X_test, y_train, y_test = data["X_train"], data["X_test"], data["y_train"], data["y_test"]
    
    # Load ML Models
    try:
        lgbm_model = joblib.load(os.path.join(PROJECT_ROOT, "models", "lightgbm_model.pkl"))
        explain_tree_model(lgbm_model, X_train, X_test, "LightGBM")
    except Exception as e: print("LightGBM missing", e)
    
    try:
        cb_model = CatBoostClassifier()
        cb_model.load_model(os.path.join(PROJECT_ROOT, "models", "catboost_model.cbm"))
        explain_tree_model(cb_model, X_train, X_test, "CatBoost")
    except Exception as e: print("CatBoost missing", e)
    
    # Load DL Models
    try:
        resnet = load_model(os.path.join(PROJECT_ROOT, "models", "resnet_model.keras"))
        explain_dl_model(resnet, X_train, X_test, data["feature_names"], "ResNet", is_tf=True)
    except Exception as e: print("ResNet missing", e)
    
    try:
        tabnet = TabNetClassifier()
        tabnet.load_model(os.path.join(PROJECT_ROOT, "models", "tabnet_model.zip"))
        explain_dl_model(tabnet, X_train, X_test, data["feature_names"], "TabNet", is_tf=False)
    except Exception as e: print("TabNet missing", e)
