#### Credit card fraud detection 
demands frameworks
that combine high predictive accuracy with regulatory trans-
parency. This paper presents a comprehensive comparative
study of nine distinct model architectures evaluated on the
publicly available European credit card transaction dataset. The
architectures span advanced gradient-boosted tree ensembles
(XGBoost, LightGBM, CatBoost), recurrent networks (LSTM,
BiLSTM), a feed-forward Deep Neural Network (DNN), Tabular
Transformer, Tabular ResNet, and TabNet, covering the full
spectrum of modern supervised learning for tabular data.

All
models are trained on a preprocessed, Random Under-Sampled
(RUS) balanced dataset augmented with an Isolation Forest
anomaly score, with hyperparameters tuned via Optuna [1]
over 50 trials. Explainability is unified across model families
using SHAP TreeExplainer [2], Integrated Gradients (IG) [3],
and LIME [4]. To overcome the RUS data bottleneck that
constrains deep architectures, we further evaluate three scaling
paradigms: SMOTE oversampling [5], Binary Focal Loss [6],
and unsupervised Deep Autoencoder anomaly detection. 
This document summarizes the complete implementation of the state-of-the-art framework for credit card fraud detection using Machine Learning, Deep Learning, and Explainable AI (xAI). 

We have successfully trained, tuned, and extracted interpretations for **9 distinct architectures**, combining traditional baselines with advanced tabular methodologies.

---

## 1. Experimental Results & Performance Comparison

The following table demonstrates the comparative metrics calculated across all 9 models evaluated in the environment (`batch_size=8` for DL architectures, exact metrics derived from the held-out test split of 197 samples: 98 fraud, 99 non-fraud).

| Model | Accuracy | Precision | Recall | F1-Score | ROC AUC | PR AUC | MCC |
|-------|----------|-----------|--------|----------|---------|--------|-----|
| **LightGBM** | **0.9645** | 0.9789 | 0.9490 | **0.9637** | **0.9927** | **0.9936** | **0.9294** |
| **XGBoost** | **0.9645** | 0.9691 | **0.9592** | **0.9641** | 0.9872 | 0.9906 | 0.9290 |
| **CatBoost** | 0.9594 | 0.9688 | 0.9490 | 0.9588 | 0.9900 | 0.9921 | 0.9189 |
| **DNN** | **0.9645** | **0.9892** | 0.9388 | 0.9634 | 0.9903 | 0.9917 | 0.9301 |
| **BiLSTM** | 0.9543 | 0.9684 | 0.9388 | 0.9534 | 0.9913 | 0.9921 | 0.9090 |
| **LSTM** | 0.9492 | 0.9400 | **0.9592** | 0.9495 | 0.9826 | 0.9875 | 0.8987 |
| **Tabular ResNet**| 0.9492 | 0.9583 | 0.9388 | 0.9485 | 0.9772 | 0.9741 | 0.8986 |
| **Transformer** | 0.9289 | 0.9884 | 0.8673 | 0.9239 | 0.9679 | 0.9724 | 0.8642 |
| **TabNet** | 0.7970 | 0.9677 | 0.6122 | 0.7500 | 0.9219 | 0.9327 | 0.6374 |

