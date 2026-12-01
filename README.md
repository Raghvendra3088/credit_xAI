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
