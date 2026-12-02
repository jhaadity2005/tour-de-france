# Peloton: Machine Learning & Soft Computing Course Report / Viva Guide

## 1. Overview of Soft Computing Techniques
1. **Dual Mamdani Fuzzy Inference Systems (`ml/peloton_ml/fuzzy.py` & `frontend/js/fuzzy_engine.js`)**:
   - *Stage Difficulty FIS*: 6 inputs (`distance_km`, `elevation_gain_m`, `steepest_grad`, `climbs_last_30km`, `race_fatigue`, `weather`), 13 interpretable IF-THEN rules, min-implication, max-aggregation, and Centroid/Bisector/MoM defuzzification (0–100: Easy / Moderate / Hard / Brutal).
   - *Rider Type FIS*: 5 terrain/consistency inputs, 12 IF-THEN rules producing multi-degree continuous percentages across `Climber`, `Sprinter`, `Time-Trialist`, `Puncheur`, and `All-Rounder`.
   - Verified for `< 0.001` score parity between Python and JavaScript via `tests/test_peloton_suite.py`.
2. **Dual-Head Neural Network & Baselines (`ml/peloton_ml/models.py`)**:
   - Strict chronological edition-based split (Train -> Validation -> Test -> 2026 Forward Test) with zero future leakage.
   - Predicts both **Stage Top-5** and **GC Podium** probabilities, benchmarked against GC-Rank Persistence, Logistic Regression, and XGBoost-style GBDT with per-era ROC-AUC reporting and 90% model-spread confidence intervals.
3. **Genetic Algorithm Optimizer (`ml/peloton_ml/ga.py`)**:
   - Evolves simplex-normalized Stage Difficulty weights (`distance`, `elevation`, `final_climb`, `altitude`, `fatigue`) maximizing Spearman rank correlation against observed top-10 stage time spreads and relative speeds, streamed live over SSE.
4. **K-Means++ & 6×6 Kohonen SOM (`ml/peloton_ml/clustering.py`)**:
   - Selects optimal `k` via Elbow inertia & Silhouette score, projects riders into 2D PCA, renders the SOM topological U-Matrix, and quantifies agreement between unsupervised K-Means clusters and rule-based Mamdani Fuzzy Rider Types.
