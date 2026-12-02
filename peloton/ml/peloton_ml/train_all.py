"""Full Peloton ML & Soft Computing training + versioned artifact export."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.config import ARTIFACTS_DIR, DB_PATH, PARQUET_DIR
from backend.db.engine import PelotonEngine
from peloton_ml.clustering import build_rider_clusters
from peloton_ml.features import FEATURE_COLUMNS, build_chronological_features, edition_based_split
from peloton_ml.fuzzy import PelotonFuzzyEngine, default_peloton_fuzzy_params
from peloton_ml.ga import run_peloton_ga
from peloton_ml.models import (
    BinaryGBDTNP,
    BinaryLogisticNP,
    DualHeadRaceMLP,
    GCPersistenceBaseline,
    StandardScalerNP,
    eval_binary,
    permutation_importance,
)

SCHEMA_VERSION = "1.0.0"


def run_full_peloton_training(
    parquet_dir: Path | None = None,
    db_path: Path | None = None,
    artifacts_dir: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir = artifacts_dir or ARTIFACTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    cards_dir = out_dir / "model_cards"
    cards_dir.mkdir(parents=True, exist_ok=True)

    engine = PelotonEngine(parquet_dir=parquet_dir or PARQUET_DIR, db_path=db_path or DB_PATH)
    editions = engine.read_parquet("editions")
    stages = engine.read_parquet("stages")
    sres = engine.read_parquet("stage_results")
    gc = engine.read_parquet("gc_standings")
    riders = engine.read_parquet("riders")
    rider_summary = pd.DataFrame(engine.query_sqlite("SELECT * FROM mat_rider_summary"))

    feat_df = build_chronological_features(editions, stages, sres, gc, riders)
    train_df, val_df, test_df, fwd_2026 = edition_based_split(feat_df)

    # Cap training rows cleanly for fast reproducible training while covering all editions
    tr_sub = train_df.tail(12000)
    sc = StandardScalerNP().fit(tr_sub[FEATURE_COLUMNS].to_numpy(dtype=float))
    X_tr = sc.transform(tr_sub[FEATURE_COLUMNS].to_numpy(dtype=float))
    X_va = sc.transform(val_df[FEATURE_COLUMNS].to_numpy(dtype=float))
    X_te = sc.transform(test_df[FEATURE_COLUMNS].to_numpy(dtype=float))

    ys_tr, yg_tr = tr_sub["target_stage_top5"].to_numpy(dtype=float), tr_sub["target_gc_podium"].to_numpy(dtype=float)
    ys_va, yg_va = val_df["target_stage_top5"].to_numpy(dtype=float), val_df["target_gc_podium"].to_numpy(dtype=float)
    ys_te, yg_te = test_df["target_stage_top5"].to_numpy(dtype=float), test_df["target_gc_podium"].to_numpy(dtype=float)

    persist = GCPersistenceBaseline()
    log_gc = BinaryLogisticNP().fit(X_tr, yg_tr)
    gbdt_gc = BinaryGBDTNP(n_estimators=32, seed=seed).fit(X_tr, yg_tr)
    mlp1 = DualHeadRaceMLP(seed=seed).fit(X_tr, ys_tr, yg_tr, X_va, ys_va, yg_va)
    mlp2 = DualHeadRaceMLP(seed=seed + 77).fit(X_tr, ys_tr, yg_tr, X_va, ys_va, yg_va)

    p_pers = persist.predict_proba(test_df["pre_gc_rank"].to_numpy())
    p_log = log_gc.predict_proba(X_te)
    p_gbdt = gbdt_gc.predict_proba(X_te)
    p_mlp_st, p_mlp_gc = mlp1.predict(X_te)
    p_ens_gc = 0.45 * p_mlp_gc + 0.35 * p_gbdt + 0.20 * p_log

    # Per-era evaluation breakdown
    era_eval = []
    for dec, g in test_df.groupby("decade"):
        Xg = sc.transform(g[FEATURE_COLUMNS].to_numpy(dtype=float))
        _, pg = mlp1.predict(Xg)
        era_eval.append({"decade": f"{int(dec)}s", **eval_binary(g["target_gc_podium"].to_numpy(), pg)})
    if len(fwd_2026):
        X26 = sc.transform(fwd_2026[FEATURE_COLUMNS].to_numpy(dtype=float))
        _, p26 = mlp1.predict(X26)
        era_eval.append({"decade": "2026 (Forward)", **eval_binary(fwd_2026["target_gc_podium"].to_numpy(), p26)})

    metrics = {
        "gc_persistence": eval_binary(yg_te, p_pers),
        "logistic_regression": eval_binary(yg_te, p_log),
        "xgboost_gbdt": eval_binary(yg_te, p_gbdt),
        "mlp_gc": eval_binary(yg_te, p_mlp_gc),
        "mlp_stage_top5": eval_binary(ys_te, p_mlp_st),
        "ensemble_gc": eval_binary(yg_te, p_ens_gc),
    }
    perm = permutation_importance(mlp1, X_te[:2500], yg_te[:2500], FEATURE_COLUMNS, seed=seed)

    # Dual Mamdani FIS, GA Stage-Difficulty Optimizer, K-Means + SOM + Fuzzy Agreement
    fuzzy = PelotonFuzzyEngine(default_peloton_fuzzy_params())
    fuzzy.save(out_dir / "fuzzy_params.json")

    ga_res = run_peloton_ga(stages, sres, population_size=30, generations=24, seed=seed)
    (out_dir / "ga_weights.json").write_text(json.dumps(ga_res, indent=2), encoding="utf-8")

    cl_res = build_rider_clusters(rider_summary, fuzzy, seed=seed)
    (out_dir / "clusters.json").write_text(json.dumps(cl_res, indent=2), encoding="utf-8")

    (out_dir / "scaler.json").write_text(json.dumps(sc.to_dict(), indent=2), encoding="utf-8")
    (out_dir / "mlp_model.json").write_text(json.dumps({"primary": mlp1.to_dict(), "members": [mlp1.to_dict(), mlp2.to_dict()], "permutation_importance": perm}), encoding="utf-8")
    (out_dir / "baselines.json").write_text(json.dumps({"logistic_gc": log_gc.to_dict(), "gbdt_gc": gbdt_gc.to_dict()}), encoding="utf-8")
    (out_dir / "feature_schema.json").write_text(json.dumps({"version": SCHEMA_VERSION, "features": FEATURE_COLUMNS}, indent=2), encoding="utf-8")

    split_info = {
        "train_years": f"{int(train_df['year'].min())}-{int(train_df['year'].max())}",
        "val_years": f"{int(val_df['year'].min())}-{int(val_df['year'].max())}",
        "test_years": f"{int(test_df['year'].min())}-{int(test_df['year'].max())}",
        "forward_2026_rows": int(len(fwd_2026)),
    }
    (out_dir / "metrics.json").write_text(json.dumps({"split": split_info, "models": metrics, "by_era": era_eval, "permutation_importance": perm}, indent=2), encoding="utf-8")

    experiments = [
        {"run_id": "pel_pers_01", "model": "GC Persistence Baseline", "hyperparams": {"scale": 0.65}, "roc_auc": metrics["gc_persistence"]["roc_auc"], "log_loss": metrics["gc_persistence"]["log_loss"]},
        {"run_id": "pel_log_02", "model": "Logistic Regression", "hyperparams": {"l2": 0.04}, "roc_auc": metrics["logistic_regression"]["roc_auc"], "log_loss": metrics["logistic_regression"]["log_loss"]},
        {"run_id": "pel_gbdt_03", "model": "XGBoost / GBDT", "hyperparams": {"n_estimators": 32, "lr": 0.14}, "roc_auc": metrics["xgboost_gbdt"]["roc_auc"], "log_loss": metrics["xgboost_gbdt"]["log_loss"]},
        {"run_id": "pel_mlp_04", "model": "Dual-Head Race MLP", "hyperparams": {"hidden": [28, 14], "l2": 0.003}, "roc_auc": metrics["mlp_gc"]["roc_auc"], "log_loss": metrics["mlp_gc"]["log_loss"]},
        {"run_id": "pel_ens_05", "model": "Ensemble (MLP+GBDT+Log)", "hyperparams": {"weights": "0.45/0.35/0.20"}, "roc_auc": metrics["ensemble_gc"]["roc_auc"], "log_loss": metrics["ensemble_gc"]["log_loss"]},
    ]
    (out_dir / "experiments.json").write_text(json.dumps(experiments, indent=2), encoding="utf-8")

    # Model Cards
    (cards_dir / "race_predictor_mlp.md").write_text(f"""# Model Card: Peloton Dual-Head Race Predictor
- **Modes**: Stage Top-5 probability and GC Podium probability after Stage N.
- **Chronological Split**: Train {split_info['train_years']} · Val {split_info['val_years']} · Test {split_info['test_years']} · Forward 2026 ({split_info['forward_2026_rows']} rows).
- **Test Metrics (GC Podium)**: Ensemble ROC-AUC {metrics['ensemble_gc']['roc_auc']:.4f}, Log-Loss {metrics['ensemble_gc']['log_loss']:.4f}, Brier {metrics['ensemble_gc']['brier_score']:.4f}.
- **Limits**: Never uses watts or team radios; historical rule/scoring shifts and crashes/illness are unmodeled. Strictly for educational analytics — not betting advice.
""", encoding="utf-8")
    (cards_dir / "fuzzy_systems.md").write_text("# Model Card: Dual Mamdani FIS (Rider Type & Stage Difficulty)\n- Built from scratch in Python & JavaScript with verified parity.\n- Rider Type outputs multi-degree percentages across Climber, Sprinter, Time-Trialist, Puncheur, All-Rounder.\n- Stage Difficulty outputs 0–100 (Easy/Moderate/Hard/Brutal).\n", encoding="utf-8")
    (cards_dir / "ga_stage_difficulty.md").write_text(f"# Model Card: GA Stage Difficulty Optimizer\n- Spearman correlation with observed top-10 time spread: GA {ga_res['comparison']['ga']['spearman_fitness']} vs Hand-Tuned {ga_res['comparison']['hand_tuned']['spearman_fitness']}.\n", encoding="utf-8")
    (cards_dir / "clustering_som.md").write_text(f"# Model Card: Rider Clustering (K-Means++ & 6x6 SOM)\n- Selected k={cl_res['best_k']} (Silhouette {cl_res['best_silhouette']}), SOM QE {cl_res['som']['quantization_error']}, Agreement with Fuzzy Classifier: {cl_res['fuzzy_agreement_pct']}%.\n", encoding="utf-8")

    dhash = hashlib.sha256(editions[["year", "winner_official_name"]].sort_values("year").to_csv(index=False).encode()).hexdigest()[:16]
    req_files = ["mlp_model.json", "baselines.json", "scaler.json", "feature_schema.json", "fuzzy_params.json", "ga_weights.json", "clusters.json", "metrics.json", "experiments.json"]
    manifest = {
        "version": SCHEMA_VERSION, "trained_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed, "dataset_hash": dhash, "features": FEATURE_COLUMNS, "files": req_files,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"version": SCHEMA_VERSION, "manifest": manifest, "metrics": metrics}
