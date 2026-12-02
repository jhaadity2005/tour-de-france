"""Rider-type clustering (K-Means++, PCA, 6x6 Kohonen SOM U-matrix) + Fuzzy Agreement Matrix."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from peloton_ml.fuzzy import PelotonFuzzyEngine

CLUSTER_FEATURES = [
    "mountain_strength", "tt_strength", "sprint_strength",
    "puncheur_strength", "consistency", "attack_rate", "years_active",
]


def _std(X: np.ndarray) -> np.ndarray:
    m = np.nanmean(X, axis=0)
    s = np.where(np.nanstd(X, axis=0) < 1e-8, 1.0, np.nanstd(X, axis=0))
    return (np.where(np.isnan(X), m, X) - m) / s


def kmeans_pp(X: np.ndarray, k: int, seed: int = 42, max_iter: int = 80) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    n = len(X)
    c = np.empty((k, X.shape[1]), dtype=float)
    c[0] = X[rng.integers(0, n)]
    for i in range(1, k):
        d2 = np.min(np.sum((X[:, None, :] - c[None, :i, :]) ** 2, axis=2), axis=1)
        c[i] = X[rng.choice(n, p=d2 / max(float(np.sum(d2)), 1e-12))]
    lbl = np.zeros(n, dtype=int)
    for _ in range(max_iter):
        nl = np.argmin(np.sum((X[:, None, :] - c[None, :, :]) ** 2, axis=2), axis=1)
        if np.array_equal(nl, lbl):
            break
        lbl = nl
        for j in range(k):
            m = lbl == j
            if np.any(m):
                c[j] = X[m].mean(axis=0)
    return lbl, c, float(np.sum((X - c[lbl]) ** 2))


def silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    uniq = np.unique(labels)
    if len(uniq) < 2:
        return 0.0
    d = np.sqrt(np.maximum(0.0, np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2)))
    vals = []
    for i in range(len(X)):
        same = labels == labels[i]
        same[i] = False
        a = float(np.mean(d[i, same])) if np.any(same) else 0.0
        b = min(float(np.mean(d[i, labels == oc])) for oc in uniq if oc != labels[i])
        vals.append((b - a) / max(a, b, 1e-12))
    return float(np.mean(vals))


def pca_2d(X: np.ndarray) -> tuple[np.ndarray, list[float]]:
    Xc = X - X.mean(axis=0)
    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    var = (s ** 2) / max(1, len(X) - 1)
    tot = float(np.sum(var)) or 1.0
    return Xc @ vt[:2].T, [round(float(var[0] / tot), 4), round(float(var[1] / tot), 4)]


def train_som(X: np.ndarray, rows: int = 6, cols: int = 6, seed: int = 42, epochs: int = 45) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 0.5, size=(rows, cols, X.shape[1]))
    g = np.stack(np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij"), axis=-1)
    tot_steps = max(1, epochs * len(X))
    step = 0
    for _ in range(epochs):
        for idx in rng.permutation(len(X)):
            x = X[idx]
            r, c = np.unravel_index(int(np.argmin(np.sum((w - x) ** 2, axis=2))), (rows, cols))
            prog = step / tot_steps
            lr = 0.45 * np.exp(-2.5 * prog)
            sig = max(0.6, 3.0 * np.exp(-2.5 * prog))
            h = np.exp(-((g[:, :, 0] - r) ** 2 + (g[:, :, 1] - c) ** 2) / (2.0 * sig * sig))[:, :, None]
            w += lr * h * (x - w)
            step += 1

    u_mat = np.zeros((rows, cols))
    for r in range(rows):
        for c in range(cols):
            neigh = [float(np.linalg.norm(w[r, c] - w[r + dr, c + dc])) for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)) if 0 <= r + dr < rows and 0 <= c + dc < cols]
            u_mat[r, c] = float(np.mean(neigh))

    qe = [float(np.min(np.linalg.norm(w - x, axis=2))) for x in X]
    return {"rows": rows, "cols": cols, "u_matrix": [[round(float(v), 4) for v in row] for row in u_mat], "quantization_error": round(float(np.mean(qe)), 4)}


def build_rider_clusters(rider_summary_df: pd.DataFrame, fuzzy_engine: PelotonFuzzyEngine, seed: int = 42) -> dict[str, Any]:
    df = rider_summary_df[rider_summary_df["tours_started"] >= 1].copy().reset_index(drop=True)
    X = _std(df[CLUSTER_FEATURES].to_numpy(dtype=float))

    k_evals, best_k, best_sil, best_lbls = [], 4, -1.0, None
    for k in range(2, min(7, len(df))):
        lbl, _, inertia = kmeans_pp(X, k, seed=seed)
        sil = silhouette(X, lbl)
        k_evals.append({"k": k, "inertia": round(inertia, 2), "silhouette": round(sil, 4)})
        if k >= 3 and sil > best_sil:
            best_sil, best_k, best_lbls = sil, k, lbl

    # Name clusters from dominant trait
    df["cluster_id"] = best_lbls
    overall = df[CLUSTER_FEATURES].mean()
    c_names: dict[int, str] = {}
    used: set[str] = set()
    for cid, g in df.groupby("cluster_id"):
        m = g[CLUSTER_FEATURES].mean()
        cands = [
            ((m["mountain_strength"] - overall["mountain_strength"]), "Climber"),
            ((m["sprint_strength"] - overall["sprint_strength"]), "Sprinter"),
            ((m["tt_strength"] - overall["tt_strength"]), "Time-Trialist"),
            ((m["puncheur_strength"] - overall["puncheur_strength"]), "Puncheur"),
            ((m["consistency"] - overall["consistency"]) + 0.5 * (m["mountain_strength"] - overall["mountain_strength"]), "All-Rounder"),
        ]
        cands.sort(key=lambda x: -x[0])
        chosen = next((nm for _, nm in cands if nm not in used), f"Cluster {int(cid) + 1}")
        used.add(chosen)
        c_names[int(cid)] = chosen

    pca_xy, exp_var = pca_2d(X)
    som_res = train_som(X, 6, 6, seed=seed)

    # Compare K-Means labels against Fuzzy Rider Type classifier
    points = []
    agree_cnt = 0
    fuzzy_types = ["Climber", "Sprinter", "Time-Trialist", "Puncheur", "All-Rounder"]
    agreement_matrix = {cn: {ft: 0 for ft in fuzzy_types} for cn in c_names.values()}

    for i, r in enumerate(df.itertuples(index=False)):
        km_name = c_names[int(best_lbls[i])]
        fz = fuzzy_engine.evaluate_rider_type({
            "mountain": float(r.mountain_strength), "tt": float(r.tt_strength),
            "sprint": float(r.sprint_strength), "puncheur": float(r.puncheur_strength),
            "consistency": float(r.consistency),
        })
        fz_name = fz["primary_type"]
        if km_name == fz_name:
            agree_cnt += 1
        agreement_matrix[km_name][fz_name] = agreement_matrix[km_name].get(fz_name, 0) + 1
        points.append({
            "rider_id": r.rider_id, "name": r.name, "nationality": r.nationality,
            "first_year": int(r.first_year), "last_year": int(r.last_year),
            "cluster_id": int(best_lbls[i]), "cluster_name": km_name, "fuzzy_type": fz_name,
            "pca_x": round(float(pca_xy[i, 0]), 4), "pca_y": round(float(pca_xy[i, 1]), 4),
            "mountain_strength": float(r.mountain_strength), "tt_strength": float(r.tt_strength),
            "sprint_strength": float(r.sprint_strength), "puncheur_strength": float(r.puncheur_strength),
            "consistency": float(r.consistency), "stage_wins": int(r.stage_wins),
        })

    profiles = []
    for cid, g in df.groupby("cluster_id"):
        profiles.append({
            "cluster_id": int(cid), "name": c_names[int(cid)], "count": int(len(g)),
            "avg_mountain": round(float(g["mountain_strength"].mean()), 1),
            "avg_tt": round(float(g["tt_strength"].mean()), 1),
            "avg_sprint": round(float(g["sprint_strength"].mean()), 1),
            "avg_puncheur": round(float(g["puncheur_strength"].mean()), 1),
        })

    return {
        "best_k": best_k,
        "best_silhouette": round(best_sil, 4),
        "k_selection": k_evals,
        "pca_explained_variance": exp_var,
        "clusters": profiles,
        "points": points,
        "som": som_res,
        "fuzzy_agreement_pct": round((agree_cnt / max(1, len(df))) * 100.0, 1),
        "fuzzy_agreement_matrix": agreement_matrix,
    }
