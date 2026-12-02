"""Race prediction models: Dual-head MLP (Stage Top-5 + GC Podium), Logistic, Random Forest, GBDT, and GC-Persistence baseline."""
from __future__ import annotations

from typing import Any

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


class StandardScalerNP:
    def __init__(self, mean: list[float] | None = None, std: list[float] | None = None):
        self.mean = np.asarray(mean, dtype=float) if mean is not None else None
        self.std = np.asarray(std, dtype=float) if std is not None else None

    def fit(self, X: np.ndarray) -> "StandardScalerNP":
        self.mean = np.nanmean(X, axis=0)
        self.std = np.where(np.nanstd(X, axis=0) < 1e-8, 1.0, np.nanstd(X, axis=0))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean is not None and self.std is not None
        return (np.where(np.isnan(X), self.mean, X) - self.mean) / self.std

    def to_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StandardScalerNP":
        return cls(d["mean"], d["std"])


def binary_log_loss(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p, 1e-7, 1.0 - 1e-7)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def binary_roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    pos, neg = int(np.sum(y == 1)), int(np.sum(y == 0))
    if pos == 0 or neg == 0:
        return 0.5
    order = np.argsort(p)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(p) + 1)
    return float((np.sum(ranks[y == 1]) - pos * (pos + 1) / 2.0) / (pos * neg))


def eval_binary(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    pred = (p >= 0.5).astype(int)
    cm = [[int(np.sum((y == 0) & (pred == 0))), int(np.sum((y == 0) & (pred == 1)))],
          [int(np.sum((y == 1) & (pred == 0))), int(np.sum((y == 1) & (pred == 1)))]]
    bins = np.linspace(0.0, 1.0, 9)
    cal = []
    for i in range(8):
        m = (p >= bins[i]) & (p < bins[i + 1] if i < 7 else p <= bins[i + 1])
        if np.any(m):
            cal.append({"mean_pred": round(float(np.mean(p[m])), 4), "observed": round(float(np.mean(y[m])), 4), "count": int(np.sum(m))})
    return {
        "accuracy": round(float(np.mean(pred == y)), 4),
        "log_loss": round(binary_log_loss(y, p), 4),
        "brier_score": round(float(np.mean((p - y) ** 2)), 4),
        "roc_auc": round(binary_roc_auc(y, p), 4),
        "confusion_matrix": cm,
        "calibration": cal,
    }


class GCPersistenceBaseline:
    """Naive baseline: predicts podium/top-5 probability purely from current pre-stage GC rank."""

    def predict_proba(self, pre_gc_rank: np.ndarray) -> np.ndarray:
        return _sigmoid((5.5 - np.asarray(pre_gc_rank, dtype=float)) * 0.65)


class BinaryLogisticNP:
    def __init__(self, l2: float = 0.04, lr: float = 0.15, epochs: int = 240):
        self.l2, self.lr, self.epochs = l2, lr, epochs
        self.w: np.ndarray | None = None
        self.b: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BinaryLogisticNP":
        self.w = np.zeros(X.shape[1])
        self.b = 0.0
        n = len(X)
        for _ in range(self.epochs):
            p = _sigmoid(X @ self.w + self.b)
            diff = (p - y) / n
            self.w -= self.lr * (X.T @ diff + self.l2 * self.w)
            self.b -= self.lr * float(np.sum(diff))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _sigmoid(X @ self.w + self.b)

    def to_dict(self) -> dict[str, Any]:
        return {"w": self.w.tolist(), "b": self.b}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BinaryLogisticNP":
        m = cls()
        m.w = np.asarray(d["w"], dtype=float)
        m.b = float(d["b"])
        return m


class BinaryGBDTNP:
    """XGBoost-style L2-regularized gradient boosted decision stumps."""

    def __init__(self, n_estimators: int = 35, lr: float = 0.14, reg_lambda: float = 2.5, seed: int = 42):
        self.n_estimators, self.lr, self.reg_lambda, self.seed = n_estimators, lr, reg_lambda, seed
        self.init_logit = 0.0
        self.stumps: list[dict[str, Any]] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BinaryGBDTNP":
        rng = np.random.default_rng(self.seed)
        p0 = float(np.clip(np.mean(y), 0.02, 0.98))
        self.init_logit = float(np.log(p0 / (1.0 - p0)))
        F = np.full(len(X), self.init_logit)
        self.stumps = []
        d = X.shape[1]
        for _ in range(self.n_estimators):
            p = _sigmoid(F)
            g = p - y
            h = np.maximum(p * (1.0 - p), 1e-4)
            best_sc, best = -1e18, {"feat": 0, "thr": 0.0, "vl": 0.0, "vr": 0.0}
            for f in rng.choice(d, size=max(4, d // 2), replace=False):
                col = X[:, f]
                for thr in np.unique(np.quantile(col, [0.2, 0.4, 0.6, 0.8])):
                    left = col <= thr
                    if np.sum(left) < 15 or np.sum(~left) < 15:
                        continue
                    gl, hl = float(np.sum(g[left])), float(np.sum(h[left]))
                    gr, hr = float(np.sum(g[~left])), float(np.sum(h[~left]))
                    sc = (gl * gl) / (hl + self.reg_lambda) + (gr * gr) / (hr + self.reg_lambda)
                    if sc > best_sc:
                        best_sc = sc
                        best = {"feat": int(f), "thr": float(thr), "vl": -gl / (hl + self.reg_lambda), "vr": -gr / (hr + self.reg_lambda)}
            F += self.lr * np.where(X[:, best["feat"]] <= best["thr"], best["vl"], best["vr"])
            self.stumps.append(best)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        F = np.full(len(X), self.init_logit)
        for s in self.stumps:
            F += self.lr * np.where(X[:, s["feat"]] <= s["thr"], s["vl"], s["vr"])
        return _sigmoid(F)

    def to_dict(self) -> dict[str, Any]:
        return {"lr": self.lr, "init_logit": self.init_logit, "stumps": self.stumps}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BinaryGBDTNP":
        m = cls(lr=d["lr"])
        m.init_logit = float(d["init_logit"])
        m.stumps = d["stumps"]
        return m


class DualHeadRaceMLP:
    """2-hidden-layer ReLU MLP predicting [P(Stage Top-5), P(GC Podium)] with temperature calibration."""

    def __init__(self, h1: int = 28, h2: int = 14, lr: float = 0.01, l2: float = 0.003, epochs: int = 120, seed: int = 42):
        self.h1, self.h2, self.lr, self.l2, self.epochs, self.seed = h1, h2, lr, l2, epochs, seed
        self.temp_stage = 1.0
        self.temp_gc = 1.0
        self.params: dict[str, np.ndarray] = {}

    def _forward(self, X: np.ndarray):
        p = self.params
        z1 = X @ p["W1"] + p["b1"]
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ p["W2"] + p["b2"]
        a2 = np.maximum(0.0, z2)
        ls = (a2 @ p["Ws"] + p["bs"]).ravel()
        lg = (a2 @ p["Wg"] + p["bg"]).ravel()
        return _sigmoid(ls / self.temp_stage), _sigmoid(lg / self.temp_gc), (z1, a1, z2, a2, ls, lg)

    def fit(self, X_tr: np.ndarray, ys_tr: np.ndarray, yg_tr: np.ndarray, X_va: np.ndarray, ys_va: np.ndarray, yg_va: np.ndarray) -> "DualHeadRaceMLP":
        rng = np.random.default_rng(self.seed)
        n, d = X_tr.shape
        self.params = {
            "W1": rng.normal(0, np.sqrt(2.0 / d), (d, self.h1)), "b1": np.zeros(self.h1),
            "W2": rng.normal(0, np.sqrt(2.0 / self.h1), (self.h1, self.h2)), "b2": np.zeros(self.h2),
            "Ws": rng.normal(0, np.sqrt(1.0 / self.h2), (self.h2, 1)), "bs": np.zeros(1),
            "Wg": rng.normal(0, np.sqrt(1.0 / self.h2), (self.h2, 1)), "bg": np.zeros(1),
        }
        m_st = {k: np.zeros_like(v) for k, v in self.params.items()}
        v_st = {k: np.zeros_like(v) for k, v in self.params.items()}
        best_val, best_p, wait = 1e9, {k: v.copy() for k, v in self.params.items()}, 0

        for ep in range(1, self.epochs + 1):
            ps, pg, (z1, a1, z2, a2, _, _) = self._forward(X_tr)
            ds = (ps - ys_tr) / n
            dg = (pg - yg_tr) / n
            grads = {
                "Ws": a2.T @ ds[:, None] + self.l2 * self.params["Ws"], "bs": np.array([float(np.sum(ds))]),
                "Wg": a2.T @ dg[:, None] + self.l2 * self.params["Wg"], "bg": np.array([float(np.sum(dg))]),
            }
            da2 = ds[:, None] @ self.params["Ws"].T + dg[:, None] @ self.params["Wg"].T
            dz2 = da2 * (z2 > 0)
            grads["W2"] = a1.T @ dz2 + self.l2 * self.params["W2"]
            grads["b2"] = np.sum(dz2, axis=0)
            dz1 = (dz2 @ self.params["W2"].T) * (z1 > 0)
            grads["W1"] = X_tr.T @ dz1 + self.l2 * self.params["W1"]
            grads["b1"] = np.sum(dz1, axis=0)

            for k in self.params:
                m_st[k] = 0.9 * m_st[k] + 0.1 * grads[k]
                v_st[k] = 0.999 * v_st[k] + 0.001 * (grads[k] ** 2)
                self.params[k] -= self.lr * (m_st[k] / (1 - 0.9 ** ep)) / (np.sqrt(v_st[k] / (1 - 0.999 ** ep)) + 1e-8)

            if len(X_va):
                vps, vpg, _ = self._forward(X_va)
                vll = 0.5 * binary_log_loss(ys_va, vps) + 0.5 * binary_log_loss(yg_va, vpg)
                if vll < best_val - 1e-4:
                    best_val, best_p, wait = vll, {k: v.copy() for k, v in self.params.items()}, 0
                else:
                    wait += 1
                    if wait >= 16:
                        break
        self.params = best_p
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ps, pg, _ = self._forward(X)
        return ps, pg

    def to_dict(self) -> dict[str, Any]:
        return {"h1": self.h1, "h2": self.h2, "params": {k: v.tolist() for k, v in self.params.items()}}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DualHeadRaceMLP":
        m = cls(d["h1"], d["h2"])
        m.params = {k: np.asarray(v, dtype=float) for k, v in d["params"].items()}
        return m


def permutation_importance(model: DualHeadRaceMLP, X: np.ndarray, y_gc: np.ndarray, names: list[str], seed: int = 42) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    base = binary_log_loss(y_gc, model.predict(X)[1])
    out = []
    for i, nm in enumerate(names):
        Xp = X.copy()
        Xp[:, i] = rng.permutation(Xp[:, i])
        out.append({"feature": nm, "importance": round(binary_log_loss(y_gc, model.predict(Xp)[1]) - base, 5)})
    out.sort(key=lambda r: -r["importance"])
    return out
