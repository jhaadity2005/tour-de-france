"""Peloton ModelRuntime: validates manifest.json & feature schema at startup with graceful fallback."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(ROOT / "ml"))

from backend.config import ARTIFACTS_DIR
from peloton_ml.features import FEATURE_COLUMNS, STAGE_TYPE_IDX
from peloton_ml.fuzzy import PelotonFuzzyEngine, default_peloton_fuzzy_params
from peloton_ml.models import BinaryGBDTNP, BinaryLogisticNP, DualHeadRaceMLP, GCPersistenceBaseline, StandardScalerNP

SCHEMA_VERSION = "1.0.0"
DISCLAIMER = "For educational and analytical purposes only — not betting or wagering advice."
MODEL_LIMITS = (
    "Uses strictly pre-stage chronological features. Rider watts, team radio tactics, crashes, "
    "and illness are unmeasured; early historical eras had sparser stage profiles and different rules."
)


class PelotonModelRuntime:
    def __init__(self, artifacts_dir: Path | None = None):
        self.artifacts_dir = artifacts_dir or ARTIFACTS_DIR
        self.ready = False
        self.warnings: list[str] = []
        self.manifest: dict[str, Any] = {}
        self.scaler: StandardScalerNP | None = None
        self.mlp_primary: DualHeadRaceMLP | None = None
        self.mlp_members: list[DualHeadRaceMLP] = []
        self.log_gc: BinaryLogisticNP | None = None
        self.gbdt_gc: BinaryGBDTNP | None = None
        self.fuzzy: PelotonFuzzyEngine = PelotonFuzzyEngine(default_peloton_fuzzy_params())
        self.ga_results: dict[str, Any] = {}
        self.clusters: dict[str, Any] = {}
        self.metrics: dict[str, Any] = {}
        self.experiments: list[dict[str, Any]] = []
        self.model_cards: dict[str, str] = {}
        self.load()

    def load(self) -> None:
        self.ready = False
        self.warnings = []
        mp = self.artifacts_dir / "manifest.json"
        if not mp.exists():
            self.warnings.append("Missing artifacts/manifest.json. Run `python3 run.py train` or import peloton_artifacts.zip.")
            return
        try:
            self.manifest = json.loads(mp.read_text(encoding="utf-8"))
        except Exception as exc:
            self.warnings.append(f"Corrupt manifest.json: {exc}")
            return

        if self.manifest.get("version") != SCHEMA_VERSION:
            self.warnings.append(f"Manifest version mismatch: expected {SCHEMA_VERSION}, got {self.manifest.get('version')}")
            return
        if self.manifest.get("features") != FEATURE_COLUMNS:
            self.warnings.append("Feature schema mismatch between manifest.json and peloton_ml.FEATURE_COLUMNS.")
            return
        missing = [f for f in self.manifest.get("files", []) if not (self.artifacts_dir / f).exists()]
        if missing:
            self.warnings.append(f"Missing artifact files: {', '.join(missing)}")
            return

        try:
            self.scaler = StandardScalerNP.from_dict(json.loads((self.artifacts_dir / "scaler.json").read_text()))
            mb = json.loads((self.artifacts_dir / "mlp_model.json").read_text())
            self.mlp_primary = DualHeadRaceMLP.from_dict(mb["primary"])
            self.mlp_members = [DualHeadRaceMLP.from_dict(m) for m in mb.get("members", [mb["primary"]])]
            bb = json.loads((self.artifacts_dir / "baselines.json").read_text())
            self.log_gc = BinaryLogisticNP.from_dict(bb["logistic_gc"])
            self.gbdt_gc = BinaryGBDTNP.from_dict(bb["gbdt_gc"])
            self.fuzzy = PelotonFuzzyEngine.load(self.artifacts_dir / "fuzzy_params.json")
            self.ga_results = json.loads((self.artifacts_dir / "ga_weights.json").read_text())
            self.clusters = json.loads((self.artifacts_dir / "clusters.json").read_text())
            self.metrics = json.loads((self.artifacts_dir / "metrics.json").read_text())
            if (self.artifacts_dir / "experiments.json").exists():
                self.experiments = json.loads((self.artifacts_dir / "experiments.json").read_text())
            cdir = self.artifacts_dir / "model_cards"
            if cdir.exists():
                self.model_cards = {p.stem: p.read_text(encoding="utf-8") for p in sorted(cdir.glob("*.md"))}
            self.ready = True
        except Exception as exc:
            self.warnings.append(f"Artifact load failed: {exc}")

    def predict_contenders(self, contenders: list[dict[str, Any]], stage: dict[str, Any], mode: str = "gc") -> dict[str, Any]:
        """Predict Stage Top-5 or GC Podium probabilities for top contenders with 90% uncertainty bands."""
        if not contenders:
            return {"status": "empty", "contenders": [], "disclaimer": DISCLAIMER, "model_limits": MODEL_LIMITS}

        stype = str(stage.get("stage_type", "mountain"))
        diff_est = min(100.0, 0.15 * float(stage.get("distance_km", 180)) + 0.012 * float(stage.get("elevation_gain_m", 2500)) + 2.5 * float(stage.get("steepest_gradient_pct", 7.0)))

        X_rows = []
        for c in contenders:
            X_rows.append([
                float(c.get("pre_gc_rank", 10)),
                float(c.get("pre_gc_gap_min", 2.0)),
                float(c.get("stage_type_hist", 10.0)),
                float(c.get("top5_rate", 0.2)),
                float(c.get("team_strength", 0.7)),
                float(c.get("age", 27.0)),
                float(STAGE_TYPE_IDX.get(stype, 2)),
                float(stage.get("distance_km", 180.0)),
                float(stage.get("elevation_gain_m", 2500.0)),
                diff_est,
                float(stage.get("remaining_mtn_km", 320.0)),
                float(stage.get("remaining_tt_km", 35.0)),
                1.0 if int(stage.get("stage_number", 10)) in (10, 16) else 0.0,
                float(stage.get("stage_number", 10)) / 21.0,
            ])
        X_raw = np.asarray(X_rows, dtype=float)
        pers = GCPersistenceBaseline().predict_proba(X_raw[:, 0])

        if not self.ready or self.scaler is None or self.mlp_primary is None:
            out = []
            for i, c in enumerate(contenders):
                p = float(pers[i])
                out.append({
                    "rider_id": c["rider_id"], "name": c["name"], "pre_gc_rank": int(c.get("pre_gc_rank", i + 1)),
                    "prob": round(p, 4), "ci_low": round(max(0.01, p - 0.12), 4), "ci_high": round(min(0.99, p + 0.12), 4),
                    "models": {"gc_persistence": round(p, 4)},
                })
            return {"status": "fallback_persistence", "mode": mode, "warnings": self.warnings, "contenders": out, "disclaimer": DISCLAIMER, "model_limits": MODEL_LIMITS}

        X_std = self.scaler.transform(X_raw)
        ps_mlp, pg_mlp = self.mlp_primary.predict(X_std)
        p_log = self.log_gc.predict_proba(X_std)
        p_gbdt = self.gbdt_gc.predict_proba(X_std)

        out = []
        for i, c in enumerate(contenders):
            if mode == "stage":
                p_main = float(ps_mlp[i])
                spread_vals = [float(m.predict(X_std[i:i + 1])[0][0]) for m in self.mlp_members] + [float(pers[i])]
            else:
                p_main = float(0.45 * pg_mlp[i] + 0.35 * p_gbdt[i] + 0.20 * p_log[i])
                spread_vals = [float(pg_mlp[i]), float(p_gbdt[i]), float(p_log[i]), float(pers[i])]
            sd = max(0.035, float(np.std(spread_vals)))
            out.append({
                "rider_id": c["rider_id"], "name": c["name"], "nationality": c.get("nationality", ""),
                "pre_gc_rank": int(c.get("pre_gc_rank", i + 1)), "pre_gc_gap_sec": float(c.get("pre_gc_gap_sec", 0.0)),
                "prob": round(p_main, 4),
                "ci_low": round(max(0.01, p_main - 1.64 * sd), 4),
                "ci_high": round(min(0.99, p_main + 1.64 * sd), 4),
                "models": {
                    "mlp": round(float(ps_mlp[i] if mode == "stage" else pg_mlp[i]), 4),
                    "xgboost_gbdt": round(float(p_gbdt[i]), 4),
                    "logistic": round(float(p_log[i]), 4),
                    "gc_persistence": round(float(pers[i]), 4),
                },
            })
        out.sort(key=lambda r: -r["prob"])
        return {
            "status": "ok", "mode": mode, "manifest_version": self.manifest.get("version"),
            "contenders": out[:10], "disclaimer": DISCLAIMER, "model_limits": MODEL_LIMITS,
        }
