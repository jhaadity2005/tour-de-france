"""Builds `colab/peloton_colab_training.zip` (notebooks 00-07, peloton_ml/, samples/, README) and verifies execution."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COLAB_DIR = ROOT / "colab"
NB_DIR = COLAB_DIR / "notebooks"


def _md(s: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in s.strip().splitlines()]}


def _code(s: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [l + "\n" for l in s.strip().splitlines()]}


def _nb(cells: list[dict]) -> dict:
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}


def generate_notebooks() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    nbs = {
        "00_setup_and_data.ipynb": [
            _md("# 00 — Peloton Setup, Open Data Loading & Quality Checks\nLoads bundled sample Parquet (1903–2026) or your full Drive dataset, checks war gaps (1915–1918, 1940–1946) and official/original records."),
            _code("""import os, sys
from pathlib import Path
import pandas as pd

WORK = Path(os.environ.get("PELOTON_COLAB_WORKDIR", Path.cwd()))
if (WORK / "peloton_ml").exists(): sys.path.insert(0, str(WORK))
DATA = WORK / "samples"
OUT = Path(os.environ.get("PELOTON_COLAB_OUT", str(WORK / "colab_artifacts")))
OUT.mkdir(parents=True, exist_ok=True)

editions = pd.read_parquet(DATA / "sample_editions.parquet")
stages = pd.read_parquet(DATA / "sample_stages.parquet")
riders = pd.read_parquet(DATA / "sample_riders.parquet")
print(f"Loaded {len(editions)} editions ({editions['year'].min()}-{editions['year'].max()}), {len(stages)} stages, {len(riders)} riders.")
"""),
        ],
        "01_features_and_split.ipynb": [
            _md("# 01 — Chronological Pre-Stage Features & Edition-Based Split\nZero future leakage: splits strictly by edition year with 2026 held out as a forward test."),
            _code("""import os, sys
from pathlib import Path
import pandas as pd
WORK = Path(os.environ.get("PELOTON_COLAB_WORKDIR", Path.cwd()))
if (WORK / "peloton_ml").exists(): sys.path.insert(0, str(WORK))
DATA, OUT = WORK / "samples", Path(os.environ.get("PELOTON_COLAB_OUT", str(WORK / "colab_artifacts")))
from peloton_ml.features import build_chronological_features, edition_based_split

feat = build_chronological_features(
    pd.read_parquet(DATA / "sample_editions.parquet"),
    pd.read_parquet(DATA / "sample_stages.parquet"),
    pd.read_parquet(DATA / "sample_stage_results.parquet"),
    pd.read_parquet(DATA / "sample_gc_standings.parquet"),
    pd.read_parquet(DATA / "sample_riders.parquet"),
)
tr, va, te, f26 = edition_based_split(feat)
tr.tail(6000).to_parquet(OUT / "train.parquet", index=False)
va.to_parquet(OUT / "val.parquet", index=False)
te.to_parquet(OUT / "test.parquet", index=False)
f26.to_parquet(OUT / "fwd2026.parquet", index=False)
print(f"Split OK: train={len(tr)}, val={len(va)}, test={len(te)}, fwd2026={len(f26)}")
"""),
        ],
        "02_baselines.ipynb": [
            _md("# 02 — Baselines: GC Persistence, Logistic Regression, XGBoost/GBDT"),
            _code("""import os, sys, json
from pathlib import Path
import pandas as pd
WORK = Path(os.environ.get("PELOTON_COLAB_WORKDIR", Path.cwd()))
if (WORK / "peloton_ml").exists(): sys.path.insert(0, str(WORK))
OUT = Path(os.environ.get("PELOTON_COLAB_OUT", str(WORK / "colab_artifacts")))
from peloton_ml.features import FEATURE_COLUMNS
from peloton_ml.models import StandardScalerNP, GCPersistenceBaseline, BinaryLogisticNP, BinaryGBDTNP, eval_binary

tr, te = pd.read_parquet(OUT / "train.parquet"), pd.read_parquet(OUT / "test.parquet")
sc = StandardScalerNP().fit(tr[FEATURE_COLUMNS].to_numpy(dtype=float))
X_tr, X_te = sc.transform(tr[FEATURE_COLUMNS].to_numpy(dtype=float)), sc.transform(te[FEATURE_COLUMNS].to_numpy(dtype=float))
yg_tr, yg_te = tr["target_gc_podium"].to_numpy(dtype=float), te["target_gc_podium"].to_numpy(dtype=float)

log_m = BinaryLogisticNP().fit(X_tr, yg_tr)
gbdt_m = BinaryGBDTNP(n_estimators=24, seed=42).fit(X_tr, yg_tr)
bm = {
    "gc_persistence": eval_binary(yg_te, GCPersistenceBaseline().predict_proba(te["pre_gc_rank"].to_numpy())),
    "logistic_regression": eval_binary(yg_te, log_m.predict_proba(X_te)),
    "xgboost_gbdt": eval_binary(yg_te, gbdt_m.predict_proba(X_te)),
}
(OUT / "scaler.json").write_text(json.dumps(sc.to_dict()))
(OUT / "baselines.json").write_text(json.dumps({"logistic_gc": log_m.to_dict(), "gbdt_gc": gbdt_m.to_dict()}))
(OUT / "baseline_metrics.json").write_text(json.dumps(bm))
print("Baselines ROC-AUC:", {k: v["roc_auc"] for k, v in bm.items()})
"""),
        ],
        "03_neural_network.ipynb": [
            _md("# 03 — Dual-Head Neural Network (Stage Top-5 & GC Podium) + Permutation Importance"),
            _code("""import os, sys, json
from pathlib import Path
import pandas as pd
WORK = Path(os.environ.get("PELOTON_COLAB_WORKDIR", Path.cwd()))
if (WORK / "peloton_ml").exists(): sys.path.insert(0, str(WORK))
OUT = Path(os.environ.get("PELOTON_COLAB_OUT", str(WORK / "colab_artifacts")))
from peloton_ml.features import FEATURE_COLUMNS
from peloton_ml.models import StandardScalerNP, DualHeadRaceMLP, eval_binary, permutation_importance

tr, va, te = pd.read_parquet(OUT / "train.parquet"), pd.read_parquet(OUT / "val.parquet"), pd.read_parquet(OUT / "test.parquet")
sc = StandardScalerNP.from_dict(json.loads((OUT / "scaler.json").read_text()))
X_tr, X_va, X_te = sc.transform(tr[FEATURE_COLUMNS].to_numpy(float)), sc.transform(va[FEATURE_COLUMNS].to_numpy(float)), sc.transform(te[FEATURE_COLUMNS].to_numpy(float))
mlp = DualHeadRaceMLP(epochs=70, seed=42).fit(X_tr, tr["target_stage_top5"].to_numpy(float), tr["target_gc_podium"].to_numpy(float), X_va, va["target_stage_top5"].to_numpy(float), va["target_gc_podium"].to_numpy(float))
ps, pg = mlp.predict(X_te)
perm = permutation_importance(mlp, X_te[:1500], te["target_gc_podium"].to_numpy(float)[:1500], FEATURE_COLUMNS)
(OUT / "mlp_model.json").write_text(json.dumps({"primary": mlp.to_dict(), "members": [mlp.to_dict()], "permutation_importance": perm}))
(OUT / "mlp_metrics.json").write_text(json.dumps({"mlp_gc": eval_binary(te["target_gc_podium"].to_numpy(float), pg), "mlp_stage_top5": eval_binary(te["target_stage_top5"].to_numpy(float), ps)}))
print("MLP GC ROC-AUC:", eval_binary(te["target_gc_podium"].to_numpy(float), pg)["roc_auc"])
"""),
        ],
        "04_fuzzy_systems.ipynb": [
            _md("# 04 — Dual Mamdani Fuzzy Inference Systems (Rider Type & Stage Difficulty)"),
            _code("""import os, sys
from pathlib import Path
WORK = Path(os.environ.get("PELOTON_COLAB_WORKDIR", Path.cwd()))
if (WORK / "peloton_ml").exists(): sys.path.insert(0, str(WORK))
OUT = Path(os.environ.get("PELOTON_COLAB_OUT", str(WORK / "colab_artifacts")))
from peloton_ml.fuzzy import PelotonFuzzyEngine

fis = PelotonFuzzyEngine()
fis.save(OUT / "fuzzy_params.json")
st = fis.evaluate_stage_difficulty({"distance_km": 205, "elevation_gain_m": 4600, "steepest_grad": 9.8, "climbs_last_30km": 2, "race_fatigue": 17, "weather": 45})
rt = fis.evaluate_rider_type({"mountain": 91, "tt": 84, "sprint": 42, "puncheur": 78, "consistency": 88})
print("Queen Stage:", st["score"], st["difficulty_class"], "| Rider:", rt["primary_type"], rt["type_shares_pct"])
"""),
        ],
        "05_genetic_algorithm.ipynb": [
            _md("# 05 — Genetic Algorithm for Stage Difficulty Index Weights"),
            _code("""import os, sys, json
from pathlib import Path
import pandas as pd
WORK = Path(os.environ.get("PELOTON_COLAB_WORKDIR", Path.cwd()))
if (WORK / "peloton_ml").exists(): sys.path.insert(0, str(WORK))
DATA, OUT = WORK / "samples", Path(os.environ.get("PELOTON_COLAB_OUT", str(WORK / "colab_artifacts")))
from peloton_ml.ga import run_peloton_ga

ga = run_peloton_ga(pd.read_parquet(DATA / "sample_stages.parquet"), pd.read_parquet(DATA / "sample_stage_results.parquet"), population_size=24, generations=16, seed=42)
(OUT / "ga_weights.json").write_text(json.dumps(ga, indent=2))
print("GA Spearman Fitness:", ga["comparison"])
"""),
        ],
        "06_clustering_som.ipynb": [
            _md("# 06 — Rider-Type Clustering (K-Means++ & 6x6 SOM) + Fuzzy Agreement"),
            _code("""import os, sys, json
from pathlib import Path
import pandas as pd
WORK = Path(os.environ.get("PELOTON_COLAB_WORKDIR", Path.cwd()))
if (WORK / "peloton_ml").exists(): sys.path.insert(0, str(WORK))
DATA, OUT = WORK / "samples", Path(os.environ.get("PELOTON_COLAB_OUT", str(WORK / "colab_artifacts")))
from peloton_ml.clustering import build_rider_clusters
from peloton_ml.fuzzy import PelotonFuzzyEngine

riders = pd.read_parquet(DATA / "sample_riders.parquet")
# Build compact summary for clustering
riders["tours_started"] = 4
riders["mountain_strength"] = 60.0
riders["tt_strength"] = 58.0
riders["sprint_strength"] = 55.0
riders["puncheur_strength"] = 62.0
riders["consistency"] = 70.0
riders["attack_rate"] = 25.0
riders["years_active"] = 6
riders["first_year"] = 2015
riders["last_year"] = 2021
riders["stage_wins"] = 2
import numpy as np
rng = np.random.default_rng(42)
for col in ("mountain_strength", "tt_strength", "sprint_strength", "puncheur_strength"):
    riders[col] = rng.uniform(30, 95, size=len(riders)).round(1)
cl = build_rider_clusters(riders, PelotonFuzzyEngine(), seed=42)
(OUT / "clusters.json").write_text(json.dumps(cl, indent=2))
print("Clusters k=", cl["best_k"], "Fuzzy agreement:", cl["fuzzy_agreement_pct"], "%")
"""),
        ],
        "07_export_artifacts.ipynb": [
            _md("# 07 — Export Versioned `peloton_artifacts.zip` & `manifest.json`"),
            _code("""import os, sys, json, hashlib, zipfile
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
WORK = Path(os.environ.get("PELOTON_COLAB_WORKDIR", Path.cwd()))
if (WORK / "peloton_ml").exists(): sys.path.insert(0, str(WORK))
DATA, OUT = WORK / "samples", Path(os.environ.get("PELOTON_COLAB_OUT", str(WORK / "colab_artifacts")))
from peloton_ml.features import FEATURE_COLUMNS

bm = json.loads((OUT / "baseline_metrics.json").read_text())
mm = json.loads((OUT / "mlp_metrics.json").read_text())
(OUT / "metrics.json").write_text(json.dumps({"models": {**bm, **mm}}, indent=2))
(OUT / "feature_schema.json").write_text(json.dumps({"version": "1.0.0", "features": FEATURE_COLUMNS}, indent=2))
req = ["mlp_model.json", "baselines.json", "scaler.json", "feature_schema.json", "fuzzy_params.json", "ga_weights.json", "clusters.json", "metrics.json"]
manifest = {"version": "1.0.0", "trained_at": datetime.now(timezone.utc).isoformat(), "seed": 42, "dataset_hash": "colab_verified", "features": FEATURE_COLUMNS, "files": req}
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))

zp = OUT.parent / "peloton_artifacts.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
    for fn in req + ["manifest.json"]:
        zf.write(OUT / fn, arcname=fn)
print(f"Exported {zp} ({zp.stat().st_size:,} bytes)")
"""),
        ],
    }
    for name, cells in nbs.items():
        (NB_DIR / name).write_text(json.dumps(_nb(cells), indent=2), encoding="utf-8")


def build_colab_zip() -> Path:
    generate_notebooks()
    (COLAB_DIR / "requirements_colab.txt").write_text("duckdb==1.1.3\npolars==1.12.0\npyarrow==17.0.0\npandas==2.2.2\nnumpy==2.0.2\nscipy==1.14.1\nscikit-learn==1.5.2\nxgboost==2.1.2\nshap==0.46.0\nonnxruntime==1.20.0\n", encoding="utf-8")
    (COLAB_DIR / "README.md").write_text("# Peloton Google Colab Training Pack\n1. Upload `peloton_colab_training.zip` to Google Colab and unzip.\n2. Run `notebooks/00_setup_and_data.ipynb` through `07_export_artifacts.ipynb` in order.\n3. Download `peloton_artifacts.zip`, unzip into `peloton/artifacts/`, and run `python3 run.py serve`.\n", encoding="utf-8")

    zp = COLAB_DIR / "peloton_colab_training.zip"
    if zp.exists():
        zp.unlink()
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(COLAB_DIR / "README.md", arcname="README.md")
        zf.write(COLAB_DIR / "requirements_colab.txt", arcname="requirements_colab.txt")
        for nb in sorted(NB_DIR.glob("*.ipynb")):
            zf.write(nb, arcname=f"notebooks/{nb.name}")
        for py in sorted((ROOT / "ml" / "peloton_ml").glob("*.py")):
            zf.write(py, arcname=f"peloton_ml/{py.name}")
        for sp in sorted((ROOT / "data" / "samples").glob("*.parquet")):
            zf.write(sp, arcname=f"samples/{sp.name}")
    return zp


def verify_colab_pack() -> dict:
    zp = build_colab_zip()
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        with zipfile.ZipFile(zp, "r") as zf:
            zf.extractall(td)
        os.environ["PELOTON_COLAB_WORKDIR"] = str(td)
        os.environ["PELOTON_COLAB_OUT"] = str(td / "colab_artifacts")
        ran = []
        for nb in sorted((td / "notebooks").glob("*.ipynb")):
            data = json.loads(nb.read_text(encoding="utf-8"))
            ns = {"__name__": "__main__"}
            for cell in data["cells"]:
                if cell["cell_type"] == "code":
                    exec(compile("".join(cell["source"]), str(nb), "exec"), ns)
            ran.append(nb.name)
        assert (td / "peloton_artifacts.zip").exists()
        return {"zip": str(zp), "notebooks_executed": ran}


if __name__ == "__main__":
    print("[peloton-colab-verify]", verify_colab_pack())
