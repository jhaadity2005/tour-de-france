# Peloton: Tour de France Analytics & Soft Computing Platform (1903–2026)

An independent, full-stack cycling analytics and soft computing platform combining a **Python FastAPI** backend, **partitioned Parquet + DuckDB** (with PyArrow/SQLite materialized summary fallback) storage engine, a **vanilla ES-module** editorial frontend (`frontend/index.html`, zero build step), a shared `peloton_ml` package, and a runnable **Google Colab Training Pack** (`colab/peloton_colab_training.zip`).

> **Independent Project Notice**: Peloton uses no official Tour de France or organiser logos, trademarks, or branding. All predictions are strictly for **education and analytics — never betting advice**.

---

## Features & Honesty Rules
- **1903–2026 Historical Structure**: Handles WWI (`1915–1918`) and WWII (`1940–1946`) race gaps, national-team eras (`1930–1961`, `1967–1968`), **Official vs. Originally Recorded** classifications (including officially vacated `1999–2005` GC titles), and incomplete 2026 edition badges.
- **No Watts; Derived VAM Only**: Never models or displays rider power output (watts). Climbing rate (`VAM = elevation_gain_m / (climb_time_sec / 3600)`) is explicitly badged **"Estimated, derived"**.
- **6 Editorial Pages**: `Overview`, `Editions & Stages` (synced dark map + elevation profile + GC story), `Riders` (jersey days + fuzzy rider type), `Compare & Dominance` (View-as switcher + raw/era-normalized index), `Lab` (Functions, Race Predictor, Dual Mamdani FIS, K-Means++ & SOM, Live SSE GA), and `Data Studio` (chunked CSV/JSON/Excel/Parquet/GPX upload).

---

## Quick Start (One-Command Targets)
```bash
pip install -r requirements.txt

# 1. Ingest the seeded 1903–2026 sample dataset into partitioned Parquet
python3 run.py ingest          # or: make ingest

# 2. Train all ML & soft computing models and export versioned artifacts
python3 run.py train           # or: make train

# 3. Launch FastAPI backend + index.html frontend at http://127.0.0.1:8000
python3 run.py serve           # or: make serve

# 4. Run unit, leakage, official/original, VAM, API & Python/JS fuzzy parity tests
python3 run.py test            # or: make test

# 5. Build & verify Google Colab Training Pack
python3 run.py colab-zip       # or: make colab-zip

# 6. Run synthetic 5,000,000-row timing/GPS ingestion & query benchmark
python3 run.py bench --rows 5000000
```

## Google Colab Training Workflow
1. Upload `colab/peloton_colab_training.zip` to Google Colab and unzip it.
2. Run `notebooks/00_setup_and_data.ipynb` through `07_export_artifacts.ipynb` in order.
3. Download `peloton_artifacts.zip`, unzip into `artifacts/`, and restart `python3 run.py serve`.
