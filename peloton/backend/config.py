"""Configuration paths and settings for Peloton."""
from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("PELOTON_DATA_DIR", str(ROOT_DIR / "data")))
RAW_DIR = DATA_DIR / "raw"
PARQUET_DIR = DATA_DIR / "parquet"
SAMPLES_DIR = DATA_DIR / "samples"
UPLOADS_DIR = DATA_DIR / "uploads"
QUALITY_DIR = DATA_DIR / "quality"
DB_PATH = DATA_DIR / "peloton_cache.sqlite"
ARTIFACTS_DIR = Path(os.environ.get("PELOTON_ARTIFACTS_DIR", str(ROOT_DIR / "artifacts")))
FRONTEND_DIR = ROOT_DIR / "frontend"

DEFAULT_CHUNK_SIZE = int(os.environ.get("PELOTON_CHUNK_SIZE", "50000"))
CORS_ORIGINS = ["*"]
