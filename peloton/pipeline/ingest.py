"""Streaming, chunked, resumable ingestion into partitioned Parquet (CSV, JSON, Excel, Parquet, GPX)."""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from backend.config import DEFAULT_CHUNK_SIZE, PARQUET_DIR, QUALITY_DIR, SAMPLES_DIR
from backend.db.engine import PelotonEngine
from pipeline.identity import RiderIdentityResolver
from pipeline.normalize import auto_suggest_mapping, normalize_stage_type, parse_gpx_route
from pipeline.quality import StreamingQualityAnalyzer, save_quality_report
from pipeline.schema import SCHEMAS
from pipeline.simulator import SIM_DATASET_ID, generate_simulated_peloton_dataset


def _write_table(df: pd.DataFrame, table_name: str, root: Path, part_cols: list[str] | None, prefix: str) -> int:
    if df.empty:
        return 0
    schema = SCHEMAS[table_name]
    aligned = pd.DataFrame()
    for f in schema:
        if f.name in df.columns:
            aligned[f.name] = df[f.name]
        else:
            aligned[f.name] = False if pa.types.is_boolean(f.type) else (0 if pa.types.is_integer(f.type) else (np.nan if pa.types.is_floating(f.type) else ""))
    tbl = pa.Table.from_pandas(aligned, schema=schema, preserve_index=False, safe=False)
    out = root / table_name
    out.mkdir(parents=True, exist_ok=True)
    if part_cols:
        pq.write_to_dataset(tbl, root_path=str(out), partition_cols=part_cols, basename_template=f"{prefix}-{{i}}.parquet", existing_data_behavior="overwrite_or_ignore")
    else:
        pq.write_table(tbl, str(out / f"{prefix}.parquet"))
    return len(df)


def ingest_simulated_peloton(
    parquet_dir: Path | None = None,
    db_path: Path | None = None,
    seed: int = 42,
    n_riders: int = 320,
    clean: bool = True,
) -> dict[str, Any]:
    p_dir = parquet_dir or PARQUET_DIR
    if clean and p_dir.exists():
        shutil.rmtree(p_dir)
    p_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    tables = generate_simulated_peloton_dataset(seed=seed, n_riders=n_riders)

    if parquet_dir is None:
        SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
        for name in ("editions", "stages", "riders", "stage_results", "gc_standings"):
            tables[name].to_parquet(SAMPLES_DIR / f"sample_{name}.parquet", index=False)

    part_map = {
        "riders": None, "teams": None, "editions": None, "data_provenance": None,
        "stages": ["year"], "stage_results": ["year"], "gc_standings": ["year"],
        "classifications": ["year"], "jersey_holders": ["year"], "route_geometry": ["year"],
        "checkpoint_timings": ["year"], "gps_points": ["year"],
    }
    counts = {tname: _write_table(df, tname, p_dir, part_map[tname], SIM_DATASET_ID) for tname, df in tables.items()}

    qa = StreamingQualityAnalyzer(key_cols=["stage_id"])
    qa.update(tables["stages"])
    q_rep = qa.finalize(ambiguous_names=[])
    save_quality_report(q_rep, QUALITY_DIR / f"{SIM_DATASET_ID}_quality.json")

    engine = PelotonEngine(parquet_dir=p_dir, db_path=db_path)
    mat = engine.refresh_materialized_views()
    return {
        "dataset_id": SIM_DATASET_ID,
        "is_simulated": True,
        "table_counts": counts,
        "materialized": mat,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def ingest_external_cycling_file(
    file_path: Path,
    dataset_id: str | None = None,
    dataset_name: str | None = None,
    license_name: str = "User-provided open dataset",
    column_mapping: dict[str, str] | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    is_simulated: bool = False,
    parquet_dir: Path | None = None,
    db_path: Path | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    p_dir = parquet_dir or PARQUET_DIR
    ds_id = dataset_id or f"pds_{hashlib.sha1(str(file_path).encode()).hexdigest()[:10]}"
    t0 = time.perf_counter()

    # Special handling for GPX route files
    if file_path.suffix.lower() == ".gpx":
        gpx = parse_gpx_route(file_path)
        stage_id = f"gpx_{ds_id}"
        route_df = pd.DataFrame([{
            "stage_id": stage_id, "year": 2026, "coords_json": json.dumps(gpx["coords"]),
            "is_simulated": False, "dataset_id": ds_id,
        }])
        _write_table(route_df, "route_geometry", p_dir, ["year"], ds_id)
        return {"dataset_id": ds_id, "status": "completed", "type": "gpx", "distance_km": gpx["distance_km"], "elevation_gain_m": gpx["elevation_gain_m"], "points": gpx["point_count"]}

    suffix = file_path.suffix.lower()
    if suffix in (".csv", ".tsv"):
        chunks = pd.read_csv(file_path, sep="\t" if suffix == ".tsv" else ",", chunksize=chunk_size, low_memory=False)
    elif suffix in (".jsonl", ".ndjson"):
        chunks = pd.read_json(file_path, lines=True, chunksize=chunk_size)
    elif suffix == ".json":
        df = pd.read_json(file_path)
        chunks = [df.iloc[i:i + chunk_size] for i in range(0, len(df), chunk_size)]
    elif suffix in (".xlsx", ".xls"):
        df = pd.read_excel(file_path)
        chunks = [df.iloc[i:i + chunk_size] for i in range(0, len(df), chunk_size)]
    elif suffix == ".parquet":
        pf = pq.ParquetFile(file_path)
        chunks = (b.to_pandas() for b in pf.iter_batches(batch_size=chunk_size))
    else:
        raise ValueError(f"Unsupported format: {suffix}")

    resolver = RiderIdentityResolver()
    qa = StreamingQualityAnalyzer()
    total_stages = 0
    min_yr, max_yr = 9999, 0

    for c_idx, raw in enumerate(chunks):
        if cancel_check and cancel_check():
            return {"dataset_id": ds_id, "status": "cancelled"}
        mapping = column_mapping or auto_suggest_mapping(list(raw.columns))
        qa.update(raw)

        def get_col(k: str, default: Any) -> pd.Series:
            src = mapping.get(k)
            return raw[src] if (src and src in raw.columns) else pd.Series([default] * len(raw), index=raw.index)

        yrs = pd.to_numeric(get_col("year", 2024), errors="coerce").fillna(2024).astype(int)
        snums = pd.to_numeric(get_col("stage_number", 1), errors="coerce").fillna(1).astype(int)
        stypes = get_col("stage_type", "flat").map(normalize_stage_type)
        dists = pd.to_numeric(get_col("distance_km", 180.0), errors="coerce").fillna(180.0)
        elevs = pd.to_numeric(get_col("elevation_gain_m", 1500.0), errors="coerce").fillna(1500.0)
        speeds = pd.to_numeric(get_col("avg_speed_kmh", 41.0), errors="coerce").fillna(41.0)
        winners = get_col("winner_name", "Unknown Rider").fillna("Unknown Rider").astype(str)
        starts = get_col("start_city", "Start").fillna("Start").astype(str)
        finishes = get_col("finish_city", "Finish").fillna("Finish").astype(str)
        dates = get_col("stage_date", "2024-07-01").fillna("2024-07-01").astype(str)

        stage_batch = []
        for i in range(len(raw)):
            yr = int(yrs.iloc[i])
            min_yr, max_yr = min(min_yr, yr), max(max_yr, yr)
            wname = winners.iloc[i]
            wid = resolver.resolve(wname)
            stage_batch.append({
                "stage_id": f"{ds_id}_{yr}_{int(snums.iloc[i]):02d}_{i}",
                "year": yr, "stage_number": int(snums.iloc[i]), "stage_date": str(dates.iloc[i])[:10],
                "start_city": starts.iloc[i], "finish_city": finishes.iloc[i], "stage_type": stypes.iloc[i],
                "distance_km": float(dists.iloc[i]), "elevation_gain_m": float(elevs.iloc[i]),
                "max_altitude_m": 1200.0, "steepest_gradient_pct": 6.5, "climbs_last_30km": 0,
                "climbs_json": "[]", "weather_severity": 25.0, "winner_id": wid, "winner_name": wname,
                "avg_speed_kmh": float(speeds.iloc[i]), "is_rest_day_after": False,
                "is_simulated": is_simulated, "dataset_id": ds_id,
            })

        _write_table(pd.DataFrame(stage_batch), "stages", p_dir, ["year"], f"{ds_id}_c{c_idx:04d}")
        total_stages += len(stage_batch)
        if progress_cb:
            progress_cb({"chunk": c_idx + 1, "rows_ingested": total_stages})

    prov_df = pd.DataFrame([{
        "dataset_id": ds_id, "name": dataset_name or file_path.name, "source_url": "user_upload",
        "license": license_name, "is_simulated": is_simulated, "row_count": total_stages,
        "editions_count": max(1, max_yr - min_yr + 1) if max_yr >= min_yr else 1,
        "stages_count": total_stages, "riders_count": len(resolver.id_to_name),
        "year_min": int(min_yr if min_yr < 9999 else 2024), "year_max": int(max_yr if max_yr > 0 else 2024),
        "ingested_at": datetime.now(timezone.utc).isoformat(),
        "notes": f"Ingested in chunks of {chunk_size} from {file_path.name}",
    }])
    _write_table(prov_df, "data_provenance", p_dir, None, f"{ds_id}_prov")
    q_rep = qa.finalize(ambiguous_names=resolver.ambiguous_cases)
    save_quality_report(q_rep, QUALITY_DIR / f"{ds_id}_quality.json")

    engine = PelotonEngine(parquet_dir=p_dir, db_path=db_path)
    engine.refresh_materialized_views()
    return {"dataset_id": ds_id, "status": "completed", "stages_ingested": total_stages, "elapsed_sec": round(time.perf_counter() - t0, 3), "quality_report": q_rep}
