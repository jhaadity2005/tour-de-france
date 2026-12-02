"""Data Studio chunked upload, mapping, preview, and background job manager for Peloton."""
from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from backend.config import QUALITY_DIR, UPLOADS_DIR
from pipeline.ingest import ingest_external_cycling_file
from pipeline.normalize import CANONICAL_UPLOAD_FIELDS, auto_suggest_mapping, parse_gpx_route


class PelotonJobManager:
    def __init__(self):
        self._lock = threading.Lock()
        self.uploads: dict[str, dict[str, Any]] = {}
        self.jobs: dict[str, dict[str, Any]] = {}
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        QUALITY_DIR.mkdir(parents=True, exist_ok=True)

    def receive_chunk(self, dataset_id: str | None, filename: str, chunk_index: int, total_chunks: int, content: bytes) -> dict[str, Any]:
        ds_id = dataset_id or f"pup_{uuid.uuid4().hex[:10]}"
        d = UPLOADS_DIR / ds_id
        d.mkdir(parents=True, exist_ok=True)
        fp = d / Path(filename).name
        with open(fp, "wb" if chunk_index == 0 else "ab") as fh:
            fh.write(content)

        done = (chunk_index + 1) >= total_chunks
        meta: dict[str, Any] = {
            "dataset_id": ds_id, "filename": fp.name, "file_path": str(fp),
            "chunks_received": chunk_index + 1, "total_chunks": total_chunks,
            "bytes_received": fp.stat().st_size, "complete": done, "column_mapping": {},
        }
        if done:
            if fp.suffix.lower() == ".gpx":
                gpx = parse_gpx_route(fp)
                meta["columns"] = ["lon", "lat", "elev_m", "dist_km"]
                meta["preview_rows"] = [{"lon": p[0], "lat": p[1], "elev_m": p[2], "dist_km": p[3]} for p in gpx["coords"][:8]]
                meta["gpx_summary"] = {"distance_km": gpx["distance_km"], "elevation_gain_m": gpx["elevation_gain_m"], "points": gpx["point_count"]}
            else:
                df = pd.read_csv(fp, nrows=12) if fp.suffix.lower() == ".csv" else (pd.read_parquet(fp).head(12) if fp.suffix.lower() == ".parquet" else pd.read_json(fp).head(12))
                cols = [str(c) for c in df.columns]
                meta["columns"] = cols
                meta["suggested_mapping"] = auto_suggest_mapping(cols)
                meta["column_mapping"] = meta["suggested_mapping"]
                meta["preview_rows"] = df.fillna("").astype(str).to_dict(orient="records")
                meta["canonical_fields"] = CANONICAL_UPLOAD_FIELDS
        with self._lock:
            self.uploads[ds_id] = meta
        return meta

    def set_mapping(self, dataset_id: str, mapping: dict[str, str]) -> dict[str, Any]:
        with self._lock:
            if dataset_id not in self.uploads:
                raise KeyError(f"Unknown dataset_id: {dataset_id}")
            self.uploads[dataset_id]["column_mapping"] = mapping
            return self.uploads[dataset_id]

    def start_ingest(self, dataset_id: str, dataset_name: str | None = None, license_name: str = "User dataset", chunk_size: int = 50000, on_complete: Any = None) -> dict[str, Any]:
        with self._lock:
            if dataset_id not in self.uploads:
                raise KeyError(f"Unknown dataset_id: {dataset_id}")
            up = self.uploads[dataset_id]
        jid = f"pjob_{uuid.uuid4().hex[:8]}"
        st = {"job_id": jid, "dataset_id": dataset_id, "status": "running", "progress_pct": 10, "rows_ingested": 0, "cancelled": False, "started_at": datetime.now(timezone.utc).isoformat()}
        with self._lock:
            self.jobs[jid] = st

        def _run():
            try:
                res = ingest_external_cycling_file(
                    Path(up["file_path"]), dataset_id=dataset_id, dataset_name=dataset_name or up["filename"],
                    license_name=license_name, column_mapping=up.get("column_mapping"), chunk_size=chunk_size,
                    progress_cb=lambda inf: self._upd(jid, rows_ingested=inf["rows_ingested"], progress_pct=min(92, self.jobs[jid]["progress_pct"] + 20)),
                    cancel_check=lambda: bool(self.jobs[jid]["cancelled"]),
                )
                self._upd(jid, status=res.get("status", "completed"), progress_pct=100, result=res)
                if on_complete:
                    on_complete()
            except Exception as exc:
                self._upd(jid, status="failed", error=str(exc))

        threading.Thread(target=_run, daemon=True).start()
        return st

    def _upd(self, jid: str, **kwargs: Any) -> None:
        with self._lock:
            if jid in self.jobs:
                self.jobs[jid].update(kwargs)

    def get_job(self, jid: str) -> dict[str, Any] | None:
        with self._lock:
            return dict(self.jobs[jid]) if jid in self.jobs else None

    def cancel_job(self, jid: str) -> dict[str, Any] | None:
        with self._lock:
            if jid not in self.jobs:
                return None
            self.jobs[jid]["cancelled"] = True
            return dict(self.jobs[jid])

    def get_quality(self, dataset_id: str) -> dict[str, Any] | None:
        p = QUALITY_DIR / f"{dataset_id}_quality.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
