"""Synthetic 5,000,000-row cycling checkpoint/GPS Parquet ingestion & query benchmark."""
from __future__ import annotations

import resource
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq


def run_5m_timing_benchmark(total_rows: int = 5_000_000, chunk_size: int = 250_000) -> dict[str, Any]:
    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "gps_parquet"
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        written = chunks = 0
        while written < total_rows:
            n = min(chunk_size, total_rows - written)
            years = rng.integers(1990, 2027, size=n, dtype=np.int32)
            tbl = pa.table({
                "decade": pa.array((years // 10) * 10, type=pa.int32()),
                "year": pa.array(years, type=pa.int32()),
                "stage_num": pa.array(rng.integers(1, 22, size=n, dtype=np.int16()), type=pa.int16()),
                "elev_m": pa.array(rng.uniform(100, 2600, size=n).astype(np.float32), type=pa.float32()),
                "speed_kmh": pa.array(rng.normal(40.5, 6.2, size=n).astype(np.float32), type=pa.float32()),
            })
            pq.write_to_dataset(tbl, root_path=str(out), partition_cols=["decade"], basename_template=f"c{chunks:04d}-{{i}}.parquet", existing_data_behavior="overwrite_or_ignore")
            written += n
            chunks += 1
        ingest_sec = round(time.perf_counter() - t0, 3)

        tq0 = time.perf_counter()
        dataset = ds.dataset(str(out), format="parquet", partitioning="hive")
        sub = dataset.to_table(columns=["year", "elev_m", "speed_kmh"], filter=(ds.field("decade") == 2020))
        query_ms = round((time.perf_counter() - tq0) * 1000.0, 2)
        rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
        return {
            "total_rows": written, "chunks": chunks, "ingest_sec": ingest_sec,
            "rows_per_sec": int(written / max(0.001, ingest_sec)),
            "query_2020s_rows": sub.num_rows, "query_2020s_ms": query_ms, "peak_rss_mb": rss_mb,
        }


if __name__ == "__main__":
    print(run_5m_timing_benchmark())
