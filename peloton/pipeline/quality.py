"""Streaming data-quality analyzer for Peloton cycling datasets."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class StreamingQualityAnalyzer:
    def __init__(self, key_cols: list[str] | None = None):
        self.key_cols = key_cols or ["year", "stage_number"]
        self.total_rows = 0
        self.columns: list[str] = []
        self.missing: Counter = Counter()
        self.year_cov: Counter = Counter()
        self.seen: set[tuple] = set()
        self.dups = 0
        self.num_samples: dict[str, list[float]] = defaultdict(list)

    def update(self, df: pd.DataFrame) -> None:
        if df.empty:
            return
        if not self.columns:
            self.columns = list(df.columns)
        self.total_rows += len(df)
        for col in df.columns:
            self.missing[col] += int(df[col].isna().sum())
        if "year" in df.columns:
            self.year_cov.update(pd.to_numeric(df["year"], errors="coerce").dropna().astype(int).tolist())
        keys = [k for k in self.key_cols if k in df.columns]
        if keys and len(self.seen) < 400_000:
            for row in df[keys].itertuples(index=False, name=None):
                if row in self.seen:
                    self.dups += 1
                else:
                    self.seen.add(row)
        for col in ("distance_km", "elevation_gain_m", "avg_speed_kmh"):
            if col in df.columns and len(self.num_samples[col]) < 40_000:
                vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=float)
                self.num_samples[col].extend(vals[: 40_000 - len(self.num_samples[col])].tolist())

    def finalize(self, ambiguous_names: list[dict] | None = None) -> dict[str, Any]:
        missing_by_col = {
            c: {"missing_count": int(self.missing[c]), "missing_pct": round((self.missing[c] / max(1, self.total_rows)) * 100.0, 2)}
            for c in self.columns
        }
        outliers = {}
        for col, vals in self.num_samples.items():
            if len(vals) < 10:
                continue
            arr = np.asarray(vals, dtype=float)
            q1, q3 = np.percentile(arr, [25, 75])
            iqr = q3 - q1
            if iqr > 0:
                lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                outliers[col] = {"outlier_count": int(((arr < lo) | (arr > hi)).sum()), "min": round(float(arr.min()), 1), "max": round(float(arr.max()), 1)}
        yrs = sorted(self.year_cov.items())
        return {
            "total_rows": self.total_rows,
            "duplicate_rows": self.dups,
            "duplicate_pct": round((self.dups / max(1, self.total_rows)) * 100.0, 2),
            "missing_by_column": missing_by_col,
            "outliers": outliers,
            "per_edition_coverage": [{"year": int(y), "count": int(c)} for y, c in yrs],
            "year_min": int(yrs[0][0]) if yrs else None,
            "year_max": int(yrs[-1][0]) if yrs else None,
            "ambiguous_names": ambiguous_names or [],
            "ambiguous_count": len(ambiguous_names or []),
        }


def save_quality_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
