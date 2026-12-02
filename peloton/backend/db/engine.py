"""Analytical engine: DuckDB over partitioned Parquet with PyArrow Dataset + SQLite materialized summaries fallback."""
from __future__ import annotations

import json
import sqlite3
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from backend.config import DB_PATH, PARQUET_DIR

try:
    import duckdb  # type: ignore
    HAS_DUCKDB = True
except ImportError:
    duckdb = None
    HAS_DUCKDB = False


class LRUCache:
    def __init__(self, maxsize: int = 256):
        self.maxsize = maxsize
        self._data: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Any | None:
        with self._lock:
            if key not in self._data:
                return None
            self._data.move_to_end(key)
            return self._data[key]

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            if len(self._data) > self.maxsize:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


class PelotonEngine:
    """Manages partitioned Parquet reads, materialized cycling summaries, and cached SQL queries."""

    def __init__(self, parquet_dir: Path | None = None, db_path: Path | None = None):
        self.parquet_dir = parquet_dir or PARQUET_DIR
        self.db_path = db_path or DB_PATH
        self.cache = LRUCache(maxsize=256)
        self.backend_name = "duckdb" if HAS_DUCKDB else "pyarrow+sqlite"
        self._lock = threading.Lock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS mat_rider_summary (
                    rider_id TEXT PRIMARY KEY,
                    name TEXT,
                    aliases TEXT,
                    birth_date TEXT,
                    nationality TEXT,
                    tours_started INTEGER,
                    tours_finished INTEGER,
                    stage_wins INTEGER,
                    gc_wins_official INTEGER,
                    gc_wins_original INTEGER,
                    gc_podiums INTEGER,
                    best_gc_rank INTEGER,
                    avg_gc_rank REAL,
                    yellow_days INTEGER,
                    green_days INTEGER,
                    polka_days INTEGER,
                    white_days INTEGER,
                    mountain_strength REAL,
                    tt_strength REAL,
                    sprint_strength REAL,
                    puncheur_strength REAL,
                    consistency REAL,
                    attack_rate REAL,
                    first_year INTEGER,
                    last_year INTEGER,
                    years_active INTEGER,
                    is_simulated INTEGER,
                    dataset_id TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_rider_name ON mat_rider_summary(name);
                CREATE INDEX IF NOT EXISTS idx_rider_wins ON mat_rider_summary(stage_wins DESC);

                CREATE TABLE IF NOT EXISTS mat_edition_summary (
                    year INTEGER PRIMARY KEY,
                    decade INTEGER,
                    era TEXT,
                    total_distance_km REAL,
                    stages_scheduled INTEGER,
                    stages_completed INTEGER,
                    entrants INTEGER,
                    finishers INTEGER,
                    winner_official_id TEXT,
                    winner_official_name TEXT,
                    winner_original_id TEXT,
                    winner_original_name TEXT,
                    result_amended INTEGER,
                    amended_note TEXT,
                    winner_avg_speed_kmh REAL,
                    rule_set TEXT,
                    team_format TEXT,
                    mountain_stages INTEGER,
                    is_simulated INTEGER
                );

                CREATE TABLE IF NOT EXISTS mat_nation_decade (
                    nationality TEXT,
                    decade INTEGER,
                    stage_wins INTEGER,
                    gc_wins INTEGER,
                    PRIMARY KEY (nationality, decade)
                );

                CREATE TABLE IF NOT EXISTS mat_team_lineage_decade (
                    lineage_id TEXT,
                    team_label TEXT,
                    decade INTEGER,
                    stage_wins INTEGER,
                    gc_top10_entries INTEGER,
                    PRIMARY KEY (lineage_id, decade)
                );

                CREATE TABLE IF NOT EXISTS mat_stage_type_decade (
                    stage_type TEXT,
                    decade INTEGER,
                    stage_count INTEGER,
                    avg_distance_km REAL,
                    avg_speed_kmh REAL,
                    PRIMARY KEY (stage_type, decade)
                );

                CREATE TABLE IF NOT EXISTS mat_provenance (
                    dataset_id TEXT PRIMARY KEY,
                    name TEXT,
                    source_url TEXT,
                    license TEXT,
                    is_simulated INTEGER,
                    row_count INTEGER,
                    editions_count INTEGER,
                    stages_count INTEGER,
                    riders_count INTEGER,
                    year_min INTEGER,
                    year_max INTEGER,
                    ingested_at TEXT,
                    notes TEXT
                );
                """
            )

    def table_exists(self, name: str) -> bool:
        p = self.parquet_dir / name
        return p.exists() and any(p.rglob("*.parquet"))

    def read_parquet(self, name: str, columns: list[str] | None = None, filter_expr: Any | None = None) -> pd.DataFrame:
        if not self.table_exists(name):
            return pd.DataFrame()
        dataset = ds.dataset(str(self.parquet_dir / name), format="parquet", partitioning="hive")
        return dataset.to_table(columns=columns, filter=filter_expr).to_pandas()

    def query_sqlite(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        key = f"sq:{sql}:{json.dumps(params, default=str)}"
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        with self._connect() as conn:
            rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
        self.cache.set(key, rows)
        return rows

    def refresh_materialized_views(self) -> dict[str, int]:
        with self._lock:
            self.cache.clear()
            if not self.table_exists("editions") or not self.table_exists("riders"):
                return {"editions": 0, "riders": 0}

            riders = self.read_parquet("riders").drop_duplicates("rider_id", keep="last")
            teams = self.read_parquet("teams").drop_duplicates("team_id", keep="last")
            editions = self.read_parquet("editions").drop_duplicates("year", keep="last")
            stages = self.read_parquet("stages").drop_duplicates("stage_id", keep="last")
            sres = self.read_parquet("stage_results")
            gc = self.read_parquet("gc_standings")
            jerseys = self.read_parquet("jersey_holders")
            prov = self.read_parquet("data_provenance") if self.table_exists("data_provenance") else pd.DataFrame()

            # Stage results enriched with stage_type & rider nationality
            sr_m = sres.merge(stages[["stage_id", "stage_type"]], on="stage_id", how="left")
            sr_m = sr_m.merge(riders[["rider_id", "nationality"]], on="rider_id", how="left")
            sr_m = sr_m.merge(teams[["team_id", "lineage_id", "name"]].rename(columns={"name": "team_name"}), on="team_id", how="left")

            # Final GC per edition (max stage_number per year)
            last_stage_per_yr = gc.groupby("year")["stage_number"].max().reset_index().rename(columns={"stage_number": "max_s"})
            final_gc = gc.merge(last_stage_per_yr, on="year")
            final_gc = final_gc[final_gc["stage_number"] == final_gc["max_s"]]

            # Jersey day counts per rider
            j_counts = jerseys.groupby(["rider_id", "jersey"]).size().unstack(fill_value=0) if not jerseys.empty else pd.DataFrame()

            rider_rows = []
            sr_grp = sr_m.groupby("rider_id")
            gc_grp = final_gc.groupby("rider_id")

            for r in riders.itertuples(index=False):
                rid = r.rider_id
                if rid in sr_grp.groups:
                    g = sr_grp.get_group(rid)
                    g_fin = g[g["abandoned"] == False]
                    tours_started = int(g["year"].nunique())
                    aband_yrs = set(g[g["abandoned"] == True]["year"].unique())
                    tours_finished = max(0, tours_started - len(aband_yrs))
                    stage_wins = int((g_fin["rank"] == 1).sum())
                    first_yr, last_yr = int(g["year"].min()), int(g["year"].max())
                    yrs_act = max(1, last_yr - first_yr + 1)

                    def _type_strength(st_list: list[str]) -> float:
                        sub = g_fin[g_fin["stage_type"].isin(st_list)]
                        if sub.empty:
                            return 45.0
                        # Map average rank (1..24) to 0-100 score
                        avg_r = float(sub["rank"].mean())
                        return round(float(np.clip(105.0 - avg_r * 4.2, 10.0, 99.0)), 1)

                    m_str = _type_strength(["mountain"])
                    tt_str = _type_strength(["itt", "ttt", "prologue"])
                    sp_str = _type_strength(["flat"])
                    pu_str = _type_strength(["hilly"])
                    top5_rate = float((g_fin["rank"] <= 5).mean()) if len(g_fin) else 0.0
                    top10_rate = float((g_fin["rank"] <= 10).mean()) if len(g_fin) else 0.0
                    cons = round(float(np.clip(top10_rate * 100.0, 5.0, 99.0)), 1)
                    att = round(float(np.clip(top5_rate * 100.0, 2.0, 99.0)), 1)
                else:
                    tours_started = tours_finished = stage_wins = 0
                    first_yr = last_yr = 2000
                    yrs_act = 0
                    m_str = tt_str = sp_str = pu_str = cons = 50.0
                    att = 15.0

                if rid in gc_grp.groups:
                    gg = gc_grp.get_group(rid)
                    gc_w_off = int((gg["rank_official"] == 1).sum())
                    gc_w_orig = int((gg["rank_original"] == 1).sum())
                    gc_pod = int(((gg["rank_official"] >= 1) & (gg["rank_official"] <= 3)).sum())
                    pos_ranks = gg[gg["rank_official"] >= 1]["rank_official"]
                    best_gc = int(pos_ranks.min()) if len(pos_ranks) else 99
                    avg_gc = round(float(pos_ranks.mean()), 2) if len(pos_ranks) else 99.0
                else:
                    gc_w_off = gc_w_orig = gc_pod = 0
                    best_gc, avg_gc = 99, 99.0

                def _j(col: str) -> int:
                    if rid in j_counts.index and col in j_counts.columns:
                        return int(j_counts.loc[rid, col])
                    return 0

                rider_rows.append((
                    rid, r.name, r.aliases, r.birth_date, r.nationality,
                    tours_started, tours_finished, stage_wins, gc_w_off, gc_w_orig, gc_pod,
                    best_gc, avg_gc, _j("yellow"), _j("green"), _j("polka_dot"), _j("white"),
                    m_str, tt_str, sp_str, pu_str, cons, att, first_yr, last_yr, yrs_act,
                    int(bool(r.is_simulated)), r.dataset_id,
                ))

            # Edition mountain stage counts
            mtn_cnt = stages[stages["stage_type"] == "mountain"].groupby("year").size().to_dict()
            ed_rows = [
                (
                    int(e.year), int(e.decade), e.era, float(e.total_distance_km),
                    int(e.stages_scheduled), int(e.stages_completed), int(e.entrants), int(e.finishers),
                    str(e.winner_official_id), str(e.winner_official_name),
                    str(e.winner_original_id), str(e.winner_original_name),
                    int(bool(e.result_amended)), str(e.amended_note),
                    float(e.winner_avg_speed_kmh), str(e.rule_set), str(e.team_format),
                    int(mtn_cnt.get(int(e.year), 0)), int(bool(e.is_simulated)),
                )
                for e in editions.itertuples(index=False)
            ]

            # Nation x Decade
            winners_sr = sr_m[sr_m["rank"] == 1].copy()
            winners_sr["decade"] = (winners_sr["year"] // 10) * 10
            nat_dec = winners_sr.groupby(["nationality", "decade"]).size().reset_index(name="stage_wins")
            gc_win_ed = editions[editions["winner_official_id"] != ""].merge(
                riders[["rider_id", "nationality"]].rename(columns={"rider_id": "winner_official_id"}),
                on="winner_official_id",
                how="left",
            )
            gc_nat_dec = gc_win_ed.groupby(["nationality", "decade"]).size().reset_index(name="gc_wins")
            nat_dec = nat_dec.merge(gc_nat_dec, on=["nationality", "decade"], how="outer").fillna(0)

            # Team lineage x Decade
            sr_m["decade"] = (sr_m["year"] // 10) * 10
            lin_label = teams.groupby("lineage_id")["name"].last().to_dict()
            tl_wins = sr_m[sr_m["rank"] == 1].groupby(["lineage_id", "decade"]).size().reset_index(name="stage_wins")
            fgc_t = final_gc[final_gc["rank_official"].between(1, 10)].merge(teams[["team_id", "lineage_id"]], on="team_id", how="left")
            fgc_t["decade"] = (fgc_t["year"] // 10) * 10
            tl_gc = fgc_t.groupby(["lineage_id", "decade"]).size().reset_index(name="gc_top10_entries")
            tl_dec = tl_wins.merge(tl_gc, on=["lineage_id", "decade"], how="outer").fillna(0)

            # Stage type x Decade
            stages["decade"] = (stages["year"] // 10) * 10
            st_dec = stages.groupby(["stage_type", "decade"], as_index=False).agg(
                stage_count=("stage_id", "count"),
                avg_distance_km=("distance_km", "mean"),
                avg_speed_kmh=("avg_speed_kmh", "mean"),
            )

            with self._connect() as conn:
                conn.execute("DELETE FROM mat_rider_summary")
                conn.executemany("INSERT INTO mat_rider_summary VALUES (" + ",".join(["?"] * 28) + ")", rider_rows)

                conn.execute("DELETE FROM mat_edition_summary")
                conn.executemany("INSERT INTO mat_edition_summary VALUES (" + ",".join(["?"] * 19) + ")", ed_rows)

                conn.execute("DELETE FROM mat_nation_decade")
                conn.executemany(
                    "INSERT INTO mat_nation_decade VALUES (?,?,?,?)",
                    [(str(r.nationality), int(r.decade), int(r.stage_wins), int(r.gc_wins)) for r in nat_dec.itertuples(index=False) if str(r.nationality) != "nan"],
                )

                conn.execute("DELETE FROM mat_team_lineage_decade")
                conn.executemany(
                    "INSERT INTO mat_team_lineage_decade VALUES (?,?,?,?,?)",
                    [(str(r.lineage_id), str(lin_label.get(r.lineage_id, r.lineage_id)), int(r.decade), int(r.stage_wins), int(r.gc_top10_entries)) for r in tl_dec.itertuples(index=False) if str(r.lineage_id) != "nan"],
                )

                conn.execute("DELETE FROM mat_stage_type_decade")
                conn.executemany(
                    "INSERT INTO mat_stage_type_decade VALUES (?,?,?,?,?)",
                    [(str(r.stage_type), int(r.decade), int(r.stage_count), round(float(r.avg_distance_km), 1), round(float(r.avg_speed_kmh), 2)) for r in st_dec.itertuples(index=False)],
                )

                if not prov.empty:
                    prov = prov.drop_duplicates("dataset_id", keep="last")
                    conn.execute("DELETE FROM mat_provenance")
                    conn.executemany(
                        "INSERT INTO mat_provenance VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        [
                            (str(p.dataset_id), str(p.name), str(p.source_url), str(p.license), int(bool(p.is_simulated)),
                             int(p.row_count), int(p.editions_count), int(p.stages_count), int(p.riders_count),
                             int(p.year_min), int(p.year_max), str(p.ingested_at), str(p.notes))
                            for p in prov.itertuples(index=False)
                        ],
                    )

            return {"editions": len(ed_rows), "riders": len(rider_rows), "stages": len(stages)}
