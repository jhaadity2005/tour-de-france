"""Peloton Analytics Service powering Overview, Editions/Stages, Riders, Compare & Dominance."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from backend.db.engine import PelotonEngine
from peloton_ml.fuzzy import PelotonFuzzyEngine
from pipeline.normalize import compute_vam, format_race_time, format_time_gap


class PelotonAnalyticsService:
    def __init__(self, engine: PelotonEngine, fuzzy: PelotonFuzzyEngine):
        self.engine = engine
        self.fuzzy = fuzzy

    def get_overview(self) -> dict[str, Any]:
        cached = self.engine.cache.get("peloton_overview")
        if cached is not None:
            return cached

        eds = self.engine.query_sqlite("SELECT * FROM mat_edition_summary ORDER BY year ASC")
        prov = self.engine.query_sqlite("SELECT * FROM mat_provenance ORDER BY ingested_at DESC")
        top_riders = self.engine.query_sqlite(
            "SELECT rider_id, name, nationality, tours_started, stage_wins, gc_wins_official, gc_podiums, yellow_days, is_simulated "
            "FROM mat_rider_summary ORDER BY gc_wins_official DESC, stage_wins DESC LIMIT 10"
        )
        r_tot = self.engine.query_sqlite("SELECT COUNT(*) AS c FROM mat_rider_summary")[0]["c"]
        tot_rows = sum(int(p["row_count"]) for p in prov)
        sim_rows = sum(int(p["row_count"]) for p in prov if int(p["is_simulated"]) == 1)
        sim_pct = round((sim_rows / max(1, tot_rows)) * 100.0, 1)

        ed_2026 = next((e for e in eds if e["year"] == 2026), None)
        status_2026 = None
        if ed_2026 and ed_2026["stages_completed"] < ed_2026["stages_scheduled"]:
            status_2026 = f"2026 edition: {ed_2026['stages_completed']} of {ed_2026['stages_scheduled']} stages"

        payload = {
            "hero_stats": {
                "editions": len(eds),
                "stages": sum(int(e["stages_completed"]) for e in eds),
                "riders": int(r_tot),
                "km_raced": round(sum(float(e["total_distance_km"]) for e in eds), 0),
                "year_min": eds[0]["year"] if eds else 1903,
                "year_max": eds[-1]["year"] if eds else 2026,
            },
            "status_2026": status_2026,
            "war_gaps": [{"label": "WWI (1915–1918)", "start": 1915, "end": 1918}, {"label": "WWII (1940–1946)", "start": 1940, "end": 1946}],
            "data_health": {
                "total_rows": tot_rows, "datasets_count": len(prov),
                "last_ingest": prov[0]["ingested_at"] if prov else None,
                "simulated_share_pct": sim_pct, "real_share_pct": round(100.0 - sim_pct, 1),
                "engine": self.engine.backend_name,
            },
            "editions_timeline": [
                {"year": e["year"], "speed": e["winner_avg_speed_kmh"], "distance_km": e["total_distance_km"], "mountain_stages": e["mountain_stages"], "result_amended": bool(e["result_amended"]), "team_format": e["team_format"]}
                for e in eds
            ],
            "top_riders": top_riders,
            "provenance": prov,
        }
        self.engine.cache.set("peloton_overview", payload)
        return payload

    def search_global(self, q: str) -> dict[str, Any]:
        ql = f"%{q.strip().lower()}%"
        riders = self.engine.query_sqlite(
            "SELECT rider_id, name, nationality, stage_wins, gc_wins_official FROM mat_rider_summary WHERE LOWER(name) LIKE ? ORDER BY gc_wins_official DESC, stage_wins DESC LIMIT 8",
            (ql,),
        )
        editions = self.engine.query_sqlite(
            "SELECT year, winner_official_name, total_distance_km FROM mat_edition_summary WHERE CAST(year AS TEXT) LIKE ? OR LOWER(winner_official_name) LIKE ? ORDER BY year DESC LIMIT 6",
            (ql, ql),
        )
        return {"riders": riders, "editions": editions}

    def list_editions(self) -> list[dict[str, Any]]:
        return self.engine.query_sqlite("SELECT * FROM mat_edition_summary ORDER BY year DESC")

    def get_edition_detail(self, year: int, classification_mode: str = "official") -> dict[str, Any] | None:
        eds = self.engine.query_sqlite("SELECT * FROM mat_edition_summary WHERE year = ?", (year,))
        if not eds:
            return None
        ed = dict(eds[0])
        stages = self.engine.read_parquet("stages")
        st_yr = stages[stages["year"] == year].sort_values("stage_number").copy()
        gc = self.engine.read_parquet("gc_standings")
        gc_yr = gc[gc["year"] == year].copy()
        cls_df = self.engine.read_parquet("classifications")
        cls_yr = cls_df[cls_df["year"] == year].to_dict(orient="records") if not cls_df.empty else []
        riders_map = {r["rider_id"]: r for r in self.engine.query_sqlite("SELECT rider_id, name, nationality FROM mat_rider_summary")}

        # Compute Fuzzy Stage Difficulty Index per stage
        stage_list = []
        for s in st_yr.itertuples(index=False):
            fz = self.fuzzy.evaluate_stage_difficulty({
                "distance_km": float(s.distance_km), "elevation_gain_m": float(s.elevation_gain_m),
                "steepest_grad": float(s.steepest_gradient_pct), "climbs_last_30km": int(s.climbs_last_30km),
                "race_fatigue": int(s.stage_number), "weather": float(s.weather_severity),
            })
            stage_list.append({
                "stage_id": s.stage_id, "stage_number": int(s.stage_number), "stage_date": s.stage_date,
                "start_city": s.start_city, "finish_city": s.finish_city, "stage_type": s.stage_type,
                "distance_km": float(s.distance_km), "elevation_gain_m": float(s.elevation_gain_m),
                "max_altitude_m": float(s.max_altitude_m), "steepest_gradient_pct": float(s.steepest_gradient_pct),
                "winner_id": s.winner_id, "winner_name": s.winner_name, "avg_speed_kmh": float(s.avg_speed_kmh),
                "difficulty_score": round(fz["score"], 1), "difficulty_class": fz["difficulty_class"],
            })

        # Final GC table + GC story (stage-by-stage gaps for top 6 riders)
        rank_col = "rank_original" if classification_mode == "original" else "rank_official"
        gc_story, final_gc = [], []
        if not gc_yr.empty:
            max_s = int(gc_yr["stage_number"].max())
            fin = gc_yr[gc_yr["stage_number"] == max_s].sort_values([rank_col, "time_sec"])
            for r in fin.head(15).itertuples(index=False):
                rm = riders_map.get(r.rider_id, {})
                final_gc.append({
                    "rank": int(getattr(r, rank_col)), "rank_official": int(r.rank_official), "rank_original": int(r.rank_original),
                    "rider_id": r.rider_id, "name": rm.get("name", r.rider_id), "nationality": rm.get("nationality", ""),
                    "time_str": format_race_time(float(r.time_sec)), "gap_str": format_time_gap(float(r.gap_to_leader_sec)),
                    "gap_sec": float(r.gap_to_leader_sec),
                })
            top6_ids = [r["rider_id"] for r in final_gc[:6]]
            for rid in top6_ids:
                rg = gc_yr[gc_yr["rider_id"] == rid].sort_values("stage_number")
                gc_story.append({
                    "rider_id": rid, "name": riders_map.get(rid, {}).get("name", rid),
                    "series": [{"stage": int(x.stage_number), "gap_min": round(float(x.gap_to_leader_sec) / 60.0, 2), "rank": int(getattr(x, rank_col))} for x in rg.itertuples(index=False)],
                })

        return {
            "edition": ed, "classification_mode": classification_mode,
            "stages": stage_list, "final_gc": final_gc, "gc_story": gc_story, "classifications": cls_yr,
        }

    def get_stage_detail(self, stage_id: str) -> dict[str, Any] | None:
        stages = self.engine.read_parquet("stages")
        st_rows = stages[stages["stage_id"] == stage_id]
        if st_rows.empty:
            return None
        s = st_rows.iloc[0].to_dict()
        s["climbs"] = json.loads(s.get("climbs_json") or "[]")
        fz = self.fuzzy.evaluate_stage_difficulty({
            "distance_km": float(s["distance_km"]), "elevation_gain_m": float(s["elevation_gain_m"]),
            "steepest_grad": float(s["steepest_gradient_pct"]), "climbs_last_30km": int(s["climbs_last_30km"]),
            "race_fatigue": int(s["stage_number"]), "weather": float(s["weather_severity"]),
        })
        # Route geometry (fallback synthetic trace if absent for early year)
        routes = self.engine.read_parquet("route_geometry")
        r_match = routes[routes["stage_id"] == stage_id] if not routes.empty else pd.DataFrame()
        coords = json.loads(r_match.iloc[0]["coords_json"]) if not r_match.empty else [
            [round(1.5 + 0.12 * i, 4), round(45.0 + 0.08 * np.sin(i / 4), 4), round(220 + float(s["elevation_gain_m"]) * 0.25 * (np.sin(i / 6) ** 2), 1), round(float(s["distance_km"]) * i / 25, 1)]
            for i in range(26)
        ]

        # Stage results + derived VAM on mountain climbs
        sres = self.engine.read_parquet("stage_results")
        sr_st = sres[(sres["stage_id"] == stage_id) & (sres["abandoned"] == False)].sort_values("rank").head(20)
        riders_map = {r["rider_id"]: r for r in self.engine.query_sqlite("SELECT rider_id, name, nationality FROM mat_rider_summary")}
        results = []
        for r in sr_st.itertuples(index=False):
            rm = riders_map.get(r.rider_id, {})
            vam = compute_vam(float(s["elevation_gain_m"]) * 0.45, float(r.time_sec) * 0.35) if s["stage_type"] == "mountain" else None
            results.append({
                "rank": int(r.rank), "rider_id": r.rider_id, "name": rm.get("name", r.rider_id), "nationality": rm.get("nationality", ""),
                "time_str": format_race_time(float(r.time_sec)), "gap_str": format_time_gap(float(r.gap_sec)),
                "derived_vam_mh": vam,
            })

        return {"stage": s, "difficulty": fz, "route_coords": coords, "results": results}

    def list_riders(self, q: str = "", nationality: str = "", sort_by: str = "stage_wins", page: int = 1, page_size: int = 25) -> dict[str, Any]:
        order_map = {"stage_wins": "stage_wins DESC", "gc_wins": "gc_wins_official DESC, stage_wins DESC", "yellow_days": "yellow_days DESC", "name": "name ASC"}
        where, params = ["1=1"], []
        if q.strip():
            where.append("LOWER(name) LIKE ?")
            params.append(f"%{q.strip().lower()}%")
        if nationality.strip():
            where.append("nationality = ?")
            params.append(nationality.strip())
        w_sql = " AND ".join(where)
        total = self.engine.query_sqlite(f"SELECT COUNT(*) AS c FROM mat_rider_summary WHERE {w_sql}", tuple(params))[0]["c"]
        rows = self.engine.query_sqlite(
            f"SELECT * FROM mat_rider_summary WHERE {w_sql} ORDER BY {order_map.get(sort_by, 'stage_wins DESC')} LIMIT ? OFFSET ?",
            tuple(params + [page_size, max(0, (page - 1) * page_size)]),
        )
        return {"total": int(total), "page": page, "page_size": page_size, "items": rows}

    def get_rider_detail(self, rider_id: str) -> dict[str, Any] | None:
        rows = self.engine.query_sqlite("SELECT * FROM mat_rider_summary WHERE rider_id = ?", (rider_id,))
        if not rows:
            return None
        r = dict(rows[0])
        fz = self.fuzzy.evaluate_rider_type({
            "mountain": float(r["mountain_strength"]), "tt": float(r["tt_strength"]),
            "sprint": float(r["sprint_strength"]), "puncheur": float(r["puncheur_strength"]),
            "consistency": float(r["consistency"]),
        })
        sres = self.engine.read_parquet("stage_results")
        stages = self.engine.read_parquet("stages")
        gc = self.engine.read_parquet("gc_standings")
        r_sr = sres[sres["rider_id"] == rider_id].merge(stages[["stage_id", "stage_type", "start_city", "finish_city"]], on="stage_id", how="left")
        r_gc = gc[gc["rider_id"] == rider_id]

        # Career timeline by edition
        timeline = []
        for yr, g in r_sr.groupby("year"):
            ab = bool(g["abandoned"].any())
            wins = int((g["rank"] == 1).sum())
            gg = r_gc[r_gc["year"] == yr].sort_values("stage_number")
            fin_rank = int(gg.iloc[-1]["rank_official"]) if (not gg.empty and not ab) else None
            timeline.append({"year": int(yr), "stage_wins": wins, "gc_rank": fin_rank, "abandoned": ab})
        timeline.sort(key=lambda x: x["year"])

        # Stage-type strength heatmap
        st_heat = [
            {"type": "Flat", "score": r["sprint_strength"]},
            {"type": "Hilly", "score": r["puncheur_strength"]},
            {"type": "Mountain", "score": r["mountain_strength"]},
            {"type": "Time Trial", "score": r["tt_strength"]},
        ]
        fin_sr = r_sr[r_sr["abandoned"] == False]
        best_stage = fin_sr.sort_values(["rank", "gap_sec"]).head(1).to_dict(orient="records")[0] if not fin_sr.empty else None
        worst_stage = fin_sr.sort_values(["gap_sec", "rank"], ascending=False).head(1).to_dict(orient="records")[0] if not fin_sr.empty else None

        return {"rider": r, "fuzzy_type": fz, "career_timeline": timeline, "stage_type_profile": st_heat, "best_stage": best_stage, "worst_stage": worst_stage}

    def compare_riders(self, rider_ids: list[str]) -> dict[str, Any]:
        ids = [x.strip() for x in rider_ids if x.strip()][:4]
        details = [self.get_rider_detail(rid) for rid in ids]
        details = [d for d in details if d is not None]
        if not details:
            return {"riders": []}

        radar_metrics = ["Stage Wins", "GC Podiums", "Mountain", "Time Trial", "Sprint", "Consistency", "Attack Rate", "Longevity"]
        radar_series = []
        for d in details:
            r = d["rider"]
            radar_series.append({
                "rider_id": r["rider_id"], "name": r["name"],
                "values": [
                    min(100, round(r["stage_wins"] * 5.0, 1)), min(100, round(r["gc_podiums"] * 18.0, 1)),
                    r["mountain_strength"], r["tt_strength"], r["sprint_strength"],
                    r["consistency"], r["attack_rate"], min(100, round(r["years_active"] * 9.0, 1)),
                ],
            })

        # Shared editions H2H + stage-type waterfall
        h2h = []
        if len(details) >= 2:
            t1 = {e["year"]: e["gc_rank"] for e in details[0]["career_timeline"] if e["gc_rank"]}
            t2 = {e["year"]: e["gc_rank"] for e in details[1]["career_timeline"] if e["gc_rank"]}
            for yr in sorted(set(t1) & set(t2)):
                h2h.append({"year": yr, "rank_a": t1[yr], "rank_b": t2[yr], "delta": t2[yr] - t1[yr]})

        # Derived VAM scatter sample from mountain stages (badged Estimated, derived)
        stages = self.engine.read_parquet("stages")
        mtn = stages[stages["stage_type"] == "mountain"].tail(60)
        vam_scatter = [
            {"stage_id": s.stage_id, "year": int(s.year), "gradient_pct": float(s.steepest_gradient_pct), "derived_vam_mh": compute_vam(float(s.elevation_gain_m) * 0.45, ((float(s.distance_km) / max(15.0, float(s.avg_speed_kmh))) * 3600.0) * 0.35)}
            for s in mtn.itertuples(index=False)
        ]

        # Speed by decade box plot
        eds = self.engine.query_sqlite("SELECT decade, winner_avg_speed_kmh FROM mat_edition_summary ORDER BY decade ASC")
        dec_speeds: dict[int, list[float]] = {}
        for e in eds:
            dec_speeds.setdefault(int(e["decade"]), []).append(float(e["winner_avg_speed_kmh"]))

        return {
            "riders": [d["rider"] for d in details],
            "radar": {"metrics": radar_metrics, "series": radar_series},
            "h2h_shared": h2h,
            "vam_scatter": vam_scatter,
            "speed_by_decade": [{"decade": f"{dec}s", "speeds": vals} for dec, vals in sorted(dec_speeds.items())],
            "waterfall": [
                {"stage_type": st, "delta_score": round(details[0]["rider"][col] - (details[1]["rider"][col] if len(details) > 1 else 50.0), 1)}
                for st, col in (("Mountain", "mountain_strength"), ("Time Trial", "tt_strength"), ("Hilly", "puncheur_strength"), ("Flat/Sprint", "sprint_strength"))
            ],
        }

    def get_dominance(self, mode: str = "normalized") -> dict[str, Any]:
        nat_dec = self.engine.query_sqlite("SELECT * FROM mat_nation_decade ORDER BY decade ASC")
        team_dec = self.engine.query_sqlite("SELECT * FROM mat_team_lineage_decade ORDER BY decade ASC")
        st_dec = self.engine.query_sqlite("SELECT * FROM mat_stage_type_decade ORDER BY decade ASC")
        riders = self.engine.query_sqlite("SELECT * FROM mat_rider_summary ORDER BY gc_wins_official DESC, stage_wins DESC LIMIT 25")

        # Dominance Index = 0.35 GC + 0.30 Stage Wins + 0.20 Yellow Days + 0.15 Consistency
        for r in riders:
            raw = 0.35 * min(100, r["gc_wins_official"] * 22 + r["gc_podiums"] * 10) + 0.30 * min(100, r["stage_wins"] * 4.5) + 0.20 * min(100, r["yellow_days"] * 1.8) + 0.15 * r["consistency"]
            r["dominance_raw"] = round(raw, 1)
        mx = max((r["dominance_raw"] for r in riders), default=1.0)
        for r in riders:
            r["dominance_normalized"] = round((r["dominance_raw"] / max(1e-6, mx)) * 100.0, 1)
            r["dominance_score"] = r["dominance_normalized"] if mode == "normalized" else r["dominance_raw"]
        riders.sort(key=lambda x: -x["dominance_score"])
        return {"mode": mode, "nation_decade": nat_dec, "team_lineage_decade": team_dec, "stage_type_decade": st_dec, "top_dominant_riders": riders[:15]}
