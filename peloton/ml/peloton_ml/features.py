"""Chronological pre-stage / pre-race feature builder and edition-based leakage-safe split."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

STAGE_TYPE_IDX = {"flat": 0, "hilly": 1, "mountain": 2, "itt": 3, "ttt": 4, "prologue": 5}

FEATURE_COLUMNS = [
    "pre_gc_rank",
    "pre_gc_gap_min",
    "rider_stage_type_hist",
    "rider_overall_top5_rate",
    "team_strength",
    "rider_age",
    "stage_type_idx",
    "stage_distance_km",
    "stage_elevation_m",
    "stage_difficulty_est",
    "remaining_mtn_km",
    "remaining_tt_km",
    "is_post_rest_day",
    "stage_progress_pct",
]


def build_chronological_features(
    editions_df: pd.DataFrame,
    stages_df: pd.DataFrame,
    stage_results_df: pd.DataFrame,
    gc_df: pd.DataFrame,
    riders_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build strictly pre-stage features chronologically across editions (1903–2026)."""
    stages = stages_df.sort_values(["year", "stage_number"]).reset_index(drop=True)
    sres = stage_results_df[stage_results_df["abandoned"] == False].copy()
    rider_birth = {r.rider_id: int(str(r.birth_date)[:4]) if str(r.birth_date)[:4].isdigit() else 1980 for r in riders_df.itertuples(index=False)}

    # Precompute remaining mountain/TT km per (year, stage_number)
    rem_mtn: dict[tuple[int, int], float] = {}
    rem_tt: dict[tuple[int, int], float] = {}
    max_s_by_yr = stages.groupby("year")["stage_number"].max().to_dict()
    for yr, g in stages.groupby("year"):
        g = g.sort_values("stage_number")
        mtn_after = 0.0
        tt_after = 0.0
        for row in reversed(list(g.itertuples(index=False))):
            rem_mtn[(int(yr), int(row.stage_number))] = round(mtn_after, 1)
            rem_tt[(int(yr), int(row.stage_number))] = round(tt_after, 1)
            if row.stage_type == "mountain":
                mtn_after += float(row.distance_km)
            elif row.stage_type in ("itt", "ttt"):
                tt_after += float(row.distance_km)

    # Index pre-stage GC standings (stage_number - 1)
    gc_prev_map: dict[tuple[int, int, str], tuple[int, float]] = {}
    for r in gc_df.itertuples(index=False):
        gc_prev_map[(int(r.year), int(r.stage_number), str(r.rider_id))] = (int(r.rank_original), float(r.gap_to_leader_sec))

    # Final GC top-3 (podium) target per (year, rider_id)
    final_gc_podium: set[tuple[int, str]] = set()
    for yr, g in gc_df.groupby("year"):
        ms = int(g["stage_number"].max())
        top3 = g[(g["stage_number"] == ms) & (g["rank_original"] <= 3)]
        for rid in top3["rider_id"]:
            final_gc_podium.add((int(yr), str(rid)))

    # Running chronological rider history (updated ONLY AFTER emitting features for stage)
    rider_hist: dict[str, dict[str, Any]] = {}
    sres_by_stage = sres.groupby("stage_id")

    rows: list[dict[str, Any]] = []
    for st in stages.itertuples(index=False):
        if st.stage_id not in sres_by_stage.groups:
            continue
        yr = int(st.year)
        snum = int(st.stage_number)
        stype = str(st.stage_type)
        diff_est = min(100.0, 0.15 * float(st.distance_km) + 0.012 * float(st.elevation_gain_m) + 2.5 * float(st.steepest_gradient_pct))
        prog = snum / max(1, max_s_by_yr.get(yr, 21))

        g_res = sres_by_stage.get_group(st.stage_id)
        for rr in g_res.itertuples(index=False):
            rid = str(rr.rider_id)
            h = rider_hist.setdefault(rid, {"top5": 0, "starts": 0, "by_type": {}})
            t_list = h["by_type"].get(stype, [])
            type_hist = float(np.mean(t_list)) if t_list else 12.0
            top5_rate = (h["top5"] / h["starts"]) if h["starts"] > 0 else 0.15

            pre_rank, pre_gap = gc_prev_map.get((yr, snum - 1, rid), (12, 0.0))
            age = max(19, min(42, yr - rider_birth.get(rid, yr - 26)))

            rows.append({
                "stage_id": st.stage_id,
                "year": yr,
                "decade": (yr // 10) * 10,
                "stage_number": snum,
                "rider_id": rid,
                "pre_gc_rank": float(pre_rank),
                "pre_gc_gap_min": round(pre_gap / 60.0, 2),
                "rider_stage_type_hist": round(type_hist, 2),
                "rider_overall_top5_rate": round(top5_rate, 4),
                "team_strength": round(float(np.clip(1.0 - (pre_rank / 30.0), 0.1, 1.0)), 3),
                "rider_age": float(age),
                "stage_type_idx": float(STAGE_TYPE_IDX.get(stype, 0)),
                "stage_distance_km": float(st.distance_km),
                "stage_elevation_m": float(st.elevation_gain_m),
                "stage_difficulty_est": round(diff_est, 1),
                "remaining_mtn_km": rem_mtn.get((yr, snum), 0.0),
                "remaining_tt_km": rem_tt.get((yr, snum), 0.0),
                "is_post_rest_day": 1.0 if snum in (10, 16) else 0.0,
                "stage_progress_pct": round(prog, 3),
                "target_stage_top5": 1 if int(rr.rank) <= 5 else 0,
                "target_gc_podium": 1 if (yr, rid) in final_gc_podium else 0,
            })

        # Update rider history AFTER stage completes
        for rr in g_res.itertuples(index=False):
            h = rider_hist[str(rr.rider_id)]
            h["starts"] += 1
            if int(rr.rank) <= 5:
                h["top5"] += 1
            h["by_type"].setdefault(stype, []).append(int(rr.rank))

    return pd.DataFrame(rows)


def edition_based_split(feat_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Strict chronological split by edition year (zero shuffling, zero leakage)."""
    yrs = sorted(feat_df["year"].unique())
    fwd_2026 = feat_df[feat_df["year"] == 2026].copy()
    hist_yrs = [y for y in yrs if y < 2026]
    n = len(hist_yrs)
    tr_end = int(n * 0.70)
    va_end = int(n * 0.85)
    tr_yrs = set(hist_yrs[:tr_end])
    va_yrs = set(hist_yrs[tr_end:va_end])
    te_yrs = set(hist_yrs[va_end:])

    train_df = feat_df[feat_df["year"].isin(tr_yrs)].copy()
    val_df = feat_df[feat_df["year"].isin(va_yrs)].copy()
    test_df = feat_df[feat_df["year"].isin(te_yrs)].copy()
    assert_no_edition_leakage(train_df, val_df, test_df, fwd_2026)
    return train_df, val_df, test_df, fwd_2026


def assert_no_edition_leakage(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, fwd_df: pd.DataFrame) -> None:
    if len(train_df) and len(val_df):
        assert int(train_df["year"].max()) < int(val_df["year"].min()), "Leakage: train overlaps validation editions!"
    if len(val_df) and len(test_df):
        assert int(val_df["year"].max()) < int(test_df["year"].min()), "Leakage: validation overlaps test editions!"
    if len(test_df) and len(fwd_df):
        assert int(test_df["year"].max()) < int(fwd_df["year"].min()), "Leakage: test overlaps 2026 forward editions!"
