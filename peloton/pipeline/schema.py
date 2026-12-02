"""Canonical 12-table PyArrow schemas and era definitions for Peloton (1903–2026)."""
from __future__ import annotations

import pyarrow as pa

STAGE_TYPES = ["flat", "hilly", "mountain", "itt", "ttt", "prologue"]

WAR_GAP_YEARS = set(range(1915, 1919)) | set(range(1940, 1947))
NATIONAL_TEAM_YEARS = set(range(1930, 1962)) | {1967, 1968}

ERAS = [
    ("Pioneer Era (1903-1914)", 1903, 1914),
    ("Interwar & National Teams (1919-1939)", 1919, 1939),
    ("Post-War Classic Era (1947-1968)", 1947, 1968),
    ("Merckx & Modern Trade Teams (1969-1989)", 1969, 1989),
    ("Global & Radio Era (1990-2009)", 1990, 2009),
    ("Data & High-Speed Modern Era (2010-2026)", 2010, 2026),
]


def year_to_era(year: int) -> str:
    for label, start, end in ERAS:
        if start <= year <= end:
            return label
    return ERAS[-1][0]


SCHEMAS: dict[str, pa.Schema] = {
    "riders": pa.schema([
        ("rider_id", pa.string()),
        ("name", pa.string()),
        ("aliases", pa.string()),
        ("birth_date", pa.string()),
        ("nationality", pa.string()),
        ("is_simulated", pa.bool_()),
        ("dataset_id", pa.string()),
    ]),
    "teams": pa.schema([
        ("team_id", pa.string()),
        ("name", pa.string()),
        ("lineage_id", pa.string()),
        ("country", pa.string()),
        ("team_type", pa.string()),  # national or trade
        ("is_simulated", pa.bool_()),
        ("dataset_id", pa.string()),
    ]),
    "editions": pa.schema([
        ("year", pa.int32()),
        ("decade", pa.int32()),
        ("era", pa.string()),
        ("total_distance_km", pa.float64()),
        ("stages_scheduled", pa.int32()),
        ("stages_completed", pa.int32()),
        ("entrants", pa.int32()),
        ("finishers", pa.int32()),
        ("winner_official_id", pa.string()),
        ("winner_official_name", pa.string()),
        ("winner_original_id", pa.string()),
        ("winner_original_name", pa.string()),
        ("result_amended", pa.bool_()),
        ("amended_note", pa.string()),
        ("winner_avg_speed_kmh", pa.float64()),
        ("rule_set", pa.string()),
        ("team_format", pa.string()),
        ("is_simulated", pa.bool_()),
        ("dataset_id", pa.string()),
    ]),
    "stages": pa.schema([
        ("stage_id", pa.string()),
        ("year", pa.int32()),
        ("stage_number", pa.int32()),
        ("stage_date", pa.string()),
        ("start_city", pa.string()),
        ("finish_city", pa.string()),
        ("stage_type", pa.string()),
        ("distance_km", pa.float64()),
        ("elevation_gain_m", pa.float64()),
        ("max_altitude_m", pa.float64()),
        ("steepest_gradient_pct", pa.float64()),
        ("climbs_last_30km", pa.int32()),
        ("climbs_json", pa.string()),
        ("weather_severity", pa.float64()),  # 0-100 scale
        ("winner_id", pa.string()),
        ("winner_name", pa.string()),
        ("avg_speed_kmh", pa.float64()),
        ("is_rest_day_after", pa.bool_()),
        ("is_simulated", pa.bool_()),
        ("dataset_id", pa.string()),
    ]),
    "stage_results": pa.schema([
        ("stage_id", pa.string()),
        ("year", pa.int32()),
        ("stage_number", pa.int32()),
        ("rider_id", pa.string()),
        ("team_id", pa.string()),
        ("rank", pa.int32()),
        ("time_sec", pa.float64()),
        ("gap_sec", pa.float64()),
        ("abandoned", pa.bool_()),
        ("is_simulated", pa.bool_()),
        ("dataset_id", pa.string()),
    ]),
    "gc_standings": pa.schema([
        ("stage_id", pa.string()),
        ("year", pa.int32()),
        ("stage_number", pa.int32()),
        ("rider_id", pa.string()),
        ("team_id", pa.string()),
        ("rank_official", pa.int32()),
        ("rank_original", pa.int32()),
        ("time_sec", pa.float64()),
        ("gap_to_leader_sec", pa.float64()),
        ("is_simulated", pa.bool_()),
        ("dataset_id", pa.string()),
    ]),
    "classifications": pa.schema([
        ("year", pa.int32()),
        ("classification_type", pa.string()),  # points, mountains, young_rider, team, combativity
        ("winner_id", pa.string()),
        ("winner_name", pa.string()),
        ("score_value", pa.float64()),
        ("is_simulated", pa.bool_()),
        ("dataset_id", pa.string()),
    ]),
    "jersey_holders": pa.schema([
        ("stage_id", pa.string()),
        ("year", pa.int32()),
        ("stage_number", pa.int32()),
        ("jersey", pa.string()),  # yellow, green, polka_dot, white
        ("rider_id", pa.string()),
        ("is_simulated", pa.bool_()),
        ("dataset_id", pa.string()),
    ]),
    "route_geometry": pa.schema([
        ("stage_id", pa.string()),
        ("year", pa.int32()),
        ("coords_json", pa.string()),     # [[lon, lat, elev_m, dist_km], ...]
        ("is_simulated", pa.bool_()),
        ("dataset_id", pa.string()),
    ]),
    "checkpoint_timings": pa.schema([
        ("stage_id", pa.string()),
        ("year", pa.int32()),
        ("checkpoint_km", pa.float64()),
        ("rider_id", pa.string()),
        ("elapsed_sec", pa.float64()),
        ("is_simulated", pa.bool_()),
        ("dataset_id", pa.string()),
    ]),
    "gps_points": pa.schema([
        ("stage_id", pa.string()),
        ("year", pa.int32()),
        ("rider_id", pa.string()),
        ("timestamp_sec", pa.int32()),
        ("lat", pa.float64()),
        ("lon", pa.float64()),
        ("elev_m", pa.float64()),
        ("is_simulated", pa.bool_()),
        ("dataset_id", pa.string()),
    ]),
    "data_provenance": pa.schema([
        ("dataset_id", pa.string()),
        ("name", pa.string()),
        ("source_url", pa.string()),
        ("license", pa.string()),
        ("is_simulated", pa.bool_()),
        ("row_count", pa.int64()),
        ("editions_count", pa.int64()),
        ("stages_count", pa.int64()),
        ("riders_count", pa.int64()),
        ("year_min", pa.int32()),
        ("year_max", pa.int32()),
        ("ingested_at", pa.string()),
        ("notes", pa.string()),
    ]),
}
