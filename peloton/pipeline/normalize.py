"""Normalization, time formatting, derived VAM formula, GPX parsing, and column auto-mapping."""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

STAGE_TYPE_SYNONYMS = {
    "flat": "flat",
    "plain": "flat",
    "sprint": "flat",
    "hilly": "hilly",
    "medium mountain": "hilly",
    "transition": "hilly",
    "puncheur": "hilly",
    "mountain": "mountain",
    "high mountain": "mountain",
    "summit finish": "mountain",
    "itt": "itt",
    "individual time trial": "itt",
    "time trial": "itt",
    "ttt": "ttt",
    "team time trial": "ttt",
    "prologue": "prologue",
}

CANONICAL_UPLOAD_FIELDS = [
    "year", "stage_number", "stage_date", "start_city", "finish_city",
    "stage_type", "distance_km", "elevation_gain_m", "winner_name",
    "winner_nationality", "winner_team", "avg_speed_kmh",
]

FIELD_ALIASES = {
    "year": ["year", "edition", "edition_year", "season"],
    "stage_number": ["stage", "stage_number", "stage_num", "etape"],
    "stage_date": ["date", "stage_date"],
    "start_city": ["origin", "start", "start_city", "departure"],
    "finish_city": ["destination", "finish", "finish_city", "arrival"],
    "stage_type": ["type", "stage_type", "profile"],
    "distance_km": ["distance", "distance_km", "km", "length"],
    "elevation_gain_m": ["elevation", "elevation_gain", "elevation_gain_m", "climbing_m"],
    "winner_name": ["winner", "winner_name", "rider", "rider_name"],
    "winner_nationality": ["winner_country", "nationality", "country"],
    "winner_team": ["team", "winner_team"],
    "avg_speed_kmh": ["avg_speed", "avg_speed_kmh", "speed", "speed_kmh"],
}


def normalize_stage_type(raw: Any) -> str:
    if raw is None:
        return "flat"
    key = re.sub(r"\s+", " ", str(raw).strip().lower())
    if key in STAGE_TYPE_SYNONYMS:
        return STAGE_TYPE_SYNONYMS[key]
    if "team time" in key or "ttt" in key:
        return "ttt"
    if "time trial" in key or "itt" in key:
        return "itt"
    if "prologue" in key:
        return "prologue"
    if "high mountain" in key or "mountain" in key:
        return "mountain"
    if "hill" in key or "medium" in key:
        return "hilly"
    return "flat"


def compute_vam(elevation_gain_m: float, climb_time_sec: float) -> float:
    """Derived climbing rate VAM (metres climbed per hour). Never models watts."""
    if climb_time_sec <= 0 or elevation_gain_m <= 0:
        return 0.0
    return round(float(elevation_gain_m) / (float(climb_time_sec) / 3600.0), 1)


def format_race_time(seconds: float) -> str:
    """Format total race time as h:mm:ss."""
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}"


def format_time_gap(gap_sec: float) -> str:
    """Format time gap as +m:ss (or 0:00 for leader)."""
    s = max(0, int(round(gap_sec)))
    if s == 0:
        return "0:00"
    m, sec = divmod(s, 60)
    return f"+{m}:{sec:02d}"


def auto_suggest_mapping(columns: list[str]) -> dict[str, str]:
    norm = {re.sub(r"[^a-z0-9]+", "_", c.strip().lower()).strip("_"): c for c in columns}
    out: dict[str, str] = {}
    for canon, aliases in FIELD_ALIASES.items():
        for a in aliases:
            if a in norm:
                out[canon] = norm[a]
                break
    return out


def parse_gpx_route(gpx_path: Path) -> dict[str, Any]:
    """Parse an open GPX route file into distance, elevation gain, and coordinate trace."""
    tree = ET.parse(gpx_path)
    root = tree.getroot()
    pts: list[list[float]] = []
    cum_km = 0.0
    elev_gain = 0.0
    prev = None

    def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        r = 6371.0
        p1, p2 = math.radians(lat1), math.radians(lat2)
        dp = math.radians(lat2 - lat1)
        dl = math.radians(lon2 - lon1)
        a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
        return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    for elem in root.iter():
        if elem.tag.endswith("trkpt") or elem.tag.endswith("rtept"):
            lat = float(elem.attrib["lat"])
            lon = float(elem.attrib["lon"])
            ele = 0.0
            for child in elem:
                if child.tag.endswith("ele") and child.text:
                    ele = float(child.text)
                    break
            if prev is not None:
                cum_km += haversine_km(prev[0], prev[1], lat, lon)
                if ele > prev[2]:
                    elev_gain += ele - prev[2]
            prev = (lat, lon, ele)
            pts.append([round(lon, 5), round(lat, 5), round(ele, 1), round(cum_km, 2)])

    return {
        "point_count": len(pts),
        "distance_km": round(cum_km, 2),
        "elevation_gain_m": round(elev_gain, 1),
        "coords": pts,
    }
