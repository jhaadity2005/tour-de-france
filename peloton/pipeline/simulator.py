"""Seeded, documented Tour de France (1903–2026) dataset & telemetry simulator.

Respects real historical structure:
- No editions during 1915–1918 (WWI) or 1940–1946 (WWII)
- National teams in 1930–1961 and 1967–1968; trade teams otherwise
- Official vs originally recorded GC classifications (e.g., 1999–2005 officially vacant,
  plus documented reallocations in 1904, 2006, 2010)
- 2026 edition with configurable stage completeness (`2026 edition: N of 21 stages`)
- Every row carries `is_simulated=True` so the UI always badges simulated data honestly.
"""
from __future__ import annotations

import json
import math
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from pipeline.identity import resolve_team_lineage
from pipeline.schema import NATIONAL_TEAM_YEARS, WAR_GAP_YEARS, year_to_era

SIM_DATASET_ID = "sim_peloton_1903_2026_v1"

AMENDED_EDITIONS = {
    1904: ("Official title reallocated after post-race disqualifications", False),
    1999: ("1999–2005 GC titles officially vacated by the UCI in 2012", True),
    2000: ("1999–2005 GC titles officially vacated by the UCI in 2012", True),
    2001: ("1999–2005 GC titles officially vacated by the UCI in 2012", True),
    2002: ("1999–2005 GC titles officially vacated by the UCI in 2012", True),
    2003: ("1999–2005 GC titles officially vacated by the UCI in 2012", True),
    2004: ("1999–2005 GC titles officially vacated by the UCI in 2012", True),
    2005: ("1999–2005 GC titles officially vacated by the UCI in 2012", True),
    2006: ("Official title reallocated following post-race ruling", False),
    2010: ("Official title reallocated following post-race ruling", False),
}

FRENCH_CITIES = [
    ("Paris", 48.8566, 2.3522), ("Lyon", 45.7640, 4.8357), ("Marseille", 43.2965, 5.3698),
    ("Bordeaux", 44.8378, -0.5792), ("Toulouse", 43.6047, 1.4442), ("Nice", 43.7102, 7.2620),
    ("Grenoble", 45.1885, 5.7245), ("Pau", 43.2951, -0.3708), ("Lille", 50.6292, 3.0573),
    ("Nantes", 47.2184, -1.5536), ("Strasbourg", 48.5734, 7.7521), ("Montpellier", 43.6108, 3.8767),
    ("Brest", 48.3904, -4.4861), ("Alpe d'Huez", 45.0924, 6.0699), ("Col du Galibier", 45.0641, 6.4078),
    ("Col du Tourmalet", 42.9083, 0.1450), ("Mont Ventoux", 44.1741, 5.2787), ("Annecy", 45.8992, 6.1294),
    ("Roubaix", 50.6927, 3.1778), ("Saint-Etienne", 45.4397, 4.3872), ("Gap", 44.5596, 6.0798),
]

CLIMBS_CATALOG = [
    ("Col du Galibier", "HC", 2642, 17.7, 6.9),
    ("Col du Tourmalet", "HC", 2115, 19.0, 7.4),
    ("Alpe d'Huez", "HC", 1850, 13.8, 8.1),
    ("Mont Ventoux", "HC", 1910, 21.5, 7.5),
    ("Col de l'Izoard", "HC", 2360, 14.1, 7.3),
    ("Col d'Aubisque", "HC", 1709, 16.6, 7.2),
    ("Col de la Madeleine", "HC", 1993, 19.2, 7.9),
    ("Col du Telegraph", "1", 1566, 11.9, 7.1),
    ("Col de Peyresourde", "1", 1569, 13.2, 7.0),
    ("Puy Mary", "1", 1589, 5.4, 8.1),
    ("Cote de Domancy", "2", 810, 2.5, 9.4),
    ("Cote de la Croix-Neuve", "2", 1055, 3.0, 10.2),
]

NATIONS = ["France", "Belgium", "Spain", "Italy", "Netherlands", "United Kingdom", "Slovenia", "Denmark", "Colombia", "United States", "Germany", "Australia", "Switzerland", "Luxembourg"]
TRADE_TEAMS = [
    ("Team Sky", "United Kingdom"), ("INEOS Grenadiers", "United Kingdom"),
    ("Jumbo-Visma", "Netherlands"), ("Team Visma-Lease a Bike", "Netherlands"),
    ("UAE Team Emirates", "United Arab Emirates"), ("Movistar Team", "Spain"),
    ("Soudal Quick-Step", "Belgium"), ("Peugeot", "France"),
    ("Renault-Elf", "France"), ("Banesto", "Spain"),
    ("US Postal Service", "United States"), ("Rabobank", "Netherlands"),
    ("FDJ-Suez", "France"), ("Lidl-Trek", "United States"),
]

FIRST_NAMES = ["Henri", "Jacques", "Lucien", "Eddy", "Bernard", "Miguel", "Laurent", "Marco", "Alejandro", "Thibaut", "Tadej", "Jonas", "Remco", "Wout", "Mathieu", "Julian", "Romain", "Egan", "Geraint", "Chris", "Primož", "Richard", "Nairo", "Vincenzo", "Fabio", "Gino", "Fausto", "Louison", "Charly", "Greg", "Stephen", "Pedro", "Jan", "Alberto", "Cadel", "Bradley", "Peter", "Mark", "Erik", "Robbie"]
LAST_NAMES = ["Moreau", "Laurent", "Delacroix", "Peeters", "Vermeulen", "Bianchi", "Rossi", "Garcia", "Fernandez", "Vandenberg", "Keller", "Nielsen", "Novak", "Kowalski", "Dupont", "Lefevre", "Mercier", "Rousseau", "Castillo", "Romero", "De Vries", "Bakker", "Jensen", "Sorensen", "Kovac", "Horvat", "Gallagher", "Bennett", "Davies", "Evans", "Schmidt", "Weber", "Fischer", "Lindqvist", "Mendez", "Vargas", "Conti", "Ferrari", "Moretti", "Blanchard"]


def generate_simulated_peloton_dataset(
    seed: int = 42,
    n_riders: int = 320,
    stages_per_edition_modern: int = 12,  # Compact yet complete per edition (21 in 2020-2026)
    edition_2026_completed_stages: int = 18,  # Demonstrates "2026 edition: 18 of 21 stages" badge
) -> dict[str, pd.DataFrame]:
    """Generate a chronologically coherent 1903–2026 Tour de France simulated dataset."""
    rng = np.random.default_rng(seed)

    # 1. Teams
    teams_rows = []
    team_ids_trade = []
    team_ids_nat = []
    for idx, (tname, tcountry) in enumerate(TRADE_TEAMS, 1):
        tid = f"t_tr_{idx:03d}"
        team_ids_trade.append(tid)
        teams_rows.append({
            "team_id": tid, "name": tname, "lineage_id": resolve_team_lineage(tname),
            "country": tcountry, "team_type": "trade", "is_simulated": True, "dataset_id": SIM_DATASET_ID,
        })
    for idx, nat in enumerate(NATIONS[:8], 1):
        tid = f"t_nat_{idx:03d}"
        team_ids_nat.append((tid, nat))
        teams_rows.append({
            "team_id": tid, "name": f"{nat} National", "lineage_id": resolve_team_lineage(nat),
            "country": nat, "team_type": "national", "is_simulated": True, "dataset_id": SIM_DATASET_ID,
        })

    # 2. Riders spanning 1903–2026 with realistic archetype traits
    riders_rows = []
    rider_meta: dict[str, dict[str, Any]] = {}
    used_names: set[str] = set()
    archetypes = ["climber", "sprinter", "tt", "puncheur", "all_rounder"]

    for i in range(1, n_riders + 1):
        while True:
            name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
            if name not in used_names:
                used_names.add(name)
                break
        # Distribute debut years across valid racing eras
        debut_yr = int(rng.integers(1903, 2024))
        while debut_yr in WAR_GAP_YEARS:
            debut_yr += 1
        birth_yr = debut_yr - int(rng.integers(20, 25))
        retire_yr = min(2026, debut_yr + int(rng.integers(5, 13)))
        nat = str(rng.choice(NATIONS, p=[0.22, 0.14, 0.12, 0.12, 0.08, 0.06, 0.05, 0.04, 0.04, 0.04, 0.03, 0.02, 0.02, 0.02]))
        arch = str(rng.choice(archetypes, p=[0.24, 0.20, 0.16, 0.18, 0.22]))
        gc_talent = float(rng.normal(76 if arch in ("all_rounder", "climber") else 62, 10))
        if i % 24 == 0:
            gc_talent += 14.0  # Generational multi-Tour champion

        rid = f"r_{i:04d}"
        riders_rows.append({
            "rider_id": rid, "name": name, "aliases": json.dumps([f"{name.split()[0][0]}. {name.split()[1]}"]),
            "birth_date": f"{birth_yr:04d}-{int(rng.integers(1,13)):02d}-{int(rng.integers(1,28)):02d}",
            "nationality": nat, "is_simulated": True, "dataset_id": SIM_DATASET_ID,
        })
        rider_meta[rid] = {
            "name": name, "nationality": nat, "birth_yr": birth_yr,
            "debut_yr": debut_yr, "retire_yr": retire_yr, "arch": arch,
            "climb": float(np.clip(rng.normal(86 if arch == "climber" else (78 if arch == "all_rounder" else 52), 9), 25, 99)),
            "sprint": float(np.clip(rng.normal(88 if arch == "sprinter" else 48, 10), 20, 99)),
            "tt": float(np.clip(rng.normal(86 if arch == "tt" else (78 if arch == "all_rounder" else 55), 9), 25, 99)),
            "punch": float(np.clip(rng.normal(85 if arch == "puncheur" else (74 if arch == "all_rounder" else 56), 9), 25, 99)),
            "consistency": float(np.clip(rng.normal(76, 11), 35, 98)),
            "gc_talent": gc_talent,
        }

    # 3. Simulate Editions (1903–2026 skipping war years)
    editions_rows, stages_rows, stage_res_rows, gc_rows = [], [], [], []
    class_rows, jersey_rows, route_rows, cp_rows, gps_rows = [], [], [], [], []

    for yr in range(1903, 2027):
        if yr in WAR_GAP_YEARS:
            continue

        is_nat_era = yr in NATIONAL_TEAM_YEARS
        era = year_to_era(yr)
        n_sched = 6 if yr <= 1904 else (21 if yr >= 2015 else stages_per_edition_modern)
        n_comp = edition_2026_completed_stages if yr == 2026 else n_sched

        active_riders = [rid for rid, m in rider_meta.items() if m["debut_yr"] <= yr <= m["retire_yr"]]
        if len(active_riders) < 16:
            # Pad with closest-era riders so early editions have full peloton
            active_riders = sorted(rider_meta.keys(), key=lambda r: abs(rider_meta[r]["debut_yr"] - yr))[:22]
        else:
            active_riders = list(rng.choice(active_riders, size=min(24, len(active_riders)), replace=False))

        # Assign teams for this edition
        rider_team: dict[str, str] = {}
        for idx_r, rid in enumerate(active_riders):
            if is_nat_era:
                nat_match = next((tid for tid, n in team_ids_nat if n == rider_meta[rid]["nationality"]), team_ids_nat[idx_r % len(team_ids_nat)][0])
                rider_team[rid] = nat_match
            else:
                rider_team[rid] = team_ids_trade[idx_r % len(team_ids_trade)]

        # Historical speed progression: ~25.5 km/h in 1903 -> ~42.5 km/h in 2026
        era_speed_base = 25.2 + 17.3 * ((yr - 1903) / (2026 - 1903)) ** 0.72 + float(rng.normal(0, 0.7))

        # Running GC cumulative time & classification points
        cum_time = {rid: 0.0 for rid in active_riders}
        pts_green = {rid: 0.0 for rid in active_riders}
        pts_kom = {rid: 0.0 for rid in active_riders}
        abandoned_set: set[str] = set()
        total_dist = 0.0

        # Stage type sequence for the edition
        type_seq = []
        for s_idx in range(1, n_comp + 1):
            if s_idx == 1 and yr >= 1967 and rng.random() < 0.45:
                st = "prologue"
            elif s_idx == n_comp:
                st = "flat"
            elif s_idx in (max(2, n_comp // 3), max(3, (2 * n_comp) // 3)):
                st = "itt"
            elif s_idx % 3 == 0:
                st = "mountain"
            elif s_idx % 2 == 0:
                st = "hilly"
            else:
                st = "flat"
            type_seq.append(st)

        base_date = date(yr, 7, 1)
        for s_num, st in enumerate(type_seq, 1):
            stage_id = f"s_{yr}_{s_num:02d}"
            s_date = (base_date + timedelta(days=s_num - 1)).isoformat()
            c1 = FRENCH_CITIES[int(rng.integers(0, len(FRENCH_CITIES)))]
            c2 = FRENCH_CITIES[int(rng.integers(0, len(FRENCH_CITIES)))]
            while c2[0] == c1[0]:
                c2 = FRENCH_CITIES[int(rng.integers(0, len(FRENCH_CITIES)))]

            if st == "prologue":
                dist = round(float(rng.uniform(6.0, 12.0)), 1)
                elev = round(float(rng.uniform(40, 140)), 0)
                max_alt, steep, last30 = 280.0, 4.2, 0
                climbs = []
            elif st == "itt":
                dist = round(float(rng.uniform(22.0, 48.0)), 1)
                elev = round(float(rng.uniform(180, 720)), 0)
                max_alt, steep, last30 = 620.0, 6.2, 0
                climbs = []
            elif st == "mountain":
                dist = round(float(rng.uniform(145.0, 215.0)), 1)
                elev = round(float(rng.uniform(3100, 4900)), 0)
                chosen = [CLIMBS_CATALOG[int(k)] for k in rng.choice(len(CLIMBS_CATALOG), size=3, replace=False)]
                max_alt = float(max(c[2] for c in chosen))
                steep = float(max(c[4] for c in chosen))
                last30 = int(rng.choice([1, 2], p=[0.6, 0.4]))
                climbs = [{"name": c[0], "cat": c[1], "alt_m": c[2], "len_km": c[3], "grad_pct": c[4], "km_mark": round(dist * frac, 1)} for c, frac in zip(chosen, [0.35, 0.68, 0.92])]
            elif st == "hilly":
                dist = round(float(rng.uniform(165.0, 225.0)), 1)
                elev = round(float(rng.uniform(1600, 2700)), 0)
                chosen = [CLIMBS_CATALOG[int(k)] for k in rng.choice(range(7, len(CLIMBS_CATALOG)), size=2, replace=False)]
                max_alt = float(max(c[2] for c in chosen))
                steep = float(max(c[4] for c in chosen))
                last30 = 1
                climbs = [{"name": c[0], "cat": c[1], "alt_m": c[2], "len_km": c[3], "grad_pct": c[4], "km_mark": round(dist * frac, 1)} for c, frac in zip(chosen, [0.55, 0.86])]
            else:
                dist = round(float(rng.uniform(165.0, 235.0)), 1)
                elev = round(float(rng.uniform(450, 1150)), 0)
                max_alt, steep, last30 = 420.0, 4.5, 0
                climbs = []

            total_dist += dist
            weather = round(float(np.clip(rng.normal(28, 18), 5, 95)), 1)
            stage_speed = round(max(18.0, era_speed_base + (4.2 if st in ("itt", "prologue") else (-5.4 if st == "mountain" else (1.4 if st == "flat" else -1.2))) + float(rng.normal(0, 1.1))), 2)
            base_sec = (dist / stage_speed) * 3600.0

            # Compute rider stage times based on archetype + randomness
            perf = []
            for rid in active_riders:
                if rid in abandoned_set:
                    continue
                if s_num > 3 and rng.random() < 0.008 and len(active_riders) - len(abandoned_set) > 12:
                    abandoned_set.add(rid)
                    stage_res_rows.append({
                        "stage_id": stage_id, "year": yr, "stage_number": s_num,
                        "rider_id": rid, "team_id": rider_team[rid], "rank": 999,
                        "time_sec": 0.0, "gap_sec": 0.0, "abandoned": True,
                        "is_simulated": True, "dataset_id": SIM_DATASET_ID,
                    })
                    continue
                m = rider_meta[rid]
                if st == "mountain":
                    skill = 0.65 * m["climb"] + 0.35 * m["gc_talent"]
                    spread = 520.0
                elif st in ("itt", "prologue"):
                    skill = 0.70 * m["tt"] + 0.30 * m["gc_talent"]
                    spread = 180.0 if st == "itt" else 42.0
                elif st == "hilly":
                    skill = 0.60 * m["punch"] + 0.25 * m["climb"] + 0.15 * m["gc_talent"]
                    spread = 140.0
                else:
                    skill = 0.75 * m["sprint"] + 0.25 * m["consistency"]
                    spread = 22.0
                noise = float(rng.normal(0, spread * 0.22))
                delta = max(0.0, (98.0 - skill) * (spread / 45.0) + noise)
                perf.append((rid, base_sec + delta))

            perf.sort(key=lambda x: x[1])
            win_rid, win_time = perf[0]

            stages_rows.append({
                "stage_id": stage_id, "year": yr, "stage_number": s_num, "stage_date": s_date,
                "start_city": c1[0], "finish_city": c2[0], "stage_type": st,
                "distance_km": dist, "elevation_gain_m": elev, "max_altitude_m": max_alt,
                "steepest_gradient_pct": steep, "climbs_last_30km": last30,
                "climbs_json": json.dumps(climbs), "weather_severity": weather,
                "winner_id": win_rid, "winner_name": rider_meta[win_rid]["name"],
                "avg_speed_kmh": stage_speed, "is_rest_day_after": s_num in (9, 15),
                "is_simulated": True, "dataset_id": SIM_DATASET_ID,
            })

            # Route geometry & elevation profile for recent editions (2015–2026) and key classic years
            if yr >= 2015 or yr in (1903, 1969, 1989, 2003, 2011):
                n_pts = 36
                coords = []
                for k in range(n_pts):
                    t = k / (n_pts - 1)
                    lon = c1[2] + (c2[2] - c1[2]) * t + 0.18 * math.sin(t * math.pi * 2)
                    lat = c1[1] + (c2[1] - c1[1]) * t + 0.12 * math.cos(t * math.pi)
                    el_base = 180.0 + (elev * 0.35 if st == "mountain" else elev * 0.15) * (math.sin(t * math.pi * (2.5 if st == "mountain" else 1.5)) ** 2)
                    if st == "mountain" and t > 0.72:
                        el_base += (t - 0.72) * max_alt * 1.4
                    coords.append([round(lon, 4), round(lat, 4), round(max(40.0, el_base), 1), round(t * dist, 1)])
                route_rows.append({
                    "stage_id": stage_id, "year": yr, "coords_json": json.dumps(coords),
                    "is_simulated": True, "dataset_id": SIM_DATASET_ID,
                })

            for rank, (rid, t_sec) in enumerate(perf, 1):
                gap = round(t_sec - win_time, 1)
                if st == "flat" and rank <= 14:
                    gap = 0.0  # Peloton same-time finish
                stage_res_rows.append({
                    "stage_id": stage_id, "year": yr, "stage_number": s_num,
                    "rider_id": rid, "team_id": rider_team[rid], "rank": rank,
                    "time_sec": round(win_time + gap, 1), "gap_sec": gap, "abandoned": False,
                    "is_simulated": True, "dataset_id": SIM_DATASET_ID,
                })
                cum_time[rid] += (win_time + gap)
                if rank <= 5:
                    pts_green[rid] += [50, 30, 20, 15, 10][rank - 1] * (1.2 if st == "flat" else 0.7)
                if st in ("mountain", "hilly") and rank <= 5:
                    pts_kom[rid] += [20, 15, 12, 8, 5][rank - 1] * (1.5 if st == "mountain" else 0.6)

            # GC standings after stage s_num
            alive = sorted([(rid, cum_time[rid]) for rid in active_riders if rid not in abandoned_set], key=lambda x: x[1])
            lead_time = alive[0][1]
            amended_flag = yr in AMENDED_EDITIONS
            is_vacated = amended_flag and AMENDED_EDITIONS[yr][1]

            for gc_rank, (rid, tot_t) in enumerate(alive, 1):
                # Official vs original rank when amended
                r_off = 0 if (is_vacated and gc_rank == 1) else (gc_rank - 1 if (amended_flag and not is_vacated and gc_rank > 1) else gc_rank)
                gc_rows.append({
                    "stage_id": stage_id, "year": yr, "stage_number": s_num,
                    "rider_id": rid, "team_id": rider_team[rid],
                    "rank_official": max(0, r_off), "rank_original": gc_rank,
                    "time_sec": round(tot_t, 1), "gap_to_leader_sec": round(tot_t - lead_time, 1),
                    "is_simulated": True, "dataset_id": SIM_DATASET_ID,
                })

            # Jersey holders for this stage
            young_alive = [x for x in alive if (yr - rider_meta[x[0]]["birth_yr"]) <= 25]
            green_lead = max(alive, key=lambda x: pts_green[x[0]])[0]
            kom_lead = max(alive, key=lambda x: pts_kom[x[0]])[0]
            white_lead = young_alive[0][0] if young_alive else alive[0][0]
            for j_name, j_rid in (("yellow", alive[0][0]), ("green", green_lead), ("polka_dot", kom_lead), ("white", white_lead)):
                jersey_rows.append({
                    "stage_id": stage_id, "year": yr, "stage_number": s_num,
                    "jersey": j_name, "rider_id": j_rid, "is_simulated": True, "dataset_id": SIM_DATASET_ID,
                })

            # Sample checkpoint timings for 2024–2026 stages
            if yr >= 2024 and s_num <= 6:
                for cp_frac in (0.33, 0.66, 1.0):
                    for rid, t_sec in perf[:10]:
                        cp_rows.append({
                            "stage_id": stage_id, "year": yr, "checkpoint_km": round(dist * cp_frac, 1),
                            "rider_id": rid, "elapsed_sec": round(t_sec * cp_frac, 1),
                            "is_simulated": True, "dataset_id": SIM_DATASET_ID,
                        })

        # Edition summary row (official vs original)
        final_alive = sorted([(rid, cum_time[rid]) for rid in active_riders if rid not in abandoned_set], key=lambda x: x[1])
        orig_win_id = final_alive[0][0]
        orig_win_name = rider_meta[orig_win_id]["name"]
        amended = yr in AMENDED_EDITIONS
        if amended:
            note, is_vacated = AMENDED_EDITIONS[yr]
            if is_vacated:
                off_win_id, off_win_name = "", "No official winner (vacated)"
            else:
                off_win_id = final_alive[1][0]
                off_win_name = rider_meta[off_win_id]["name"]
        else:
            note = ""
            off_win_id, off_win_name = orig_win_id, orig_win_name

        editions_rows.append({
            "year": yr, "decade": (yr // 10) * 10, "era": era,
            "total_distance_km": round(total_dist, 1),
            "stages_scheduled": n_sched, "stages_completed": n_comp,
            "entrants": len(active_riders) * 6, "finishers": len(final_alive) * 5,
            "winner_official_id": off_win_id, "winner_official_name": off_win_name,
            "winner_original_id": orig_win_id, "winner_original_name": orig_win_name,
            "result_amended": amended, "amended_note": note,
            "winner_avg_speed_kmh": round(era_speed_base, 2),
            "rule_set": "National teams" if is_nat_era else ("Modern bonus seconds" if yr >= 2015 else "Classic trade teams"),
            "team_format": "national" if is_nat_era else "trade",
            "is_simulated": True, "dataset_id": SIM_DATASET_ID,
        })

        # Classifications for this edition
        g_win = max(final_alive, key=lambda x: pts_green[x[0]])[0]
        k_win = max(final_alive, key=lambda x: pts_kom[x[0]])[0]
        y_cand = [x for x in final_alive if (yr - rider_meta[x[0]]["birth_yr"]) <= 25]
        y_win = y_cand[0][0] if y_cand else final_alive[0][0]
        for ctype, wid, sval in (("points", g_win, pts_green[g_win]), ("mountains", k_win, pts_kom[k_win]), ("young_rider", y_win, 1.0)):
            class_rows.append({
                "year": yr, "classification_type": ctype, "winner_id": wid,
                "winner_name": rider_meta[wid]["name"], "score_value": round(float(sval), 1),
                "is_simulated": True, "dataset_id": SIM_DATASET_ID,
            })

    tables = {
        "riders": pd.DataFrame(riders_rows),
        "teams": pd.DataFrame(teams_rows),
        "editions": pd.DataFrame(editions_rows),
        "stages": pd.DataFrame(stages_rows),
        "stage_results": pd.DataFrame(stage_res_rows),
        "gc_standings": pd.DataFrame(gc_rows),
        "classifications": pd.DataFrame(class_rows),
        "jersey_holders": pd.DataFrame(jersey_rows),
        "route_geometry": pd.DataFrame(route_rows),
        "checkpoint_timings": pd.DataFrame(cp_rows),
        "gps_points": pd.DataFrame(gps_rows),
    }
    total_rows = sum(len(df) for df in tables.values())
    tables["data_provenance"] = pd.DataFrame([{
        "dataset_id": SIM_DATASET_ID,
        "name": "Peloton Seeded Tour de France Simulator (1903–2026, seed=42)",
        "source_url": "local://pipeline/simulator.py",
        "license": "MIT (Synthetic / Simulated)",
        "is_simulated": True,
        "row_count": int(total_rows),
        "editions_count": int(len(tables["editions"])),
        "stages_count": int(len(tables["stages"])),
        "riders_count": int(len(tables["riders"])),
        "year_min": 1903,
        "year_max": 2026,
        "ingested_at": pd.Timestamp.utcnow().isoformat(),
        "notes": "Seeded 1903–2026 cycling dataset respecting WWI/WWII gaps, national-team eras, 1999–2005 official/original records, and 2026 partial-stage completeness. Badged Simulated data.",
    }])
    return tables
