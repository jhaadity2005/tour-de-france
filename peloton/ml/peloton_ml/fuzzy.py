"""Dual from-scratch Mamdani Fuzzy Inference Systems: (1) Rider Type, (2) Stage Difficulty.

Mirrored identically in `frontend/js/fuzzy_engine.js` and verified by automated parity tests.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def trimf(x: np.ndarray, params: list[float]) -> np.ndarray:
    a, b, c = params
    x = np.asarray(x, dtype=float)
    y = np.zeros_like(x, dtype=float)
    if b > a:
        m = (x > a) & (x < b)
        y[m] = (x[m] - a) / (b - a)
    if c > b:
        m = (x > b) & (x < c)
        y[m] = (c - x[m]) / (c - b)
    y[x == b] = 1.0
    return np.clip(y, 0.0, 1.0)


def trapmf(x: np.ndarray, params: list[float]) -> np.ndarray:
    a, b, c, d = params
    x = np.asarray(x, dtype=float)
    y = np.zeros_like(x, dtype=float)
    if b > a:
        m = (x > a) & (x < b)
        y[m] = (x[m] - a) / (b - a)
    y[(x >= b) & (x <= c)] = 1.0
    if d > c:
        m = (x > c) & (x < d)
        y[m] = (d - x[m]) / (d - c)
    return np.clip(y, 0.0, 1.0)


def gaussmf(x: np.ndarray, params: list[float]) -> np.ndarray:
    mean, sigma = params
    return np.exp(-0.5 * ((np.asarray(x, dtype=float) - mean) / max(float(sigma), 1e-6)) ** 2)


def gbellmf(x: np.ndarray, params: list[float]) -> np.ndarray:
    a, b, c = params
    return 1.0 / (1.0 + np.abs((np.asarray(x, dtype=float) - c) / max(abs(float(a)), 1e-6)) ** (2.0 * b))


def sigmf(x: np.ndarray, params: list[float]) -> np.ndarray:
    a, c = params
    return 1.0 / (1.0 + np.exp(-a * (np.asarray(x, dtype=float) - c)))


MF_MAP = {"trimf": trimf, "trapmf": trapmf, "gaussmf": gaussmf, "gbellmf": gbellmf, "sigmf": sigmf}


def eval_mf(x: float | np.ndarray, spec: dict[str, Any]) -> np.ndarray:
    return MF_MAP[spec["type"]](np.asarray(x, dtype=float), spec["params"])


def defuzzify(u: np.ndarray, agg: np.ndarray, method: str = "centroid") -> float:
    tot = float(np.sum(agg))
    if tot <= 1e-12:
        return float(np.mean(u))
    if method == "centroid":
        return float(np.sum(u * agg) / tot)
    if method == "bisector":
        idx = int(np.searchsorted(np.cumsum(agg), tot / 2.0))
        return float(u[min(idx, len(u) - 1)])
    if method == "mom":
        m = float(np.max(agg))
        return float(np.mean(u[np.isclose(agg, m, atol=1e-9)]))
    raise ValueError(f"Unknown defuzz method: {method}")


def default_peloton_fuzzy_params() -> dict[str, Any]:
    return {
        "version": "1.0.0",
        "stage_difficulty": {
            "defuzz_method": "centroid",
            "output_universe": {"min": 0.0, "max": 100.0, "step": 1.0},
            "inputs": {
                "distance_km": {"label": "Distance (km)", "min": 10.0, "max": 260.0, "unit": "km", "sets": {"short": {"type": "trapmf", "params": [10, 10, 70, 130]}, "medium": {"type": "trimf", "params": [110, 165, 210]}, "long": {"type": "trapmf", "params": [185, 215, 260, 260]}}},
                "elevation_gain_m": {"label": "Elevation Gain (m)", "min": 0.0, "max": 5500.0, "unit": "m", "sets": {"low": {"type": "trapmf", "params": [0, 0, 900, 1700]}, "medium": {"type": "trimf", "params": [1300, 2400, 3400]}, "high": {"type": "trapmf", "params": [3000, 3800, 5500, 5500]}}},
                "steepest_grad": {"label": "Steepest Climb (%)", "min": 2.0, "max": 14.0, "unit": "%", "sets": {"gentle": {"type": "trapmf", "params": [2, 2, 4.5, 6.2]}, "moderate": {"type": "trimf", "params": [5.5, 7.2, 8.8]}, "steep": {"type": "trapmf", "params": [8.0, 9.5, 14, 14]}}},
                "climbs_last_30km": {"label": "Climbs in Last 30 km", "min": 0.0, "max": 3.0, "unit": "climbs", "sets": {"none": {"type": "trapmf", "params": [0, 0, 0.2, 0.8]}, "some": {"type": "trimf", "params": [0.5, 1.0, 1.8]}, "many": {"type": "trapmf", "params": [1.5, 2.0, 3.0, 3.0]}}},
                "race_fatigue": {"label": "Race Fatigue (Stage #)", "min": 1.0, "max": 21.0, "unit": "stage", "sets": {"fresh": {"type": "trapmf", "params": [1, 1, 5, 9]}, "mid": {"type": "trimf", "params": [7, 12, 16]}, "late": {"type": "trapmf", "params": [14, 17, 21, 21]}}},
                "weather": {"label": "Weather Severity", "min": 0.0, "max": 100.0, "unit": "/100", "sets": {"calm": {"type": "trapmf", "params": [0, 0, 25, 45]}, "windy": {"type": "trimf", "params": [35, 55, 75]}, "harsh": {"type": "trapmf", "params": [65, 80, 100, 100]}}},
            },
            "output_sets": {
                "Easy": {"type": "trapmf", "params": [0, 0, 20, 36]},
                "Moderate": {"type": "trimf", "params": [28, 46, 62]},
                "Hard": {"type": "trimf", "params": [54, 70, 84]},
                "Brutal": {"type": "trapmf", "params": [76, 86, 100, 100]},
            },
            "rules": [
                {"id": "S1", "op": "AND", "antecedents": {"elevation_gain_m": "high", "steepest_grad": "steep"}, "consequent": "Brutal", "text": "IF Elevation Gain is HIGH AND Steepest Climb is STEEP THEN Difficulty is BRUTAL"},
                {"id": "S2", "op": "AND", "antecedents": {"elevation_gain_m": "high", "climbs_last_30km": "many"}, "consequent": "Brutal", "text": "IF Elevation Gain is HIGH AND Final-30km Climbs is MANY THEN Difficulty is BRUTAL"},
                {"id": "S3", "op": "AND", "antecedents": {"elevation_gain_m": "high", "race_fatigue": "late"}, "consequent": "Brutal", "text": "IF Elevation Gain is HIGH AND Race Fatigue is LATE THEN Difficulty is BRUTAL"},
                {"id": "S4", "op": "AND", "antecedents": {"elevation_gain_m": "high", "distance_km": "long"}, "consequent": "Brutal", "text": "IF Elevation Gain is HIGH AND Distance is LONG THEN Difficulty is BRUTAL"},
                {"id": "S5", "op": "AND", "antecedents": {"elevation_gain_m": "high", "steepest_grad": "moderate"}, "consequent": "Hard", "text": "IF Elevation Gain is HIGH AND Steepest Climb is MODERATE THEN Difficulty is HARD"},
                {"id": "S6", "op": "AND", "antecedents": {"elevation_gain_m": "medium", "climbs_last_30km": "some"}, "consequent": "Hard", "text": "IF Elevation Gain is MEDIUM AND Final-30km Climbs is SOME THEN Difficulty is HARD"},
                {"id": "S7", "op": "AND", "antecedents": {"distance_km": "long", "weather": "harsh"}, "consequent": "Hard", "text": "IF Distance is LONG AND Weather is HARSH THEN Difficulty is HARD"},
                {"id": "S8", "op": "AND", "antecedents": {"elevation_gain_m": "medium", "race_fatigue": "late"}, "consequent": "Hard", "text": "IF Elevation Gain is MEDIUM AND Fatigue is LATE THEN Difficulty is HARD"},
                {"id": "S9", "op": "AND", "antecedents": {"elevation_gain_m": "medium", "distance_km": "medium"}, "consequent": "Moderate", "text": "IF Elevation Gain is MEDIUM AND Distance is MEDIUM THEN Difficulty is MODERATE"},
                {"id": "S10", "op": "AND", "antecedents": {"elevation_gain_m": "low", "distance_km": "long"}, "consequent": "Moderate", "text": "IF Elevation Gain is LOW AND Distance is LONG THEN Difficulty is MODERATE"},
                {"id": "S11", "op": "AND", "antecedents": {"elevation_gain_m": "low", "weather": "windy"}, "consequent": "Moderate", "text": "IF Elevation Gain is LOW AND Weather is WINDY THEN Difficulty is MODERATE"},
                {"id": "S12", "op": "AND", "antecedents": {"elevation_gain_m": "low", "distance_km": "short"}, "consequent": "Easy", "text": "IF Elevation Gain is LOW AND Distance is SHORT THEN Difficulty is EASY"},
                {"id": "S13", "op": "AND", "antecedents": {"elevation_gain_m": "low", "climbs_last_30km": "none", "weather": "calm"}, "consequent": "Easy", "text": "IF Elevation is LOW AND No Final Climbs AND Weather is CALM THEN Difficulty is EASY"},
            ],
        },
        "rider_type": {
            "inputs": {
                "mountain": {"label": "Mountain Strength", "min": 0.0, "max": 100.0, "unit": "/100", "sets": {"low": {"type": "trapmf", "params": [0, 0, 35, 55]}, "med": {"type": "trimf", "params": [45, 65, 80]}, "high": {"type": "trapmf", "params": [72, 84, 100, 100]}}},
                "tt": {"label": "Time-Trial Strength", "min": 0.0, "max": 100.0, "unit": "/100", "sets": {"low": {"type": "trapmf", "params": [0, 0, 35, 55]}, "med": {"type": "trimf", "params": [45, 65, 80]}, "high": {"type": "trapmf", "params": [72, 84, 100, 100]}}},
                "sprint": {"label": "Sprint Strength", "min": 0.0, "max": 100.0, "unit": "/100", "sets": {"low": {"type": "trapmf", "params": [0, 0, 35, 55]}, "med": {"type": "trimf", "params": [45, 65, 80]}, "high": {"type": "trapmf", "params": [72, 84, 100, 100]}}},
                "puncheur": {"label": "Puncheur (Hilly) Strength", "min": 0.0, "max": 100.0, "unit": "/100", "sets": {"low": {"type": "trapmf", "params": [0, 0, 35, 55]}, "med": {"type": "trimf", "params": [45, 65, 80]}, "high": {"type": "trapmf", "params": [72, 84, 100, 100]}}},
                "consistency": {"label": "Consistency", "min": 0.0, "max": 100.0, "unit": "/100", "sets": {"low": {"type": "trapmf", "params": [0, 0, 35, 55]}, "med": {"type": "trimf", "params": [45, 65, 80]}, "high": {"type": "trapmf", "params": [72, 84, 100, 100]}}},
            },
            "rules": [
                {"id": "R1", "op": "AND", "antecedents": {"mountain": "high", "tt": "high", "consistency": "high"}, "consequent": "All-Rounder", "text": "IF Mountain is HIGH AND TT is HIGH AND Consistency is HIGH THEN Type is ALL-ROUNDER"},
                {"id": "R2", "op": "AND", "antecedents": {"mountain": "high", "tt": "med"}, "consequent": "All-Rounder", "text": "IF Mountain is HIGH AND TT is MED THEN Type is ALL-ROUNDER"},
                {"id": "R3", "op": "AND", "antecedents": {"mountain": "high", "sprint": "low"}, "consequent": "Climber", "text": "IF Mountain is HIGH AND Sprint is LOW THEN Type is CLIMBER"},
                {"id": "R4", "op": "AND", "antecedents": {"mountain": "high", "puncheur": "med"}, "consequent": "Climber", "text": "IF Mountain is HIGH AND Puncheur is MED THEN Type is CLIMBER"},
                {"id": "R5", "op": "AND", "antecedents": {"sprint": "high", "mountain": "low"}, "consequent": "Sprinter", "text": "IF Sprint is HIGH AND Mountain is LOW THEN Type is SPRINTER"},
                {"id": "R6", "op": "AND", "antecedents": {"sprint": "high", "tt": "low"}, "consequent": "Sprinter", "text": "IF Sprint is HIGH AND TT is LOW THEN Type is SPRINTER"},
                {"id": "R7", "op": "AND", "antecedents": {"tt": "high", "mountain": "low"}, "consequent": "Time-Trialist", "text": "IF TT is HIGH AND Mountain is LOW THEN Type is TIME-TRIALIST"},
                {"id": "R8", "op": "AND", "antecedents": {"tt": "high", "consistency": "med"}, "consequent": "Time-Trialist", "text": "IF TT is HIGH AND Consistency is MED THEN Type is TIME-TRIALIST"},
                {"id": "R9", "op": "AND", "antecedents": {"puncheur": "high", "mountain": "med"}, "consequent": "Puncheur", "text": "IF Puncheur is HIGH AND Mountain is MED THEN Type is PUNCHEUR"},
                {"id": "R10", "op": "AND", "antecedents": {"puncheur": "high", "sprint": "med"}, "consequent": "Puncheur", "text": "IF Puncheur is HIGH AND Sprint is MED THEN Type is PUNCHEUR"},
                {"id": "R11", "op": "AND", "antecedents": {"mountain": "med", "tt": "med", "consistency": "high"}, "consequent": "All-Rounder", "text": "IF Mountain is MED AND TT is MED AND Consistency is HIGH THEN Type is ALL-ROUNDER"},
                {"id": "R12", "op": "AND", "antecedents": {"sprint": "med", "puncheur": "high"}, "consequent": "Puncheur", "text": "IF Sprint is MED AND Puncheur is HIGH THEN Type is PUNCHEUR"},
            ],
        },
    }


class PelotonFuzzyEngine:
    """Evaluates both Stage Difficulty FIS (0-100) and Rider Type FIS (multi-degree profile)."""

    def __init__(self, params: dict[str, Any] | None = None):
        self.params = params or default_peloton_fuzzy_params()
        sd = self.params["stage_difficulty"]
        u = sd["output_universe"]
        self.u_stage = np.arange(u["min"], u["max"] + 1e-9, u["step"], dtype=float)
        self.stage_out_mfs = {k: eval_mf(self.u_stage, spec) for k, spec in sd["output_sets"].items()}

    def evaluate_stage_difficulty(self, inputs: dict[str, float], defuzz_method: str = "centroid") -> dict[str, Any]:
        sd = self.params["stage_difficulty"]
        mems: dict[str, dict[str, float]] = {}
        for var, spec in sd["inputs"].items():
            val = float(np.clip(inputs.get(var, (spec["min"] + spec["max"]) / 2.0), spec["min"], spec["max"]))
            mems[var] = {s: round(float(eval_mf(val, ms)), 6) for s, ms in spec["sets"].items()}

        agg = np.zeros_like(self.u_stage, dtype=float)
        fired = []
        for r in sd["rules"]:
            degs = [mems[v][lbl] for v, lbl in r["antecedents"].items()]
            st = min(degs) if r.get("op", "AND") == "AND" else max(degs)
            if st > 0:
                agg = np.maximum(agg, np.minimum(st, self.stage_out_mfs[r["consequent"]]))
            fired.append({"id": r["id"], "text": r["text"], "consequent": r["consequent"], "strength": round(float(st), 6)})

        score = round(defuzzify(self.u_stage, agg, defuzz_method), 4)
        bis = round(defuzzify(self.u_stage, agg, "bisector"), 4)
        mom = round(defuzzify(self.u_stage, agg, "mom"), 4)
        cls_degs = {k: float(eval_mf(score, spec)) for k, spec in sd["output_sets"].items()}
        label = max(cls_degs.items(), key=lambda kv: kv[1])[0]

        return {
            "mode": "stage_difficulty",
            "score": score,
            "difficulty_class": label,
            "defuzz_comparison": {"centroid": score, "bisector": bis, "mom": mom},
            "input_memberships": mems,
            "fired_rules": sorted(fired, key=lambda x: (-x["strength"], x["id"])),
            "aggregated_curve": {"x": [round(float(x), 1) for x in self.u_stage], "y": [round(float(y), 4) for y in agg]},
        }

    def evaluate_rider_type(self, inputs: dict[str, float]) -> dict[str, Any]:
        rt = self.params["rider_type"]
        mems: dict[str, dict[str, float]] = {}
        for var, spec in rt["inputs"].items():
            val = float(np.clip(inputs.get(var, 50.0), spec["min"], spec["max"]))
            mems[var] = {s: round(float(eval_mf(val, ms)), 6) for s, ms in spec["sets"].items()}

        type_strengths = {"Climber": 0.0, "Sprinter": 0.0, "Time-Trialist": 0.0, "Puncheur": 0.0, "All-Rounder": 0.0}
        fired = []
        for r in rt["rules"]:
            degs = [mems[v][lbl] for v, lbl in r["antecedents"].items()]
            st = min(degs) if r.get("op", "AND") == "AND" else max(degs)
            type_strengths[r["consequent"]] = max(type_strengths[r["consequent"]], st)
            fired.append({"id": r["id"], "text": r["text"], "consequent": r["consequent"], "strength": round(float(st), 6)})

        tot = sum(type_strengths.values())
        if tot <= 1e-9:
            # Fallback to highest raw input axis
            fallback_map = {"mountain": "Climber", "sprint": "Sprinter", "tt": "Time-Trialist", "puncheur": "Puncheur"}
            best_in = max(fallback_map.keys(), key=lambda k: float(inputs.get(k, 50.0)))
            type_strengths[fallback_map[best_in]] = 1.0
            tot = 1.0

        shares = {k: round((v / tot) * 100.0, 1) for k, v in type_strengths.items()}
        primary = max(shares.items(), key=lambda kv: kv[1])[0]
        return {
            "mode": "rider_type",
            "primary_type": primary,
            "type_shares_pct": shares,
            "input_memberships": mems,
            "fired_rules": sorted(fired, key=lambda x: (-x["strength"], x["id"])),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.params, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "PelotonFuzzyEngine":
        return cls(json.loads(path.read_text(encoding="utf-8")))
