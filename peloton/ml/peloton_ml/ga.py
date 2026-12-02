"""Genetic Algorithm evolving Stage Difficulty Index weights to match observed leader time spreads."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

WEIGHT_NAMES = ["distance", "elevation", "final_climb", "altitude", "fatigue"]
HAND_TUNED = np.array([0.15, 0.35, 0.25, 0.15, 0.10], dtype=float)


def _norm(v: np.ndarray) -> np.ndarray:
    v = np.maximum(np.asarray(v, dtype=float), 0.01)
    return v / np.sum(v)


def prepare_stage_ga_frame(stages_df: pd.DataFrame, stage_results_df: pd.DataFrame) -> pd.DataFrame:
    # Observed time spread among top 10 finishers per stage
    top10 = stage_results_df[(stage_results_df["abandoned"] == False) & (stage_results_df["rank"] <= 10)]
    spread = top10.groupby("stage_id")["gap_sec"].mean().reset_index().rename(columns={"gap_sec": "top10_spread_sec"})
    df = stages_df.merge(spread, on="stage_id", how="inner").copy()
    if df.empty:
        return df

    def mm(s: pd.Series) -> pd.Series:
        lo, hi = float(s.min()), float(s.max())
        return (s - lo) / max(1e-9, hi - lo)

    df["n_dist"] = mm(df["distance_km"])
    df["n_elev"] = mm(df["elevation_gain_m"])
    df["n_final"] = mm(df["climbs_last_30km"] + df["steepest_gradient_pct"] * 0.25)
    df["n_alt"] = mm(df["max_altitude_m"])
    df["n_fat"] = mm(df["stage_number"])
    df["target_selectivity"] = 0.70 * mm(df["top10_spread_sec"]) + 0.30 * (1.0 - mm(df["avg_speed_kmh"]))
    return df


def eval_stage_weights(weights: np.ndarray, df: pd.DataFrame) -> float:
    w = _norm(weights)
    mat = df[["n_dist", "n_elev", "n_final", "n_alt", "n_fat"]].to_numpy(dtype=float)
    scores = mat @ w
    corr, _ = spearmanr(scores, df["target_selectivity"].to_numpy(dtype=float))
    return round(float(0.0 if np.isnan(corr) else corr), 5)


def run_peloton_ga(
    stages_df: pd.DataFrame,
    stage_results_df: pd.DataFrame,
    population_size: int = 32,
    generations: int = 25,
    crossover_rate: float = 0.8,
    mutation_rate: float = 0.18,
    seed: int = 42,
    on_generation: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    df = prepare_stage_ga_frame(stages_df, stage_results_df)
    hand_fit = eval_stage_weights(HAND_TUNED, df)

    # Random search baseline
    best_rand_fit, best_rand_w = -1e9, HAND_TUNED.copy()
    for _ in range(min(population_size * generations, 400)):
        rw = rng.dirichlet(np.ones(5))
        f = eval_stage_weights(rw, df)
        if f > best_rand_fit:
            best_rand_fit, best_rand_w = f, rw

    pop = np.array([rng.dirichlet(np.ones(5)) for _ in range(population_size)], dtype=float)
    best_w, best_fit = pop[0].copy(), -1e9
    history = []

    for gen in range(1, generations + 1):
        fits = np.array([eval_stage_weights(ind, df) for ind in pop], dtype=float)
        idx = int(np.argmax(fits))
        if fits[idx] > best_fit:
            best_fit = float(fits[idx])
            best_w = pop[idx].copy()

        rec = {
            "generation": gen,
            "best_fitness": round(best_fit, 5),
            "mean_fitness": round(float(np.mean(fits)), 5),
            "best_weights": {k: round(float(v), 4) for k, v in zip(WEIGHT_NAMES, _norm(best_w))},
        }
        history.append(rec)
        if on_generation:
            on_generation(rec)

        elites = np.argsort(fits)[-2:]
        nxt = [pop[elites[-1]].copy(), pop[elites[-2]].copy()]
        while len(nxt) < population_size:
            def pick():
                cand = rng.integers(0, population_size, size=3)
                return pop[cand[int(np.argmax(fits[cand]))]].copy()
            p1, p2 = pick(), pick()
            if rng.random() < crossover_rate:
                a = rng.uniform(0.2, 0.8)
                c1, c2 = _norm(a * p1 + (1 - a) * p2), _norm((1 - a) * p1 + a * p2)
            else:
                c1, c2 = p1, p2
            for ch in (c1, c2):
                if rng.random() < mutation_rate:
                    ch = _norm(ch + rng.normal(0, 0.07, size=5))
                if len(nxt) < population_size:
                    nxt.append(ch)
        pop = np.asarray(nxt, dtype=float)

    # Top hardest stages before vs after
    mat = df[["n_dist", "n_elev", "n_final", "n_alt", "n_fat"]].to_numpy(dtype=float)
    df["diff_before"] = np.round((mat @ _norm(HAND_TUNED)) * 100.0, 1)
    df["diff_after"] = np.round((mat @ _norm(best_w)) * 100.0, 1)
    cols = ["stage_id", "year", "stage_number", "start_city", "finish_city", "stage_type"]
    before_top = df.sort_values("diff_before", ascending=False).head(8)[cols + ["diff_before"]].to_dict(orient="records")
    after_top = df.sort_values("diff_after", ascending=False).head(8)[cols + ["diff_after"]].to_dict(orient="records")

    return {
        "best_weights": {k: round(float(v), 4) for k, v in zip(WEIGHT_NAMES, _norm(best_w))},
        "hand_tuned_weights": {k: round(float(v), 4) for k, v in zip(WEIGHT_NAMES, HAND_TUNED)},
        "comparison": {
            "ga": {"spearman_fitness": round(best_fit, 5)},
            "hand_tuned": {"spearman_fitness": round(hand_fit, 5)},
            "random_search": {"spearman_fitness": round(best_rand_fit, 5)},
        },
        "history": history,
        "rankings_before": before_top,
        "rankings_after": after_top,
    }
