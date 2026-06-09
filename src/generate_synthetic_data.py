"""
Synthetic-data generator (for testing and demos).

The real pipeline depends on a multi-hour pull from the NHL Stats API. To let
anyone run the modeling code and reproduce the result figures without that
download, this module fabricates a ``training_vectors.csv`` with the same
schema and broadly realistic distributions.

This is NOT real NHL data and should not be used to draw conclusions. It exists
so that ``models.py`` and the visualization scripts are runnable out of the box.

    python -m src.generate_synthetic_data --rows 13000
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config


def _sv_pct_block(prefix: str, n: int, rng: np.random.Generator, base: np.ndarray):
    """Generate a family of correlated save/shot percentage columns."""
    cols = {}
    suffixes = (
        ["", "_ev", "_pp", "_p1", "_p2", "_p3", "_high_danger"]
        + [f"_min{i*5}_{(i+1)*5}" for i in range(12)]
        + [f"_shot_{lbl}" for lbl in config.SHOT_TYPE_LABELS.values()]
    )
    for suf in suffixes:
        noise = rng.normal(0, 0.025, n)
        vals = np.clip(base + noise, 0.80, 0.99)
        # inject some missingness like the real sparse splits
        mask = rng.random(n) < (0.15 if "shot_" in suf or "min" in suf else 0.02)
        vals = vals.astype(float)
        vals[mask] = np.nan
        cols[f"{prefix}{suf}"] = vals
    return cols


def generate(rows: int = 13000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    n_games = rows // 2
    n_goalies = 168
    teams = [f"T{i:02d}" for i in range(32)]

    # Base game/goalie skill levels
    goalie_skill = rng.normal(0.910, 0.012, n_goalies)  # career save % per goalie
    goalie_ids = rng.integers(0, n_goalies, rows)

    start = pd.Timestamp("2019-10-01")
    game_dates = start + pd.to_timedelta(rng.integers(0, 365 * 5, rows), unit="D")
    game_dates = pd.Series(sorted(game_dates))

    base_sv = goalie_skill[goalie_ids]

    df = pd.DataFrame(
        {
            "game_id": rng.integers(2019020001, 2023030001, rows),
            "game_date": game_dates.values,
            "season": rng.choice(config.SEASONS, rows),
            "season_year": rng.choice(config.SEASONS, rows),
            "game_type": rng.choice([2, 3], rows, p=[0.92, 0.08]),
            "goalie_id": 8470000 + goalie_ids,
            "goalie_team": rng.choice(teams, rows),
            "opposing_team": rng.choice(teams, rows),
            "is_home": rng.integers(0, 2, rows),
            "game_number": rng.integers(1, 60, rows),
        }
    )

    # Goalie recency-weighted save-percentage families (ewm_ and roll10_)
    for prefix in ("ewm_sv_pct", "roll10_sv_pct"):
        df = df.assign(**_sv_pct_block(prefix, rows, rng, base_sv))

    # Goalie workload / stability / career
    df["days_rest"] = rng.integers(0, 7, rows)
    df["games_last_7"] = rng.integers(0, 4, rows)
    df["games_last_14"] = rng.integers(0, 7, rows)
    df["games_last_30"] = rng.integers(0, 14, rows)
    df["roll_sv_pct_std"] = np.clip(rng.normal(0.03, 0.01, rows), 0.005, 0.08)
    df["roll_ga_std"] = np.clip(rng.normal(1.2, 0.4, rows), 0.2, 3.0)
    df["roll_ga_mean"] = np.clip(rng.normal(2.75, 0.6, rows), 0.5, 6.0)
    df["ewm_ga"] = np.clip(rng.normal(2.75, 0.5, rows), 0.5, 6.0)
    df["career_sv_pct"] = base_sv
    df["career_ga_mean"] = np.clip(rng.normal(2.75, 0.4, rows), 1.0, 5.0)

    # Opponent offensive families (opp_ewm_shot_pct / opp_roll10_shot_pct)
    opp_base = np.clip(1 - base_sv + rng.normal(0, 0.01, rows), 0.04, 0.16)
    for prefix in ("opp_ewm_shot_pct", "opp_roll10_shot_pct"):
        block = _sv_pct_block(prefix, rows, rng, opp_base)
        df = df.assign(**block)

    # Opponent volume + stability
    df["opp_ewm_shots_for"] = np.clip(rng.normal(30, 4, rows), 18, 45)
    df["opp_roll10_shots_for"] = np.clip(rng.normal(30, 4, rows), 18, 45)
    df["opp_ewm_goals_for"] = np.clip(rng.normal(2.9, 0.6, rows), 1.0, 6.0)
    df["opp_roll10_goals_for"] = np.clip(rng.normal(2.9, 0.6, rows), 1.0, 6.0)
    df["opp_ewm_shots_for_hd"] = np.clip(rng.normal(9, 2, rows), 3, 18)
    df["opp_roll10_shots_for_hd"] = np.clip(rng.normal(9, 2, rows), 3, 18)
    df["opp_days_rest"] = rng.integers(0, 7, rows)
    df["opp_games_last_7"] = rng.integers(0, 4, rows)
    df["opp_career_shooting_pct"] = opp_base
    df["opp_career_goals_for_mean"] = np.clip(rng.normal(2.9, 0.4, rows), 1.0, 5.0)
    df["opp_roll_goals_for_mean"] = np.clip(rng.normal(2.9, 0.6, rows), 1.0, 6.0)

    # TARGET: goals allowed. Driven by goalie skill, opponent strength, shot
    # volume, home ice and a large dose of noise (hockey is high variance).
    expected = (
        2.75
        + (0.910 - base_sv) * 35          # weaker goalie -> more goals
        + (opp_base - 0.09) * 25          # stronger opponent -> more goals
        + (df["opp_ewm_shots_for"] - 30) * 0.03
        - df["is_home"] * 0.10            # slight home-ice edge
    )
    goals = rng.poisson(np.clip(expected, 0.4, None))
    df[config.TARGET_COLUMN] = np.clip(goals, 0, 9).astype(int)

    df = df.sort_values("game_date").reset_index(drop=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic training vectors.")
    parser.add_argument("--rows", type=int, default=13000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = generate(rows=args.rows, seed=args.seed)
    df.to_csv(config.TRAINING_VECTORS_PATH, index=False)
    print(f"Wrote {len(df):,} synthetic rows x {df.shape[1]} cols to "
          f"{config.TRAINING_VECTORS_PATH}")


if __name__ == "__main__":
    main()
